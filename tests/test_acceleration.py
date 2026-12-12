"""Small numerical tests for the optional model stack. No model downloads."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from videolive.models.media import frame_paths
from videolive.models.mmduet2 import configure_attention


class AccelerationTests(unittest.TestCase):
    def test_model_snapshot_rejects_same_length_replacement(self):
        from videolive.identity import snapshot
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            path.write_bytes(b"first")
            original = snapshot(tmp)
            path.write_bytes(b"other")
            self.assertNotEqual(snapshot(tmp), original)

    @unittest.skipUnless(find_spec("safetensors") and find_spec("torch") and find_spec("transformers"),
                         "needs the model environment")
    def test_frozen_feature_identity(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import Mock
        from videolive.training.streaming import frozen_features

        visual = Mock(return_value=torch.arange(4, dtype=torch.float32))
        visual.dtype = torch.float32
        base = SimpleNamespace(visual=visual)
        grid = torch.tensor([[1, 2, 2]])
        pixels = torch.zeros(4, 1)
        with TemporaryDirectory() as tmp:
            def encode(x, g):
                return frozen_features(base, x, g, Path(tmp))
            first = encode(pixels, grid)
            self.assertTrue(torch.equal(first, encode(pixels.clone(), grid)))
            visual.assert_called_once()
            encode(pixels + 1, grid)
            encode(pixels, grid + 1)
            self.assertEqual(visual.call_count, 3)

    def test_attention_modes(self):
        with patch("videolive.models.prefill.install") as prefill, \
             patch("videolive.models.vision_attention.install_grouped_vision_attention") as vision:
            model = object()
            configure_attention(model, training=True)
            prefill.assert_not_called()
            configure_attention(model, training=False)
            self.assertEqual(vision.call_count, 2)
            prefill.assert_called_once_with(model)

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_grouped_attention_and_gradients_across_tile_boundary(self):
        import torch
        from videolive.models.vision_attention import grouped_attention

        generator = torch.Generator().manual_seed(17)
        inputs = [torch.randn(519, 2, 8, generator=generator, requires_grad=True) for _ in range(3)]
        ends = torch.tensor([0, 4, 511, 519])
        actual = grouped_attention(*inputs, ends)
        groups = torch.repeat_interleave(torch.arange(3), ends.diff())
        mask = groups[:, None] == groups[None, :]
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(0, 1) for x in inputs), attn_mask=mask).transpose(0, 1)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(find_spec("cv2"), "needs OpenCV")
    def test_manifest_bound_cache_and_partial_rebuild(self):
        import cv2
        import numpy as np
        from videolive.identity import sha256_file

        with TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 2, (32, 32))
            self.assertTrue(writer.isOpened())
            for value in (0, 60, 120, 180):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
            writer.release()
            row = dict(trajectory_id="example", duration_ms=500, video_path=video.name,
                       source_media_start_ms=0, media_sha256={"video": sha256_file(video)})
            first = frame_paths(row, tmp, tmp)
            self.assertEqual(first, frame_paths(row, tmp))
            later = frame_paths(dict(row, source_media_start_ms=500), tmp, tmp)
            self.assertNotEqual(first[0], later[0])
            self.assertEqual(first[500].read_bytes(), later[0].read_bytes())
            first[0].write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                frame_paths(row, tmp)
            self.assertTrue(frame_paths(row, tmp, tmp)[0].stat().st_size)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                frame_paths(dict(row, media_sha256={"video": "bad"}), tmp, tmp)
