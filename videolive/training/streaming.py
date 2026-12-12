"""Causal turn-local gradients with a persistent, detached teacher KV history."""

from copy import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers.cache_utils import DynamicCache

from videolive.models.media import INTERVAL_MS, read_rgb
from videolive.models.mmduet2 import user_message, NATIVE_SYSTEM_PROMPT


class ReadOnlyPrefixCache(DynamicCache):
    """Expose a fixed prefix to each layer and checkpoint recomputation."""

    def __init__(self, prefix):
        super().__init__()
        self.key_cache = [x.detach() for x in prefix.key_cache]
        self.value_cache = [x.detach() for x in prefix.value_cache]
        self._seen_tokens = prefix.get_seq_length()

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx >= len(self.key_cache):
            return key_states, value_states
        return (torch.cat((self.key_cache[layer_idx], key_states), dim=-2),
                torch.cat((self.value_cache[layer_idx], value_states), dim=-2))


@dataclass
class StreamState:
    cache: DynamicCache
    next_position: int = 0
    last_time_ms: int = -1
    public_answer: str | None = None

    @classmethod
    def empty(cls):
        return cls(DynamicCache())


class TurnImage:
    """One frame shared by the teacher, alternate display and both token boundaries."""

    def __init__(self, processor, frame):
        from qwen_vl_utils import process_vision_info

        self.image = read_rgb(frame)
        self.images, _ = process_vision_info([dict(role="user", content=[dict(type="image", image=self.image)])])
        # Keep the native processor in charge of chat formatting and token expansion.
        self.processor = processor
        self.native = processor.image_processor
        self.merge_size = self.native.merge_size
        self.pixels = None
        self.features = None
        self.grid = None

    def __call__(self, images, videos=None, **kwargs):
        if images is not self.images or videos is not None:
            raise ValueError("turn processor cannot be shared across images")
        if self.pixels is None:
            self.pixels = self.native(images=images, videos=None, **kwargs)
        return self.pixels

    def encode(self, base, batch, device, feature_cache):
        if self.features is None:
            self.grid = batch["image_grid_thw"].to(device)
            pixels = batch["pixel_values"]
            if feature_cache is None:
                self.features = base.visual(pixels.to(device, base.visual.dtype), grid_thw=self.grid)
            else:
                self.features = frozen_features(base, pixels, self.grid, feature_cache)
        return self.grid, self.features


def frozen_features(base, pixels, grid, directory):
    """Optional disk cache, already namespaced by model, processor and runtime."""
    from safetensors.torch import load_file, save_file

    digest = hashlib.sha256(str((pixels.dtype, pixels.shape, grid.tolist())).encode())
    digest.update(memoryview(pixels.contiguous().view(torch.uint8).numpy()))
    key = digest.hexdigest()
    path = directory / key[:2] / (key + ".safetensors")
    if path.exists():
        return load_file(path, device=str(grid.device))["features"]
    features = base.visual(pixels.to(grid.device, base.visual.dtype), grid_thw=grid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        save_file({"features": features.detach().contiguous().cpu()}, str(temp))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return features


def turn_batch(image, row, time_ms, public_answer, reply):
    """Serialize the current 500-ms turn without inheriting the other branch's text."""
    if time_ms < 0 or time_ms >= row["duration_ms"] or time_ms % INTERVAL_MS:
        raise ValueError("training decisions must lie on the in-episode 500-ms grid")
    processor = copy(image.processor)
    processor.image_processor = image
    system = dict(role="system", content=NATIVE_SYSTEM_PROMPT)
    messages = [system, user_message([image.image], time_ms, public_answer, row["question"])]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    complete = processor.apply_chat_template(messages + [dict(role="assistant", content=reply)],
                                             tokenize=False, add_generation_prompt=False)
    if time_ms:
        system_text = processor.apply_chat_template([system], tokenize=False, add_generation_prompt=False)
        if not prefix.startswith(system_text) or not complete.startswith(system_text):
            raise ValueError("system template is not a removable prefix")
        prefix, complete = prefix[len(system_text):], complete[len(system_text):]
    batch = processor(text=[complete], images=image.images, return_tensors="pt")
    prompt = processor(text=[prefix], images=image.images, return_tensors="pt")
    boundary = prompt.input_ids.shape[1]
    if not torch.equal(batch.input_ids[:, :boundary], prompt.input_ids):
        raise ValueError("current-turn supervision boundary mismatch")
    batch["labels"] = batch.input_ids.clone()
    batch["labels"][:, :boundary] = -100
    target = processor.tokenizer.decode(batch.input_ids[0, boundary:], skip_special_tokens=True).strip()
    if target != reply or not (batch["labels"] != -100).any():
        raise ValueError("current-turn target mismatch")
    return batch


def prepare_turn(base, cpu_batch, state, image, feature_cache=None):
    """Only the first branch transfers pixels and runs the frozen visual tower."""
    device = next(base.parameters()).device
    batch = {k: cpu_batch[k].to(device) for k in ("input_ids", "attention_mask", "labels")}
    with torch.no_grad():
        embeddings = base.model.embed_tokens(batch["input_ids"])
        if "pixel_values" in cpu_batch:
            batch["image_grid_thw"], features = image.encode(base, cpu_batch, device, feature_cache)
            mask = batch["input_ids"] == base.config.image_token_id
            if int(mask.sum()) != features.shape[0]:
                raise ValueError("visual feature count mismatch")
            embeddings = embeddings.masked_scatter(mask.unsqueeze(-1).expand_as(embeddings),
                                                   features.to(embeddings.dtype))
        positions, _ = base.get_rope_index(batch["input_ids"], batch.get("image_grid_thw"),
                                          None, None, batch["attention_mask"])
        positions = positions + state.next_position
    past = state.cache.get_seq_length()
    length = batch["input_ids"].shape[1]
    inputs = dict(input_ids=batch["input_ids"], inputs_embeds=embeddings,
        position_ids=positions, cache_position=torch.arange(past, past + length, device=device),
        attention_mask=torch.ones((1, past + length), dtype=torch.long, device=device),
        drop_method="none", return_dict=True)
    return inputs, batch["labels"], int(positions.max()) + 1


def turn_loss(base, prepared, state):
    """Differentiate the current turn while retaining detached historical KV."""
    inputs, labels, _ = prepared
    if inputs["cache_position"][0].item() != state.cache.get_seq_length():
        raise ValueError("prepared turn and prefix length differ")
    output = base.model(**inputs, past_key_values=ReadOnlyPrefixCache(state.cache), use_cache=False)
    mask = labels[:, 1:] != -100
    logits = base.lm_head(output.last_hidden_state[:, :-1][mask])
    return torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][mask])


@torch.no_grad()
def commit_turn(base, prepared, state, *, time_ms, reply):
    """Append one canonical teacher turn after its gradient branches finish."""
    inputs, _, next_position = prepared
    expected_time = 0 if state.last_time_ms < 0 else state.last_time_ms + INTERVAL_MS
    if time_ms != expected_time or inputs["cache_position"][0].item() != state.cache.get_seq_length():
        raise ValueError("non-contiguous teacher history")
    old_training = base.model.training
    base.model.eval()
    try:
        output = base.model(**inputs, past_key_values=state.cache, use_cache=True)
    finally:
        base.model.train(old_training)
    state.cache = output.past_key_values
    state.next_position = next_position
    state.last_time_ms = time_ms
    if reply != "NO REPLY":
        state.public_answer = reply
    if any(x.requires_grad for x in state.cache.key_cache + state.cache.value_cache):
        raise ValueError("teacher cache contains an autograd graph")

