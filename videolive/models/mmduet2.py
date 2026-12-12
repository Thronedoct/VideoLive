"""Native incremental MMDuet2 replies and independent content queries."""

from importlib import import_module, util
from pathlib import Path
import sys
from types import SimpleNamespace

from .media import FrameCache, INTERVAL_MS

NATIVE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Your task is to answer questions based on "
    "continuously incoming video frames. Your responses should include "
    "information from the video since your last reply (if any). If the "
    "information in this segment of the video cannot answer the question, "
    'output "NO REPLY".'
)
CONTENT_PROMPT = (
    "You are a visual state classifier. Use the video received so far. "
    "Report your best current answer to the question, even when uncertain. "
    "Respond with concise answer text."
)


def native_prompt(time_ms, public, question):
    parts = []
    if question:
        parts.append(f"Question: {question}")
    if public:
        parts.append(f'Current public answer: "{public}".')
    parts.append(f"Current stream time: {time_ms} ms.")
    return " ".join(parts)


def user_message(images, time_ms, public, question):
    content = [dict(type="image", image=image) for image in images]
    content.append(dict(type="text", text=native_prompt(time_ms, public, question)))
    return dict(role="user", content=content)


def native_action(reply, public):
    text = reply.replace("<|im_end|>", "").strip()
    if not text or text.upper().startswith("NO REPLY"):
        return "WAIT", ""
    return ("ANSWER" if public is None else "REPAIR"), text


def load_base(weights, upstream, device):
    import torch
    from transformers import AutoProcessor
    # Import the installed vision processor before exposing upstream model code.
    import_module("qwen_vl_utils")

    upstream = Path(upstream).resolve()
    sys.path.insert(0, str(upstream))
    module = import_module("qwen2_5_vl")
    if not Path(module.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("Use the qwen2_5_vl package from the specified MMDuet2 source")
    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    model = module.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(weights), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True).eval().to(device)
    return model, processor


def configure_attention(model, *, training):
    """All native models use the same vision kernel. Only inference may trim logits."""
    from .prefill import install
    from .vision_attention import install_grouped_vision_attention

    install_grouped_vision_attention(model)
    if not training:
        install(model)


def load_client(weights, upstream, adapter, device):
    model, processor = load_base(weights, upstream, device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter)).get_base_model().eval()
    configure_attention(model, training=False)
    source = Path(upstream) / "inference.py"
    spec = util.spec_from_file_location("videolive_native_mmduet", source)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    options = SimpleNamespace(system_prompt=NATIVE_SYSTEM_PROMPT, input_assistant_turns=False,
                              do_sample=False, temperature=1.0, top_k=40)
    return NativeSession(module.ProactiveInferenceClient(args=options, model=model, processor=processor))


class NativeSession:
    def __init__(self, client):
        self.client = client
        self.frames = FrameCache()

    def clear_frames(self):
        self.frames.clear()

    def reset(self, system_prompt):
        self.client.system_prompt = system_prompt
        self.client.reset()
        self.client.set_fps(frame_interval=INTERVAL_MS / 1000)
        self.first = True

    def turn(self, frame_paths, time_ms, public, question):
        query = user_message((self.frames.get(p) for p in frame_paths), time_ms, public, question)
        if self.first:
            self.client.input_query_stream([query])
            self.first = False
        else:
            self.client.query_queue.append(query)
        conversation = self.client.inference(debug_print=False)["conversation"]
        if not conversation or conversation[-1]["role"] != "assistant":
            raise ValueError("Missing native assistant turn")
        return native_action(conversation[-1]["content"], public)
