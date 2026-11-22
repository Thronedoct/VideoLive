"""Causal turn-local gradients with a persistent, detached teacher KV history."""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from videolive.models.mmduet2 import native_prompt, NATIVE_SYSTEM_PROMPT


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


def turn_batch(processor, row, frames, time_ms, public_answer, reply, *, first=False):
    """Serialize one 500-ms user/assistant turn with current media only."""
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    if time_ms < 0 or time_ms >= row["duration_ms"] or time_ms % 500:
        raise ValueError("training decisions must lie on the in-episode 500-ms grid")
    content = []
    for frame in frames:
        if not time_ms - 500 < frame["media_time_ms"] <= time_ms:
            raise ValueError("turn media must belong to the current causal chunk")
        with Image.open(Path(frame["path"])) as image:
            content.append(dict(type="image", image=image.convert("RGB").copy()))
    content.append(dict(type="text", text=native_prompt(time_ms, public_answer, row["question"])))
    system = dict(role="system", content=NATIVE_SYSTEM_PROMPT)
    messages = [system, dict(role="user", content=content)]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    complete = processor.apply_chat_template(messages + [dict(role="assistant", content=reply)],
                                             tokenize=False, add_generation_prompt=False)
    if not first:
        system_text = processor.apply_chat_template([system], tokenize=False, add_generation_prompt=False)
        if not prefix.startswith(system_text) or not complete.startswith(system_text):
            raise ValueError("system template is not a removable prefix")
        prefix, complete = prefix[len(system_text):], complete[len(system_text):]
    images, videos = process_vision_info(messages)
    batch = processor(text=[complete], images=images, videos=videos, return_tensors="pt")
    prompt = processor(text=[prefix], images=images, videos=videos, return_tensors="pt")
    boundary = prompt.input_ids.shape[1]
    if not torch.equal(batch.input_ids[:, :boundary], prompt.input_ids):
        raise ValueError("current-turn supervision boundary mismatch")
    batch["labels"] = batch.input_ids.clone()
    batch["labels"][:, :boundary] = -100
    target = processor.tokenizer.decode(batch.input_ids[0, boundary:], skip_special_tokens=True).strip()
    if target != reply or not (batch["labels"] != -100).any():
        raise ValueError("current-turn target mismatch")
    return batch


def prepare_turn(base, cpu_batch, state, *, visual_cache=None, visual_key=None):
    """Use native visual features and multimodal positions for the next turn."""
    device = next(base.parameters()).device
    batch = {k: v.to(device) for k, v in cpu_batch.items()}
    with torch.no_grad():
        embeddings = base.model.embed_tokens(batch["input_ids"])
        if "pixel_values" in batch:
            cached = visual_cache.get(visual_key) if visual_cache is not None else None
            if cached is not None:
                cached_pixels, cached_grid, features = cached
                if (not torch.equal(cached_pixels, cpu_batch["pixel_values"])
                        or not torch.equal(cached_grid, cpu_batch["image_grid_thw"])):
                    raise ValueError("visual cache key maps to different media tensors")
            else:
                features = base.visual(batch["pixel_values"].to(base.visual.dtype),
                                       grid_thw=batch["image_grid_thw"])
                if visual_cache is not None:
                    visual_cache[visual_key] = (cpu_batch["pixel_values"],
                                                cpu_batch["image_grid_thw"], features)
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
    expected_time = 0 if state.last_time_ms < 0 else state.last_time_ms + 500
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

