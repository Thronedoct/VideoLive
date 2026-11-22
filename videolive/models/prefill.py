"""Tile native decoder attention queries with the complete key sequence."""

from dataclasses import dataclass
from types import MethodType


@dataclass
class CausalRows:
    positions: object
    sliding_window: object


def install(model, chunk_size=512):
    import importlib
    import torch

    if getattr(model, "_bounded_prefill", False):
        return
    decoder = model.model
    threshold = max(chunk_size, decoder.config.sliding_window or 32768)
    native = importlib.import_module(type(decoder).__module__)
    original_mask = decoder._update_causal_mask

    def mask(
        self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions
    ):
        if input_tensor.shape[1] < threshold:
            return original_mask(
                attention_mask, input_tensor, cache_position, past_key_values, output_attentions
            )
        if self.training or output_attentions or input_tensor.shape[0] != 1:
            raise ValueError("bounded native attention requires single-session inference")
        if attention_mask is not None and (
            attention_mask.ndim != 2 or not bool(attention_mask.all())
        ):
            raise ValueError("bounded native attention requires unpadded causal input")
        return CausalRows(cache_position, self.config.sliding_window)

    decoder._update_causal_mask = MethodType(mask, decoder)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
    ):
        if not isinstance(attention_mask, CausalRows):
            return self._original_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, length, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, length, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, length, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, length, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = native.apply_multimodal_rotary_pos_emb(
            q, k, cos, sin, self.rope_scaling["mrope_section"]
        )
        if past_key_value is not None:
            k, v = past_key_value.update(
                k, v, self.layer_idx, dict(sin=sin, cos=cos, cache_position=cache_position)
            )
        k = native.repeat_kv(k, self.num_key_value_groups).contiguous()
        v = native.repeat_kv(v, self.num_key_value_groups).contiguous()
        q = q.contiguous()

        keys = torch.arange(k.shape[-2], device=q.device)
        outputs = []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            pos = attention_mask.positions[start:end, None]
            blocked = keys[None, :] > pos
            if attention_mask.sliding_window is not None:
                blocked |= keys[None, :] <= pos - attention_mask.sliding_window
            additive = torch.zeros(blocked.shape, dtype=q.dtype, device=q.device)
            additive.masked_fill_(blocked, torch.finfo(q.dtype).min)
            outputs.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, start:end],
                    k,
                    v,
                    attn_mask=additive[None, None],
                    dropout_p=0.0,
                    is_causal=False,
                )
            )
        output = (
            torch.cat(outputs, dim=2)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, length, self.hidden_size)
        )
        return self.o_proj(output), None, past_key_value

    for layer in decoder.layers:
        if type(layer.self_attn).__name__ != "Qwen2_5_VLSdpaAttention":
            raise ValueError("native SDPA decoder required")
        layer.self_attn._original_forward = layer.self_attn.forward
        layer.self_attn.forward = MethodType(forward, layer.self_attn)

    # Project the last tile to preserve the multi-token projection used during prefill.
    def final_tile(module, inputs):
        if module.training or torch.is_grad_enabled():
            raise ValueError("generation-only language-head projection")
        if inputs[0].shape[1] < threshold:
            return inputs
        return (inputs[0][:, -chunk_size:, :],)

    model.lm_head.register_forward_pre_hook(final_tile)
    model._bounded_prefill = True
