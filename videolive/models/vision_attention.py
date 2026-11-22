"""Block-diagonal vision attention through independent native attention groups."""

from types import MethodType


def grouped_attention(q, k, v, cu_seqlens):
    """Evaluate the same full/window attention groups as a block-diagonal mask.

    Inputs have shape [patches, heads, head_dim]. Each cumulative-length group
    attends to itself. Queries are tiled with the full native key sequence and block mask.
    """
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    boundaries = cu_seqlens.tolist()
    if boundaries[0] != 0 or boundaries[-1] != q.shape[0]:
        raise ValueError("attention groups must span the patch sequence")
    membership = torch.empty(q.shape[0], device=q.device, dtype=torch.long)
    for group, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if end <= start:
            raise ValueError("attention groups must have positive length")
        membership[start:end] = group
    qh, kh, vh = (x.transpose(0, 1) for x in (q, k, v))
    result = []
    # Full key length preserves the native masked-softmax reduction shape.
    for start in range(0, q.shape[0], 512):
        end = min(start + 512, q.shape[0])
        mask = (membership[start:end, None] == membership[None, :]).unsqueeze(0)
        result.append(scaled_dot_product_attention(
            qh[:, start:end], kh, vh, mask, dropout_p=0.0, is_causal=False))
    return torch.cat(result, dim=1).transpose(0, 1)


def install_grouped_vision_attention(model):
    """Install equivalent attention-group execution on a training model instance."""
    import importlib
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    native = importlib.import_module(type(base.visual.blocks[0].attn).__module__)
    rotate = native.apply_rotary_pos_emb_vision

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        import torch
        length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos().float(), emb.sin().float()
        else:
            cos, sin = position_embeddings
        q, k = rotate(q, k, cos, sin)
        output = grouped_attention(q, k, v, cu_seqlens)
        return self.proj(output.reshape(length, -1))

    for block in base.visual.blocks:
        if type(block.attn).__name__ != "Qwen2_5_VLVisionSdpaAttention":
            raise ValueError("expected native SDPA vision attention")
        block.attn.forward = MethodType(forward, block.attn)
    return len(base.visual.blocks)
