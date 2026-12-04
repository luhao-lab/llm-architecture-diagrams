import torch
import torch.nn.functional as F


def forward(q, shared_k, shared_v, q_gain, cos, sin, mask, out_weight, eps):
    """Compute the local GQA output of a KV-sharing consumer layer."""
    batch, tokens, heads, head_dim = q.shape
    kv_heads = shared_k.shape[1]
    q_dtype = q.dtype

    # Normalize the consumer's Q heads over their respective head dimensions.
    q_float = q.float()
    q = (q_float * torch.rsqrt(q_float.square().mean(dim=-1, keepdim=True) + eps))
    q = (q * q_gain.float()).to(q_dtype)

    # Apply RoPE only to the consumer Q, since the producer processed K/V.
    first, second = q.chunk(2, dim=-1)
    q_rotated_half = torch.cat((-second, first), dim=-1)
    q = q * cos.unsqueeze(2) + q_rotated_half * sin.unsqueeze(2)
    q = q.transpose(1, 2)

    # Contiguous groups of Q heads share each producer K/V head.
    group_size = heads // kv_heads
    k = shared_k.repeat_interleave(group_size, dim=1)
    v = shared_v.repeat_interleave(group_size, dim=1)

    # The figure specifies a score scale of 1.0; the mask is precomputed.
    scores = torch.matmul(q, k.transpose(-2, -1)) + mask
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
    context = torch.matmul(probabilities, v)
    context = context.transpose(1, 2).reshape(batch, tokens, heads * head_dim)
    return F.linear(context, out_weight)
