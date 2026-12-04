import torch
import torch.nn.functional as F


def _rms_norm(x, gain=None):
    compute = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    normalized = compute * torch.rsqrt(compute.square().mean(dim=-1, keepdim=True) + 1e-6)
    if gain is not None:
        normalized = normalized * gain
    return normalized.to(x.dtype)


def _rope(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


def forward(x, q_weight, k_weight, o_weight, q_gain, k_gain, cos, sin):
    batch_size, sequence_length, _ = x.shape
    head_dim = q_gain.numel()
    q_heads = q_weight.shape[0] // head_dim
    kv_heads = k_weight.shape[0] // head_dim

    query = F.linear(x, q_weight).reshape(batch_size, sequence_length, q_heads, head_dim)
    shared = F.linear(x, k_weight).reshape(batch_size, sequence_length, kv_heads, head_dim)

    query = _rms_norm(query, q_gain).transpose(1, 2)
    key = _rms_norm(shared, k_gain).transpose(1, 2)
    value = _rms_norm(shared).transpose(1, 2)

    query = _rope(query, cos, sin)
    key = _rope(key, cos, sin)

    group_size = q_heads // kv_heads
    attention_key = key.repeat_interleave(group_size, dim=1)
    attention_value = value.repeat_interleave(group_size, dim=1)
    scores = query @ attention_key.transpose(-1, -2)
    mask = torch.ones((sequence_length, sequence_length), dtype=torch.bool, device=x.device).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))

    softmax_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
    probs = torch.softmax(scores, dim=-1, dtype=softmax_dtype).to(attention_value.dtype)
    heads = probs @ attention_value
    flattened = heads.transpose(1, 2).reshape(batch_size, sequence_length, q_heads * head_dim)
    output = F.linear(flattened, o_weight)
    return output, key, value
