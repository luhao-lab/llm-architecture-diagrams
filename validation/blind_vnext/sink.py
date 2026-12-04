import torch


def forward(q, k, v, sink, mask, scale):
    """Grouped query attention with a learned sink logit per query head."""
    batch_size, num_query_heads, query_length, _ = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_query_heads // num_kv_heads

    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)

    logits = (q @ k.transpose(-1, -2)) * scale
    if mask is not None:
        logits = logits + mask

    # The sink participates in softmax normalization but has no value vector.
    sink_logits = sink.reshape(1, num_query_heads, 1, 1).expand(
        batch_size, -1, query_length, -1
    )
    logits = torch.cat((logits, sink_logits), dim=-1)
    weights = torch.softmax(logits, dim=-1)[..., :-1]
    output = weights.to(v.dtype) @ v
    return output.transpose(1, 2).contiguous()
