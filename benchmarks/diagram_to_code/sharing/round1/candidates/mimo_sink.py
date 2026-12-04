import math

import torch
import torch.nn.functional as F


def forward(q, k, v, sink, mask, value_scale, out_weight):
    batch, heads, query_len, head_dim = q.shape
    kv_heads = k.shape[1]
    value_dim = v.shape[-1]
    group_size = heads // kv_heads

    k = k.repeat_interleave(group_size, dim=1)
    v = (v * value_scale).repeat_interleave(group_size, dim=1)

    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
    scores = scores + mask

    if sink is not None:
        sink_logits = sink.view(1, heads, 1, 1).expand(batch, heads, query_len, 1)
        scores = torch.cat((scores, sink_logits), dim=-1)
        probs = torch.softmax(scores, dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)

    context = torch.matmul(probs, v)
    context = context.transpose(1, 2).reshape(batch, query_len, heads * value_dim)
    y = F.linear(context, out_weight)
    return y, probs
