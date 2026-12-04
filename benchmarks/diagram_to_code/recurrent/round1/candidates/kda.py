import math

import torch


def forward(q, k, v, f, beta, a, dt, initial, lower):
    batch, steps, heads, dk = q.shape
    dv = v.shape[-1]
    query_dtype = q.dtype

    q = q.float()
    k = k.float()
    v = v.float()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    q = q / math.sqrt(dk)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)

    log_decay = lower * torch.sigmoid(
        a.float().exp().reshape(1, 1, heads, 1)
        * (f.float() + dt.float().reshape(1, 1, heads, dk))
    )
    decay = log_decay.exp()
    beta = torch.sigmoid(beta.float())

    state = (
        torch.zeros(batch, heads, dk, dv, dtype=torch.float32, device=q.device)
        if initial is None
        else initial.float()
    )
    outputs = []
    for t in range(steps):
        kt = k[:, t]
        state = decay[:, t].unsqueeze(-1) * state
        predicted = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = beta[:, t].unsqueeze(-1) * (v[:, t] - predicted)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        yt = (state * q[:, t].unsqueeze(-1)).sum(dim=-2)
        outputs.append(yt)

    if outputs:
        y = torch.stack(outputs, dim=1).to(query_dtype)
    else:
        y = torch.empty(batch, 0, heads, dv, dtype=query_dtype, device=q.device)
    return y, state
