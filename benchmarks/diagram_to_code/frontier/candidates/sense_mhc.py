import torch
import torch.nn.functional as F


def forward(x, w, bias, steps, pre_scale, core):
    batch, time, streams, width = x.shape
    flat = x.reshape(batch, time, streams * width).float()
    normalized = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-6)
    logits = F.linear(normalized, w.float(), bias.float())
    pre_logits, post_logits, mix_logits = logits.split(
        [streams, streams, streams * streams], dim=-1
    )
    pre = pre_logits.sigmoid().to(x.dtype)
    post = 2.0 * post_logits.sigmoid()

    log_mix = mix_logits.reshape(batch, time, streams, streams)
    for _ in range(steps):
        log_mix = log_mix - torch.logsumexp(log_mix, dim=-1, keepdim=True)
        log_mix = log_mix - torch.logsumexp(log_mix, dim=-2, keepdim=True)
    mix = log_mix.exp().to(x.dtype)

    branch = (pre.unsqueeze(-2) @ x).squeeze(-2) * pre_scale
    branch_output = core(branch)
    post = post.to(branch_output.dtype)
    updated = mix @ x + post.unsqueeze(-1) * branch_output.unsqueeze(-2)
    return branch, post, mix, updated
