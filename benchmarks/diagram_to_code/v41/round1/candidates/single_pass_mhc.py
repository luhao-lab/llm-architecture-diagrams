import torch
import torch.nn.functional as F


def _wrapper(x, prev, weight, scale, bias, steps, norm_eps, hc_eps, core):
    n = x.shape[-2]
    flat = x.flatten(-2).float()
    flat = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    logits = F.linear(flat, weight)
    pre_logits, post_logits, comb_logits = logits.split((n, n, n * n), dim=-1)
    pre_bias, post_bias, comb_bias = bias.split((n, n, n * n), dim=-1)

    next_pre = torch.sigmoid(pre_logits * scale[0] + pre_bias) + hc_eps
    post = 2 * torch.sigmoid(post_logits * scale[1] + post_bias)
    comb = (comb_logits * scale[2] + comb_bias).unflatten(-1, (n, n))
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(steps - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)

    core_input = (prev.unsqueeze(-1) * x).sum(dim=-2)
    core_output = core(core_input)
    expanded = post.unsqueeze(-1) * core_output.unsqueeze(-2)
    mixed = comb.transpose(-1, -2) @ x
    return expanded + mixed, next_pre


def forward(x, prev, wa, sa, ba, wf, sf, bf, steps, norm_eps, hc_eps, attn, ffn):
    x, prev = _wrapper(x, prev, wa, sa, ba, steps, norm_eps, hc_eps, attn)
    return _wrapper(x, prev, wf, sf, bf, steps, norm_eps, hc_eps, ffn)
