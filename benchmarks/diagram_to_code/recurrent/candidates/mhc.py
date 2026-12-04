import torch
import torch.nn.functional as F


def forward(x, w, base, scale, n_iters, eps, norm_eps, core):
    B, T, N, D = x.shape
    streams = x.float()
    flat = streams.reshape(B, T, N * D)
    flat = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    projected = F.linear(flat, w.float())
    pre_logits, post_logits, comb_logits = projected.split((N, N, N * N), dim=-1)
    pre_bias, post_bias, comb_bias = base.float().split((N, N, N * N), dim=-1)
    scales = scale.float()

    pre = torch.sigmoid(scales[0] * pre_logits + pre_bias) + eps
    post = 2 * torch.sigmoid(scales[1] * post_logits + post_bias)
    comb_logits = (scales[2] * comb_logits + comb_bias).reshape(B, T, N, N)
    comb = torch.softmax(comb_logits, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(n_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    collapsed = (pre.unsqueeze(-1) * streams).sum(dim=-2).to(x.dtype)
    core_output = core(collapsed)
    mixed = comb.transpose(-1, -2) @ streams
    y = (post.unsqueeze(-1) * core_output.float().unsqueeze(-2) + mixed).to(x.dtype)
    return collapsed, post, comb, y
