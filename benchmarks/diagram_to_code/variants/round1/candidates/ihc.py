import torch
import torch.nn.functional as F


def forward(x, w, base, scale, head_w, head_base, head_scale, eps, norm_eps, magnitude, core):
    n = x.shape[-2]
    flat = x.flatten(-2).float()
    rms_scale = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    logits = F.linear(flat, w.float()) * rms_scale
    pre_logits, post_logits = logits.split(n, dim=-1)
    pre = torch.sigmoid(pre_logits * scale[0].float() + base[:n].float()) + eps
    post = magnitude * torch.sigmoid(post_logits * scale[1].float() + base[n:].float()) + eps
    collapsed = (pre.unsqueeze(-1) * x.float()).sum(dim=-2).to(x.dtype)
    output = core(collapsed)
    updated = (x.float() + post.unsqueeze(-1) * output.float().unsqueeze(-2)).to(x.dtype)

    flat = updated.flatten(-2).float()
    rms_scale = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    logits = F.linear(flat, head_w.float()) * rms_scale
    head_pre = torch.sigmoid(logits * head_scale.float() + head_base.float()) + eps
    final = (head_pre.unsqueeze(-1) * updated.float()).sum(dim=-2).to(updated.dtype)
    return collapsed, post, updated, final
