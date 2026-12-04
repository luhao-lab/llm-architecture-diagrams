import torch
import torch.nn.functional as F


def forward(x, msg, wd, wf, wg, eps):
    x_float = x.float()
    msg_float = msg.float()
    x_norm = x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + eps)
    msg_norm = msg_float * torch.rsqrt(msg_float.square().mean(dim=-1, keepdim=True) + eps)
    combined = torch.cat((x_norm, msg_norm), dim=-1)
    bottleneck = F.linear(combined, wd.float())
    forget_gate = torch.tanh(F.linear(bottleneck, wf.float()))
    message_gate = torch.tanh(F.linear(bottleneck, wg.float()))
    return (1.0 - forget_gate) * x_float + message_gate * msg_float
