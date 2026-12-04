import torch
import torch.nn.functional as F


def forward(x, in_weight, conv_weight, out_weight, history=None):
    batch_size, seq_len, channels = x.shape
    kernel_size = conv_weight.shape[-1]

    b, c, projected_x = F.linear(x, in_weight).chunk(3, dim=-1)
    features = (b * projected_x).transpose(1, 2)

    if history is None:
        history = features.new_zeros(batch_size, channels, kernel_size - 1)
    conv_input = torch.cat((history, features), dim=-1)
    new_history = conv_input[..., seq_len:]

    if seq_len == 0:
        return F.linear(projected_x * c, out_weight), new_history

    convolved = F.conv1d(conv_input, conv_weight, groups=channels)
    gated = convolved.transpose(1, 2) * c
    output = F.linear(gated, out_weight)
    return output, new_history
