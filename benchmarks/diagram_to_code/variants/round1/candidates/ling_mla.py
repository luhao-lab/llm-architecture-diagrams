import torch
import torch.nn.functional as F


def rms_norm(z, gain, eps):
    normalized = z.float() * torch.rsqrt(z.float().square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(z.dtype) * gain


def forward(x, q, q_up, q_gain, kv, kv_up, kv_gain, gate, out,
            h, nope, rope, vd, eps, rope_fn, mask, prev_k, prev_v):
    batch, length, _ = x.shape
    query = F.linear(x, q)
    if q_up is not None:
        query = F.linear(rms_norm(query, q_gain, eps), q_up)
    query = query.reshape(batch, length, h, nope + rope).transpose(1, 2)
    q_nope, q_rot = query.split((nope, rope), dim=-1)

    compressed = F.linear(x, kv)
    latent, k_rot = compressed.split((kv.shape[0] - rope, rope), dim=-1)
    expanded = F.linear(rms_norm(latent, kv_gain, eps), kv_up)
    expanded = expanded.reshape(batch, length, h, nope + vd).transpose(1, 2)
    k_nope, value = expanded.split((nope, vd), dim=-1)

    q_rot, k_rot = rope_fn(q_rot, k_rot.unsqueeze(1))
    query = torch.cat((q_nope, q_rot), dim=-1)
    key = torch.cat((k_nope, k_rot.expand(-1, h, -1, -1)), dim=-1)

    if prev_k is not None:
        key = torch.cat((prev_k, key), dim=2)
    if prev_v is not None:
        value = torch.cat((prev_v, value), dim=2)

    scores = torch.matmul(query, key.transpose(-2, -1)) * (nope + rope) ** -0.5
    if mask is not None:
        scores = scores + mask
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attended = torch.matmul(weights, value)
    head_gate = torch.sigmoid(F.linear(x, gate).float()).to(attended.dtype)
    attended = attended.transpose(1, 2) * head_gate.unsqueeze(-1)
    y = F.linear(attended.reshape(batch, length, h * vd), out)
    return y, key, value
