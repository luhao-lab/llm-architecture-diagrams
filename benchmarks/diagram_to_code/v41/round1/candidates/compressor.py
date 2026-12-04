import torch


def forward(values, logits, r, kv_state, score_state, start, gain, eps):
    def rms_norm(x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain

    if r == 1:
        latent = rms_norm(values) if values.shape[1] else None
        return latent, None, None

    new_kv_state = kv_state.clone()
    new_score_state = score_state.clone()
    complete_groups = []
    for offset in range(values.shape[1]):
        slot = (start + offset) % r
        new_kv_state[:, slot, :] = values[:, offset, :]
        new_score_state[:, slot, :] = logits[:, offset, :]
        if slot == r - 1:
            weights = torch.softmax(new_score_state, dim=1)
            pooled = (weights * new_kv_state).sum(dim=1)
            complete_groups.append(pooled)

    latent = rms_norm(torch.stack(complete_groups, dim=1)) if complete_groups else None
    return latent, new_kv_state, new_score_state
