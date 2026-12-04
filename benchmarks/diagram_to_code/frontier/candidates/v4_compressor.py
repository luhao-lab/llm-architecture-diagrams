import torch


def forward(values, logits, ape, r, kv_state, score_state, start_pos):
    batch_size, token_count, channels = values.shape
    overlap = r == 4
    channel_groups = 2 if overlap else 1
    feature_dim = channels // channel_groups
    current_bank = r if overlap else 0

    new_kv_state = kv_state.clone().float()
    new_score_state = score_state.clone().float()
    values = values.float()
    logits = logits.float()
    ape = ape.float()
    completed = []

    for token_index in range(token_count):
        position = start_pos + token_index
        offset = position % r
        slot = current_bank + offset
        new_kv_state[:, slot, :] = values[:, token_index, :]
        new_score_state[:, slot, :] = logits[:, token_index, :] + ape[offset]

        if offset != r - 1:
            continue

        if overlap:
            group_values = torch.cat((
                new_kv_state[:, :r, :feature_dim],
                new_kv_state[:, r:, feature_dim:],
            ), dim=1)
            group_scores = torch.cat((
                new_score_state[:, :r, :feature_dim],
                new_score_state[:, r:, feature_dim:],
            ), dim=1)
        else:
            group_values = new_kv_state.clone()
            group_scores = new_score_state.clone()

        weights = torch.softmax(group_scores, dim=1)
        completed.append((weights * group_values).sum(dim=1))

        if overlap:
            new_kv_state[:, :r, :] = new_kv_state[:, r:, :].clone()
            new_score_state[:, :r, :] = new_score_state[:, r:, :].clone()

    if completed:
        pooled = torch.stack(completed, dim=1)
    else:
        pooled = values.new_empty((batch_size, 0, feature_dim))

    return pooled, new_kv_state, new_score_state
