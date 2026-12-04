import torch


def forward(q, k, counts, block_size, budget, local_blocks):
    batch, heads, query_len, _ = q.shape
    key_len = k.size(-2)
    num_blocks = (key_len + block_size - 1) // block_size
    selected = min(budget, num_blocks)
    if selected == 0:
        empty = torch.empty((batch, heads, query_len, 0), dtype=torch.long, device=q.device)
        return empty, empty.clone()

    prefix = counts[:, :1]
    positions = torch.arange(counts.size(1), device=q.device)[None, :] + prefix - 1
    query_positions = positions[:, counts.size(1) - query_len:]
    slots = torch.arange(key_len, device=q.device)
    mask_positions = slots[None, :] - prefix
    increments = counts[:, 1:] - counts[:, :-1]
    key_valid = mask_positions < 0
    if increments.size(1) > 0:
        indices = mask_positions.clamp(min=0, max=increments.size(1) - 1).long()
        key_valid = key_valid | (increments.gather(1, indices) > 0)

    visible = key_valid[:, None, :] & (slots[None, None, :] <= query_positions[:, :, None])
    scores = torch.einsum('bhtd,bsd->bhts', q, k[:, 0])
    scores = scores.masked_fill(~visible[:, None], -torch.inf)
    padded = torch.nn.functional.pad(scores, (0, num_blocks * block_size - key_len), value=-torch.inf)
    block_scores = padded.reshape(batch, heads, query_len, num_blocks, block_size).amax(dim=-1)

    blocks = torch.arange(num_blocks, device=q.device)[None, None, None, :]
    current_block = (query_positions // block_size)[:, None, :, None]
    local = (blocks <= current_block) & (blocks > current_block - local_blocks)
    local = local & (block_scores != -torch.inf)
    block_scores = block_scores.masked_fill(local, torch.inf)
    values, block_ids = block_scores.topk(selected, dim=-1)
    block_ids = block_ids.masked_fill(values == -torch.inf, -1)

    offsets = torch.arange(block_size, device=q.device)
    token_ids = (block_ids[..., None] * block_size + offsets).flatten(-2)
    token_in_bounds = (token_ids >= 0) & (token_ids < key_len)
    gather_ids = token_ids.clamp(min=0, max=key_len - 1)
    token_visible = visible[:, None, :, :].expand(-1, heads, -1, -1).gather(-1, gather_ids)
    token_ids = token_ids.masked_fill(~(token_in_bounds & token_visible), -1)
    return block_ids, token_ids
