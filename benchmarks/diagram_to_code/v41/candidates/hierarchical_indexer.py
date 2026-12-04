import math

import torch
import torch.nn.functional as F


def forward(q, key, w, ratio, start, k, offset, block, top_blocks, mode, candidate_mask):
    batch, time, heads, dim = q.shape
    groups = key.shape[1]
    width = min(k, groups)
    positions = torch.arange(groups, device=q.device)
    completed = torch.arange(start + 1, start + time + 1, device=q.device) // ratio
    causal = positions[None, None, :] < completed[None, :, None]

    dots = torch.einsum('bthd,bgd->bthg', q.float(), key.float())
    weights = w.float() / math.sqrt(heads * dim)
    scores = (dots.relu() * weights.unsqueeze(-1)).sum(dim=2)
    scores = scores.masked_fill(~causal, -torch.inf)

    mask = None
    if mode == 'source':
        if groups == 0:
            mask = torch.zeros((batch, time, groups), dtype=torch.bool, device=q.device)
        else:
            block_count = math.ceil(groups / block)
            padded = F.pad(scores, (0, block_count * block - groups), value=-torch.inf)
            block_scores = padded.reshape(batch, time, block_count, block).amax(dim=-1)

            block_ids = torch.arange(block_count, device=q.device)
            newest = (completed - 1) // block
            block_scores = block_scores.masked_fill(
                (block_ids[None, None, :] == newest[None, :, None])
                & (completed[None, :, None] > 0),
                torch.inf,
            )
            values, chosen = block_scores.topk(min(top_blocks, block_count), dim=-1)
            selected_blocks = torch.zeros_like(block_scores, dtype=torch.bool)
            selected_blocks.scatter_(-1, chosen, values != -torch.inf)
            mask = selected_blocks.repeat_interleave(block, dim=-1)[..., :groups]
    elif mode == 'reindex':
        mask = candidate_mask
        scores = scores.masked_fill(~mask, -torch.inf)
    elif mode != 'encoder':
        raise ValueError(f'Unknown indexer mode: {mode}')

    ids = scores.topk(width, dim=-1).indices.sort(dim=-1).values
    valid = ids < completed[None, :, None]
    ids = torch.where(valid, ids + offset, -1).to(torch.int32)
    return ids, mask
