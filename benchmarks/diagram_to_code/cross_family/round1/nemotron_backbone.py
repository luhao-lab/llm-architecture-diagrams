def schedule() -> list[str]:
    pair = ['mamba', 'moe']
    triple = ['mamba', 'attention', 'moe']
    return (pair * 2 + triple) * 5 + pair * 3 + triple + pair * 4


def forward(token_ids, embedding, layers, final_norm, lm_head):
    plan = schedule()
    if len(layers) != len(plan):
        raise ValueError(f'Expected {len(plan)} independent blocks, got {len(layers)}')

    x = embedding(token_ids)
    for kind, layer in zip(plan, layers):
        x = x + layer['op'](layer['norm'](x), kind)
    return lm_head(final_norm(x))
