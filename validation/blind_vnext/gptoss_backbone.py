"""Backbone control flow reconstructed from the gpt-oss-20b diagram.

The diagram specifies 24 independent pre-norm layers, alternating sliding
and full attention, followed by final RMSNorm and the LM head. It does not
specify parameter tying between embedding and LM head, the exact RMSNorm
epsilon, tensor dtypes, or runtime KV cache management. The supplied
operators encapsulate those implementation details.
"""


def schedule() -> list[str]:
    return ["sliding_attention", "full_attention"] * 12


def forward(token_ids, embedding, layers, final_norm, lm_head):
    modes = schedule()
    if len(layers) != len(modes):
        raise ValueError("Expected 24 independent layers")

    x = embedding(token_ids)
    for layer, mode in zip(layers, modes):
        x = x + layer["attention"](layer["attention_norm"](x), mode)
        x = x + layer["ffn"](layer["ffn_norm"](x))

    return lm_head(final_norm(x))
