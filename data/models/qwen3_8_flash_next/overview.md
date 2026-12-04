# Qwen3.8-Flash-Next — architectural facts from the official model card

Source: https://huggingface.co/Qwen/Qwen3.8-Flash-Next#model-overview

- Multimodal causal LM, 125B language-model parameters with 6B activated; additional 51B n-gram embedding and 4B MTP weights. Native context 262,144 tokens; official extended context up to 1,000,000.
- Hidden width 2,560; padded vocabulary and LM output 248,320. Vision encoder produces embeddings for the language backbone.
- Forty-eight independent decoder layers use twelve repeats of a four-layer schedule: three Gated DeltaNet + MoE layers and then one Qwen Sparse Attention + MoE layer.
- Gated Residual: four branches, bottleneck rank 320. N-gram Embedding uses two- and three-grams, base 20,000,000, at decoder layer two.
- Gated DeltaNet: 16 Q/K heads, 48 V heads, head dimension 128.
- Qwen Sparse Attention (QSA): 24 Q heads, two KV heads, head dimension 256 and 64 rotary dimensions. MQA indexer 4 Q heads / one shared key head with dimension 128; limit 512 blocks or 2,048 tokens.
- MoE: 512 routed experts, ten chosen and one shared for each token; intermediate width 640.
- MTP: one layer; training over multiple steps.
