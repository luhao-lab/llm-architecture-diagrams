# Qwen4-35B-A3B — architectural facts from the official model card

Source: https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview

- Multimodal causal LM, 35B language-model parameters with 3B activated; additional 20B n-gram weights and 2B MTP weights. Native context 1,048,576 tokens.
- Hidden width 2,048; padded vocabulary and LM output 248,320. Vision encoder supplies embeddings to the language backbone.
- Forty independent decoder layers: repeat the four-layer sequence ten times, with Gated DeltaNet followed by MoE in each of the first three layers and Qwen Sparse Attention (QSA) followed by MoE in the fourth.
- Gated Residual: four branches, bottleneck rank 256. Each attention and MoE operation has gated read/write around it.
- N-gram Embedding: bigram/trigram tables with size base 10,000,000, applied at the second decoder layer only.
- Gated DeltaNet: 16 Q/K heads, 32 V heads; head dimension 128.
- Qwen Sparse Attention: Q/KV heads 16/2, head dimension 256, RoPE dimension 64. Its MQA indexer has 4 query heads, one shared key head, dimension 128. Selection budget is 512 blocks, equivalent to 2,048 tokens.
- MoE: 256 routed experts, eight selected and one shared per token; expert intermediate width 512.
- MTP: one layer, multi-step training. Keep the depicted text forward scope clear when MTP and the vision path are analyzed separately.
