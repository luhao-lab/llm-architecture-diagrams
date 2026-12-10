# 稀疏注意力抽象验收 · Qwen4 QSA 与 DeepSeek V4.1 Flash

对照基线为 `ef6f32e1`。本轮新增可执行参考及源码对照，覆盖 QSA 的选块到 KV 索引，以及 DeepSeek V4.1 Flash 的共享状态调度。

| 路径 | 实际复用 | 保留的模型语义 | 验收范围 |
|---|---|---|---|
| Qwen4-35B-A3B QSA | 共享 `select_topk` 接收候选分数和可见性。输出物理 KV 位置后，可直接使用现有 `topk_additive_mask`。 | QSA 用 token 预算派生完整组预算，把选中组展开到 token，追加预算外的因果尾部，再依据累计计数映射到物理 KV 位置。 | 从固定源码提取 `select_compression_indices`，对照因果 prefill、批内 padding、packed 边界、续跑、单 token decode、无完整组、零预算和静态前缀。另核对掩码落在正确 KV 位置。 |
| DeepSeek V4.1 Flash | 复用 `StateSlot`、`ExecutionStep` 和 `ExecutionPlan`，现有 Compressor、Indexer 和共享 KV 注意力组件保留各自的数值参考。 | Full 发布全局 KV 与 Index K，Reindex 读共享银行并生成自己的 Top-K，Reuse 读取最近发布的 Top-K。L20 发布候选掩码供后续 Reindex 使用。 | 以固定配置生成 40 层 prefill/decode 计划。以固定源码的 `Attention._compress_kv`、`_compress_topk_idxs` 对照各层取到的全局 KV 和 Top-K 来源。量化、RoPE、压缩和打分在本调度测试中由小张量测试替身承接，已有组件数值对照单独运行。 |

V4.1 的跨层共享计划记录四份全局 KV、四份 Index K，均是序列级状态。八份 Top-K 和一份候选掩码都是本次前向内的数据。调度记录依赖关系，未估算张量的物理峰值驻留、局部滑窗、压缩尾部或量化开销。候选掩码只连到重算索引的层，Reuse 只依赖已经发布的 Top-K 结果和全局 KV。

QSA 的压缩 Q/K 投影、分组池化、RoPE、缓存追加和 Gated GQA 输出还需完整绑定。DeepSeek V4.1 Flash 的调度已能独立表达，完整模型 Builder 仍需将各组件接到实际 Forward。两条路径可以共享选择算子或状态类型，同时各自保留选择单位、缓存坐标和读写策略。等完整计算接通后，再从执行路径生成主图，并用独立图到代码重建测试判断图是否足够表达这些规则。

## 复现

```sh
python -m unittest discover -s tests -p 'test_reference_sparse_abstraction.py' -v
python -m unittest discover -s tests -p 'test_reference*.py' -v
```

[QSA 参考](../src/llm_architecture_diagrams/reference/qsa.py) · [V4.1 状态计划](../src/llm_architecture_diagrams/reference/deepseek_v41_state.py) · [固定源码对照](../tests/test_reference_sparse_abstraction.py) · [现有组件对照](../tests/test_reference_attention_extended.py)
