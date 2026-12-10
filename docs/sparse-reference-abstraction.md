# 稀疏注意力抽象验收 · Qwen4 QSA 与 DeepSeek V4.1 Flash

初版试点以 `ef6f32e1` 为基线，先验证 QSA 的选块到 KV 索引，以及 DeepSeek V4.1 Flash 的共享状态调度。后续修正与扩展见下文。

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

## 复审与修正

### 第一轮：QSA 的完整 eager attention

接通了 Indexer Q/K 投影、分组均值、组首 RoPE、选块、Gated GQA 和动态状态。共享 GQA 核心、RMSNorm、RoPE、Top-K 和物理 KV 掩码；QSA 保留独立的压缩尾部和组坐标转换。

固定上游 eager 使用 `finfo(dtype).min`，所以全空 query 的 eager 权重是有限的（测试样例为均匀权重）。SDPA 使用布尔掩码，空行可能不同。本参考实现只绑定 eager。普通动态 cache 使用二维累计计数，计数从零起每步只能增加零或一。Packed varlen 使用一维计数，只支持 cache-free 整段 prefill，沿用固定上游 packed 回归测试的调用方式。静态 cache、其他 backend 和 speculative rollback 暂无完整参考对照。

已用固定版 Attention、Indexer、Norm 和 DynamicCompressedLayer 更新分别核对小张量的索引、权重、输出、原始 KV、压缩 Index K 和尾部。输入包含 padding、非对齐缓存续跑和 packed prefill。Eager 掩码的 oracle 用独立的稠密成员判断实现上游语义。

上游固定版本：[Attention 与 Indexer](https://github.com/huggingface/transformers/blob/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292) · [掩码](https://github.com/huggingface/transformers/blob/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c/src/transformers/masking_utils.py#L1578) · [Packed 官方测试](https://github.com/huggingface/transformers/blob/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c/tests/models/qwen4_moe/test_modeling_qwen4_moe.py#L161)

### 第二轮：状态依赖与 V4.1 三层接力

FX 展开图遇到可观测的输入或注册状态原地更新、可能被死代码清理删掉的 opaque 调用、以及未通过返回值表达的已识别 in-place 写入时，保留运行边界。测试对照隐式写状态的反例和显式 `next_state` 的正例。此检查是保守护栏，无法推理任意 Python 全局变量、属性重绑定或张量别名。任何依赖隐式外部状态的模块应主动按边界登记，跨层数据用显式参数传递。

新增 [V4.1 Attention 三层切片](../src/llm_architecture_diagrams/reference/deepseek_v41_attention.py)，用原始三层 Attention、Compressor 和 Indexer 的源码方法对照。压缩、打分、窗口和两份共享银行实际计算，覆盖压缩率 1/2 和首段 prefill 长度 1/5 的四种组合，初次 prefill 的缓存继续喂给逐 token decode，直到第 10 个 token。核对 Attention 输出、Index K、全局 KV、压缩尾部、候选掩码、Full 与 Reindex 的选中索引，以及三层局部窗口。负例把候选掩码放宽，验证 Reindex 确实会变。FP4/FP8 被显式关掉，稀疏 CUDA kernel 由独立的行级 CPU 数学 oracle 替代。三层切片只覆盖 attention。40 层计划标记逻辑路由，短序列尚无完整压缩组时，原始 Indexer 会跳过执行。

### 扩展到 10 模型前的验收门槛

冻结基础代码和样本列表，按 Dense GQA、MoE、Recurrent、压缩稀疏、Loop/混合层分层，记录配置版本与抽样种子。每个样本分别记录新增专用模块数、公共契约修改数、跨家族回归、输出和状态对照结果。选一个模型并排实现最小专用版本，对比共享方案需要的专用代码和接入步骤。图册发布前，独立读者仅凭图重实现至少一个状态机制，并用同一测试核对。
