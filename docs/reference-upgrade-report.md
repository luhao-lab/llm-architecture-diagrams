# 标准 PyTorch 架构库重构 · 技术验收报告

日期：2026-12-05；生产基线：`e01c75347854dfd41a23284ed03101cfbb7b2b36`。

## 1. 交付范围与版本合同

本次将标准可执行 PyTorch 实现、固定源码、数值对照、模型构造和 IR 统一进现有图册工程。原图册覆盖、证据链、源文件快照和历史验证不因迁移而丢失。完成 Token-to-Logits 参考实现的模型在学习页面展示由标准定义自动生成的图；尚未完成整机数值对照的模型保留原有图册和明确的组件绑定。以下三个概念不可互换：

- **完整旧图册**：完整源码核对及结构证据，不保证有标准执行代码。
- **完整标准参考模型**：登记真实配置、可构造的完整文本主干，已以独立的原始 Forward 对照缩小 CPU 权重、输入及适用状态；不表示完整训练 loss、真实 checkpoint 或生产 kernel。
- **标准组件覆盖**：至少一个明确绑定原始源码的可执行机制通过相应验证；不是整机等价。

机器可读验收入口：[模型与机制覆盖矩阵](../data/reference/coverage.json)、[标准模型构造注册表](../src/llm_architecture_diagrams/reference/models.py)、[统一 IR](../data/reference/extended_ir.json)、[独立验证报告](reference-independent-review.md)。

冻结模型和机制绑定后，覆盖矩阵实算：76 个旧目录模型，69 个完整旧源码图册，7 个证据有限的概览。69/69 个完整旧源码图册至少具有一项已核对的标准组件或完整模型（占全部 76 个的 90.8%）；31 个完整文本模型参考实现（占 69 个的 44.9%）、38 个仅组件级、7 个未迁移而保留原证据。分组定义共 29 组，扩展编译输入 94 个可执行变体；试点的 36 张图继续保留。数字来自 `coverage.py` 对实际目录、源码/config digest 和显式登记的计算，而非按旧图册名称推断。

最终编译和静态发布检查已实际得到 94 个扩展 SVG + 36 个试点 SVG（合计 130 张标准实现图）；扩展 IR 中 38 个直接 FX/Meta、44 个带实际执行观测叶的 FX/Meta、12 个仅真实运行边界。发布图可进一步对不易阅读的原图做明确标注的 tensor-projection 或 boundary 显示；原始 IR 保留。验证器在生成站点中读到 76 个模型、667 个保留的旧图册视图、107 个 HTML 页面，所有本地链接和固定页幅的矢量 PDF 通过，31 个完整标准模型的页面均存在 `standard-model-reference` 主学习视图。

31 个完整文本主干按组合分组：

| 组合 | 完整模型 ID |
|---|---|
| Dense GQA / 原生 FFN | Llama3.1-8B、Llama3.2-3B；Qwen3-4B/8B/14B；MiniCPM5-2B、Mistral7B-v0.3、Seed-OSS-36B、Granite-4.1-30B |
| GQA / MoE | Qwen3-30B-A3B/235B-A22B；GLM-4.5/4.5-Air/4.7；Mixtral 8×7B/8×22B |
| MLA / DSA / MoE | DeepSeek-V3.1/V3.2、GLM-5/5.3 |
| GDN/GQA Hybrid | Qwen3.5-397B、Qwen3.6-35B、Qwen3.8-27B |
| Sliding / Sink / MoE | GPT-OSS-20B/120B |
| Per-layer QK norm / MoE | MiniMax-M2/M2.5 |
| Mamba2 Hybrid / MoE | Nemotron-3-Nano、Nemotron-3.5-Lightning、Nemotron-3-Ultra、Nemotron-3.5-Super-VL 文本主干 |

其余 38 个 `component` 绑定的具体机制范围可逐项在覆盖矩阵查询。SenseNova-Loop-9B 和 Nemotron-3.5-Bolt 等均保留组件与实际源语义，不扩大为完整整机验证。

## 2. 共享架构与重要语义修正

| 层次 | 共享机制/组件 | 典型源语义差异 |
|---|---|---|
| Operator | RMSNorm、RoPE、YaRN、SwiGLU、GeGLU、ReLU² | Qwen offset gain 与 GPT-OSS FP32 gain 乘法顺序；半宽、部分 RoPE 与交错布局 |
| Attention | AttentionCore、GQA variants、MLA、DSA、压缩/稀疏 Attention | QK norm 的维度与位置、输出 gate、sink 在 softmax 分母中的语义、MLA 吸收路径、索引复用 |
| Routing / FFN | ExpertBank、Softmax/Sigmoid/Grouped/Logit Router、SparseMoE、LatentMoE | 路由校正仅用于选择；FP32 权重、共享专家 gate、DeepSeek V4 pre-down 权重；激活前后不同的 clipping |
| Recurrent / State | CausalConv、GDN/KDA、Mamba2、StateSlot、ExecutionPlan | 独立卷积历史、标量/Key-wise decay、FP32 recurrent state、逻辑固定容量与逐 Token KV |
| Block / Schedule | Dense/Parallel/Scaled Decoder、AttnRes、mHC/Single-Pass、Engram、PLE、Loop | 参数层与实际 invocation 分离；消息与 residual stream 局部状态；不同 loop 访问拥有独立状态 |
| Model | 明确按模型 ID、真实配置和 Builder 组合 | 不依据名称相似性或通用 `model_type` 假定完整等价性 |
| Graph / UI | FX + Meta，实际运行观测叶契约，冻结 IR、稳定 digest、双向链接与对比 | 展开图与真实调用边界严格分开；布局只改变几何，不改变依赖 |

典型工程收益是复用与验证范围清晰，而不是虚构生产提速。例：GLM-5.3 的 78 层为 21 个 Indexer owner + 57 个复用 consumer；逻辑 BF16 sequence state 为 95,232 B/token（对应 GLM-5 的 109,824 B/token）。只为真实写入者分配 index-key 状态，step-local Top-K 传递不重复计入跨步容量。另一个例子是 Nemotron-H 的 recurrent/conv state 为固定逻辑容量，Attention K/V 随 S 增长；二者不共享同一种 `bytes/token` 公式。

## 3. 验证规则和已知边界

验证途径为源码文件 digest、AST 原始 Forward 提取、独立权重映射、对照输出/梯度/状态及 BF16、分块一致性；不同 torch 版本的追踪代码文本或动态路由命中数不等同于语义差异。真实配置 Meta 形状通过不表示运行了该尺寸模型的数学计算。详细单项结果见各 `*_validation.json`、`*_extended.json` 和可执行测试。

本地复跑旧 `benchmark --suite all` 的 12 份报告合计 **164/164** case 均通过。已交付试点的 83 个源码数值检查全部再现。另行执行固定 `transformers==5.3.0` 的历史 miniature runtime smoke suite：11 个通过，DeepSeek V3.2 一项因该已安装版本未注册对应 model type 而 unavailable；新 DeepSeek V3.2 标准参考自己的原始源码 Forward 对照不依赖该安装注册表。原始试点完整测试曾有 2 项环境异常（限制 loopback HTTP server.bind），保留测试而不为本地限制掩盖或跳过。

最终本地完整回归执行 255 项，253 项通过、2 项仍因上述 loopback 沙箱限制而报错，没有 assertion failure；静态构建/双语页面/冻结 IR 复现专项 17/17 通过。首次 GitHub PR 的独立 CPU numerical-reference job 使用正式 `torch==2.6.0` 执行 101/101 参考测试并通过，历史数值 suite 和固定 runtime 检查均通过。静态无 PyTorch job 暴露一个测试辅助函数的默认 dtype 在 class import 时提前求值的问题，已改为在实际执行时解析 dtype，并在无 PyTorch 与有 PyTorch 环境分别复核。生产发布仍以修复后最新提交 CI 为最终质量门。

完整旧模型 Adapter 没有整体删除：只有当标准实现及其图与原图册全部证据完成对照后，才可以逐个删除已替代的独立手写逻辑。当前渲染器中没有用布局标签偷偷创建计算边；旧图册在完整参考模型页面作为可追溯源证据保留。

没有运行真实 checkpoint、异构 GPU kernel、FP4/FP8/QAT、Tensor Parallel 通信或服务端分页/滑动缓存实测。以 reduced Linear/Conv hooks 记录的 FLOP 子集不是 token-to-logits 所有数学运算，更不是硬件延迟、训练反向与 activation 成本。平台真实容量需以部署器布局、量化存储和 profiler 为准。

尚未完成整机迁移的模型见覆盖矩阵 `reference_status=component`。特别是 DeepSeek V4/V4.1、ERNIE 5.5 的完整压缩/稀疏/多层调度，复杂 Qwen4 QSA/N-gram、Kimi/其他 KDA 实现中的外部 fused 内核，Gemma 跨层 KV/PLE，SenseNova 和 Inkling 完整循环整机等，不能因为共享组件已通过对照就称为全模型验证。七个既有架构概览继续保持有限证据状态，不生成臆测的完整模型。

## 4. 复现命令

```bash
python -m pip install -e '.[numerical]'
python -m unittest discover -s tests -p 'test_reference*.py' -v
python -m llm_architecture_diagrams.reference.coverage
python -m llm_architecture_diagrams.reference.unified_compile
llm-diagrams build-site
llm-diagrams verify
python -m unittest discover -s tests -v
llm-diagrams benchmark --suite all
```

发布质量门包括冻结 IR/source digest、静态站本地链接和 SVG 几何、完整旧图册构建、全部测试及新数值参考套件。只有所有要求的 CI 和 Pages 发布实际成功后，才标为生产验收通过。
