# 标准 PyTorch 机制库改造

## 目标

让可执行、经过源码数值对照的标准 PyTorch 实现成为架构语义的主要来源。模型定义组合共享机制，通用编译器获取数据依赖和张量形状，现有 SVG/PDF 引擎生成不同层级的图。机制页同时展示共享源码、变体参数、数据流、状态容量、引用模型和证据。更新同一机制实现或图形布局时，所有经过验证的引用自动获得变更。

## 抽象层次

| 层级 | 责任 | 初期实例 |
|---|---|---|
| Operator | 可阅读的纯 PyTorch 数学 | RMSNorm、RoPE、Softmax、矩阵乘法、SwiGLU |
| Mechanism | 完整输入输出契约和可选状态 | GQA、MLA、GDN、KDA、MoE、Engram |
| Block | 编排机制、Normalization、Residual | PreNormDecoder、ParallelDecoder、mHC Block |
| Model | 真实层序列、权重共享与执行顺序 | DecoderStack、LoopTransformer、混合 Layer |
| Graph | 通过对标准实现的编译生成 IR | FX 图、声明式执行与状态契约 |
| Publication | 跨模型复用图、代码、对照和证据 | 机制页、模型页、对比页、PDF |

统一对外 token hidden 采用 [B,T,D]；Attention 内部采用有序头维 [B,H,T,d]，其他机制使用各自声明的张量契约。引入状态时显式标注 owner、访问方式、容量、dtype、更新时机，跨层共享通过状态对象和模型执行路径表达。参数维度变化由构造参数表达。计算语义差异使用可组合子机制或独立实现，例如 Top-K 前 score correction、Gate 位置、Score 精度、RMSNorm 的顺序。避免创建包罗所有机制差异的一组布尔参数。

## 编译与证据

1. 原始源码、固定配置和公开证据建立版本绑定。从现有 Adapter 复用已核对的配置、层序列、证据与状态契约。
2. 编写或复用标准 PyTorch 机制，并为模型显式组合该机制。例如 GQA(hidden_size, num_attention_heads, num_key_value_heads, head_dim, ...)。
3. 构造缩小的 CPU 张量映射相同权重，执行原始 Forward 和标准实现，验证输出、状态及适用的梯度。记录源文件、配置、运行器和参考代码身份。
4. PyTorch FX 负责可追踪运算依赖，Meta Tensor 负责无需实权重的 Shape Propagation。对数学函数和模块边界使用显式语义 leaf。布局元数据只处理显示标签、分支位置与收缩规则。
5. 条件分支、递归状态、跨层缓存和共享权重分别建立可验证的 phase graph 与 schedule。动态 shape / data-dependent control flow 需要声明边界并用真实执行路径回归；不能因样例追踪漏掉分支。
6. 图册生成绑定标准实现、编译器、配置、源码、验证结果的版本。静态站点只需要已核对的编译产物，数值 CI 重新编译并比较图和源码数值。

位置编码的频率生成、量化语义、mask 极性和精度也要核对。低精度、异构 kernel 和训练状态若未验证，在页面声明覆盖边界。算法等价性只能在已经定义并通过的场景内标注。

## 机制界面

- 第一入口是可执行实现。显示真实代码段，直接从 reference 文件提取。
- 参数变种并排显示，计算图来自同一实现，参数和状态容量随实例变化。
- 语义变种在相同层级对照，展示组合关系或真实计算差异。
- 引用模型直接链接到对应机制图，与模型页双向导航。
- 每个机制提供固定源码链接、测试覆盖、数值报告、下载的标准代码与机器可读 IR。
- 成本、训练和推理边界基于统一状态与执行契约，保留已核对的现有成本模型直到分批迁移。

## 建议并行角色（7 个）

| 角色 | 工作范围 | 交付 |
|---|---|---|
| 架构负责人 | API、语义边界、共享模块归属、迁移 | 抽象规范与集成 |
| Attention | GQA/MHA/MQA、MLA、RoPE、sparse / compressed Attention | 可执行模块、源码对照 |
| Recurrent / State | GDN、KDA、SSM、Conv、跨层 cache | 状态契约和实现 |
| FFN / Routing | Dense FFN、SwiGLU、MoE、Latent MoE | 路由、专家、权重语义 |
| Block / Schedule | Residual、mHC、PLE、Engram、Loop | 可执行 Block、参数共享与执行层 |
| Independent validation | Source-to-Code、Diagram-to-Code、边界与回归 | 独立 CPU fixture、审阅 |
| Compiler / UI | FX/Meta、语义布局、机制索引、代码对比和构建 | 图编译、机制页面与 CI |

先共享合同，再按机制分工。每个机制有唯一维护者，多个模型的绑定由共享机制实现导出。独立验证者负责测试接口和预期结果，避免代码作者同时重写标准答案。架构负责人统一参数和状态语义，合入前查重复实现与可组合性。

## 分阶段交付

| 阶段 | 范围 | 验收 |
|---|---|---|
| 0 纵向试点 | GQA 核心、MHA/GQA/MQA、Llama/Qwen3 QK Norm、FX、机制页面 | 同一代码的三张图；标准 Forward 与固定源码对照；可下载代码；双向导航 |
| 1 基础机制与可执行 Block | RMSNorm/RoPE、Dense/SwiGLU、GQA 系列、DecoderLayer、Llama/Qwen3 代表模型 | Block 输出和梯度；token-to-logits 缩小运行；机制复用率和端到端图 |
| 2 主流扩展 | MLA、MoE、GDN/KDA、Mamba、异构 Attention | 语义变种在机制页可对照；不同 prefill/decode 状态明确 |
| 3 复杂架构 | DSA、CSA/HCA/CSA2、跨层共享、mHC、Engram、Loop | 状态所有权、共享权重、执行顺序、边界测试 |
| 4 批量迁移与删除重复 Adapter | 按机制覆盖映射现有模型，逐个升级 | 原图证据不丢失；精确配置绑定；结构、数值、视觉和全站回归；已迁移 Adapter 的手写计算图删除 |
| 5 用户学习与比较验收 | 机制浏览、模型调用关系、源码/变种对照、成本交互 | 手机及桌面可读；相同实现和版本始终一致 |

## Phase 0 实际试点

已在隔离快照中实现 `reference/attention.py`，包含共享 AttentionCore、完整的投影 / 每头 RMSNorm / RoPE / 逻辑 Cache / 输出投影。为 Llama 3.1 8B 与 Qwen3 4B 核对固定源码。RoPE 因子和 additive mask 由调用方提供。以 reduced FP32 CPU 张量执行十二组测试，比较源码 Eager Forward 的输出、Attention 权重、Cache 与梯度。

`reference/compile.py` 通过 FX 从 AttentionCore 得到实际数据依赖，ShapeProp 使用 Meta Tensor，生成同一拓扑的 MHA/GQA/MQA 变体。现有图册渲染器从生成的 IR 输出 SVG；其中共享布局规则只控制呈现。标准代码、IR、数值报告和引用模型在现有机制页发布，绑定的模型页指回机制页。

试点未替换已有模型主干与其完整 Attention 图。当前自动图覆盖 AttentionCore；下一阶段扩展编译器的机制组合边界，迁移已验证的完整 GQA 和 Decoder Block。模型实际 checkpoint 权重、硬件优化和端到端性能不在本试点验证范围。


## Phase 1 实际交付

- 统一基础数学实现：`primitives.py` 提供 RMSNorm、默认 RoPE / Llama3 频率缩放、旋转计算和连续序列的因果 Mask。
- `attention.py` 使用共享 RMSNorm 和 RoPE，`decoder.py` 提供 SwiGLU、DecoderLayer、DecoderStack、DecoderLM 与基于配置的组合入口。DecoderLayer 和 DecoderLM 真实执行，可返回逐层逻辑 KV 状态；支持完整序列与分块 Decode。
- 同一份实现覆盖 Llama 3.1 8B、Llama 3.2 3B、Qwen3 4B、8B、14B 的完整文本主干。包含实际层数、隐层/FFN/Head/Vocab 维度、QK Norm、RoPE 类型、Embedding / LM Head 共享事实。
- 通用 FX 编译器支持显式语义叶模块与嵌套状态输出。五个真实配置在 Meta Device 上编译出 Full GQA、SwiGLU、DecoderLayer、Token-to-logits 共 20 个图。模型图中的 DecoderStack 保留实际独立层数，在一个叶模块中折叠其执行；完整 IR 保存所有输出及缓存形状，显示图投影到主输出路径。
- 数值验收：原有 Attention 对照 12 个场景；新增 40 个模型对照场景，包含固定版本源码 RoPE（实际 head_dim 和长位置）、SwiGLU、Prefill / cached chunk / decode、训练 dropout、BF16、分块一致性。验证数值范围为缩小模型的合成 CPU 权重、显式 mask/cache 测试件、全量 logits，不声称真实 checkpoint 或生产 kernel 已验证。
- 固定 Transformers 同一提交的 `modeling_rope_utils.py` 完整快照，绑定原始 Git Blob 与 SHA-256。数值 Oracle 执行其源码中的 Llama3 频率计算，而非引用标准实现。
- 机制界面支持在五个真实模型中任选两个，同步对照四类图和实际构造参数；共享源码直接从可执行文件提取，模型页入口双向链接。
- 现有模型图册继续使用已审阅的 Adapter 数据。待通用机制覆盖更多模型并通过等价性/视觉回归后，逐批迁移模型图册的数据来源。

下一阶段优先收敛 FFN/Routing 与 Attention 机制边界：共享 Expert/SwiGLU、Router score 与选择策略、MLA 的投影、KV 状态和吸收式实现。与此同时，明确 RecurrentState 与跨层共享状态的统一契约。


## Phase 2a 实际交付：MoE 与 MLA

- 标准 MoE 组合新增 `SoftmaxRouter`、`GroupedSigmoidRouter`、`ExpertBank`、`SparseMoE`。所有专家复用 Phase 1 的 SwiGLU；DeepSeek/GLM 的 correction bias 只用于选组/选专家，权重来自原始 sigmoid。
- 八个模型机制绑定：Qwen3 30B-A3B、235B-A22B、DeepSeek V3/V3.1/V3.2、GLM 4.5/5/5.3。相同配置通过稳定参数签名只编译一个图，V3 系列和 GLM5 系列重复引用。DeepSeek V3 的配置是已审阅适配快照，其他模型各自呈现证据状态。
- MoE 的实际运行按选中的 token/slot 分发到独立 SwiGLU，按权重做 index_add；FX Meta 编译采用经数值核对的 ExpertBank 语义叶模块形状契约，因为动态选择不能在 Meta Tensor 上执行。该形状规则不替代真实 Forward。
- MLA 绑定 DeepSeek V3.1 的完整非稀疏 Attention。共享 Q 低秩投影、KV latent 压缩、交错 RoPE、压缩 Cache；同一 KV 上投影权重支持展开 K/V 和数学等价的 W_K/W_V 投影吸收。固定了同提交的 DeepSeek 配置类默认值与 YaRN scale 原始源码。RoPE 因子与 Mask 仍由调用方提供。
- 31 个新增数值检查（24 MoE + 7 MLA）通过。MoE 验证路由 logits/权重/ID、专家聚合、归一化开关、FP32 梯度、BF16 Forward；MLA 验证 Prefill/Decode、直接 Q/低秩 Q、RoPE 布局、Cache、FP32 梯度、展开 BF16 和吸收式 FP32 对照。
- 13 个新增自动生成的图：5 组唯一 MoE 参数，每组 Router 与 MoE 两图；MLA 压缩状态图、展开和吸收两图。机制页可同步比较两组 MoE 参数并查看实际标准实现；MLA 两条计算路径并排比较。此前 23 图继续保留。
- 本阶段完成机制层绑定，MoE/MLA 的完整模型 Token-to-Logits 与稀疏 DSA Indexer 上游执行尚需后续验证；真实模型 checkpoint 和生产 Kernel 不在当前验证范围。

## 标准库整合后的执行与发布合同

当前目录结构不再以模型复制计算为首选：

| 层次 | 共享实现与合同 |
|---|---|
| Operator | `primitives.py`、`ffn.py`：RMS、位置相位、激活和 FFN 投影 |
| Mechanism | `attention.py`、`attention_variants.py`、`mla.py`、`sparse_attention.py`、`recurrent.py`、`moe.py`、`routing.py` 等：组合真实数学差异 |
| Block | `decoder.py`、`blocks.py`：独立模块、残差、消息流与循环控制 |
| Model | `models.py`：按确切模型 ID 查登记 Builder，默认 Meta Device，拒绝未登记的模型；模型家族 Builder 组合标准机制 |
| Execution / State | `state.py`：独立参数层、实际 invocation、唯一 state slot、writer/reader 及生命周期；逻辑字节数不重复计数 |
| IR / Publication | `fx_ir.py`、`unified_compile.py`、`extended_publication.py`：从可执行 Reference 提取依赖，原始证据与验证范围独立绑定 |

状态有两种层次，不能混为一谈：`StateSlot` 表示一份逻辑分配，其 shape、dtype、lifetime 和唯一 owner 明确。`ExecutionStep` 的 actor 允许一组共享参数被多轮调用但各自拥有独立 cache，或多个 consumer 读一份由唯一 writer 更新的 state。Cache 传给 Forward 并返回更新；计划只统计唯一 slot。训练阶段是否保留持久状态由 phase 决定。Sliding Window 的数学 mask、逻辑全长 reference cache 和服务侧 ring buffer / paging 不是同一种容量。固定大小 Recurrent State 与随 S 增长的 KV 分别登记。该合同不对生产布局、量化元数据或暂存激活做无证据的估算。

`data/reference/coverage.json` 是从模型目录、已核验的试点和扩展机制绑定自动生成的覆盖矩阵。矩阵区分全量文本主干参考实现、模型绑定的组件实现、尚未迁移；完整旧图册并不等于完成 Token-to-logits 参考实现。精确/适配配置、固定源文件 digest、验证用例与构造入口必须能追溯。保留原有适配器和证据，只有实际通过新标准实现对照的内容才可逐步替换。

扩展机制 IR 支持三种明确的模式：直接 FX/Meta、真实 reduced forward 观测形状的动态语义叶、仅真实 forward 边界。最后一种图不宣称展示内部所有计算，完整 IR 与源代码仍可查看。成本栏仅计入实际记录到的 Linear/Conv 执行和独立参数；它不是完整的模型 FLOPs，也不代表真实 Kernel latency。CI 分别运行静态构建、全部链接和图的验证、缩小源码数值测试及历史独立验证套件。

## Dense 图码一体化升级

首批以 Llama 3.1 8B 和 Qwen3-8B 检查从整机图到共享 PyTorch 实现的完整路径。模型详情沿用 `#architecture` 入口。点击节点进入子图和对应代码，点有绑定的代码行可在当前调用范围内高亮一个或多个图节点。机制库的共享实现链接可以携带当前调用路径，并回到模型页的同一层。

| 层次 | 数据来源与复用单位 |
| --- | --- |
| 模块定义 | 固定版本的 PyTorch 标准实现。GQA、RMSNorm 与 RoPE 等定义可以跨模型复用。 |
| 具体调用 | 模型、追踪场景及逐级调用路径确定一次调用。第 7 层和第 8 层可以使用同一个图模板，各自保留参数与 KV 绑定。 |
| 图形与布局 | 子图来自可执行参考追踪。整机沿用人工审阅版式，构建验证本文列出的语义投影范围。 |

给两款模型分别检查两个冻结的 Meta Tensor 样例。以端口为单位检查 Embedding → Decoder Stack → Final RMSNorm → LM Head；重复组的出口来自最后一层；每层读取并返回自己的 K/V；FFN 的输入来自 Attention 残差相加结果；GQA 的 Q/K/V 使用分别指定的投影和 Cache 端口，Qwen 的 Q/K Norm 位于 RoPE 前。GQA 插图额外检查实际 SVG 渲染审计里的端点与重数。整机版式及注释连线依然沿用人工审阅证据。

评审后的验收包括两个模型的正例，以及故意改错 FFN 残差输入、交换同形状 K/V、跨层借用缓存、跨层共享权重、移除 GQA 的并行边和修改重复次数的负例。浏览器验收覆盖第 7 层 GQA 的分享和机制库往返、旧节点入口，以及无效调用路径回退到总览。真实权重、生产 Kernel 和 MoE、混合层的图码等价性另行验收。
