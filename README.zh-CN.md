# LLM Architecture Diagrams · 大模型架构图册

**[在线图册（中文）](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh)** · [English README](README.md) · [贡献指南](CONTRIBUTING.md)

以公开源码、配置和官方架构说明为证据，将大模型从 token 到 logits 的完整数据流、关键机制及执行路径呈现为可阅读、可下载、可验证的架构图。

[![Qwen4-35B-A3B 架构图](https://luhao-lab.github.io/llm-architecture-diagrams/models/qwen4_35b_a3b/architecture.svg)](https://luhao-lab.github.io/llm-architecture-diagrams/models/qwen4_35b_a3b/?lang=zh)

## 图册内容

- **架构主图**：层数、重复结构、关键维度、残差数据流和决定架构差异的模块。
- **机制子图**：逐步展开关键计算，标注数学算子、状态、缓存与源码证据。
- **执行与对比**：训练、Prefill、Decode，逻辑状态容量、已建模计算量和相关模型比较。

当前覆盖 **27 个模型家族、76 个模型**，其中 69 个完整源码图册，7 个架构概览。概览明确标注机制和执行证据的覆盖范围。每个模型均提供 SVG、统一页幅矢量 PDF 和 canonical IR。[完整源码图册覆盖标准](docs/coverage.md#what-a-full-source-backed-atlas-covers)。

[所有模型](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [机制索引](https://luhao-lab.github.io/llm-architecture-diagrams/mechanisms.html?lang=zh) · [模型数据目录](data/catalog.json)

## 可执行标准 PyTorch 库

标准实现与原有图册覆盖是两套不同的验收维度。标准库用共享计算机制组合经过源码核对的模型，从真实 `forward` 提取 FX / Meta 计算图及明确限定的动态算子执行契约。[模型及机制覆盖矩阵](data/reference/coverage.json) · [标准实现设计与证据规范](docs/reference-architecture.md)。未登记完整参考实现的模型不会被名称相似的架构静默替代。

```python
import torch
from llm_architecture_diagrams.reference.models import build_model, registered_models

print(sorted(registered_models()))
meta_model = build_model("mistral_7b_v03")  # Meta 设备，真实配置的权重形状

# 缩小 CPU 机制实验，不加载真实 Checkpoint。
model = build_model("mistral_7b_v03", device="cpu", config_overrides={
    "hidden_size": 24, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "intermediate_size": 32, "num_hidden_layers": 2,
    "vocab_size": 64, "pad_token_id": None,
}).eval()
logits, cache = model.forward_tokens(torch.tensor([[1, 2, 3]]))
next_logits, updated = model.forward_tokens(torch.tensor([[4]]), cache)
```

数值测试使用同一组独立合成参数和输入，执行固定原始源码方法作为对照。明确区分真实配置 Meta Shape 验证、缩小 CPU FP32/BF16 数值验证、真实 Checkpoint 和生产 Kernel 验证。机制页面展示可执行代码、自动图、参数、状态读写及验证范围；动态调用边界图不冒充算子全展开图。

```bash
python -m pip install -e '.[numerical]'
python -m unittest discover -s tests -p 'test_reference*.py' -v
python -m llm_architecture_diagrams.reference.coverage
python -m llm_architecture_diagrams.reference.unified_compile
llm-diagrams build-site
llm-diagrams verify
```

## 快速开始

使用 Python 3.10+，先克隆仓库获取固定版本的模型数据及源码证据。

```bash
git clone https://github.com/luhao-lab/llm-architecture-diagrams.git
cd llm-architecture-diagrams
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

llm-diagrams list
llm-diagrams render qwen4_35b_a3b --output output/qwen4
llm-diagrams build-site
llm-diagrams verify
python -m http.server 8000 --directory dist
```

打开 http://localhost:8000。安装依赖后可以完全离线生成图册，无需下载模型权重或使用 LLM API。单模型生成与网站采用统一的证据和发布流程。

| 命令 | 用途 |
| --- | --- |
| `llm-diagrams list --json` | 查看模型目录 |
| `llm-diagrams render MODEL` | 生成单个图册 |
| `llm-diagrams build-site --incremental` | 增量生成 |
| `llm-diagrams verify` | 校验站点、证据和产物 |
| `llm-diagrams register --help` | 注册兼容模型变体 |
| `llm-diagrams benchmark --suite all` | 运行数值参考测试 |
| `llm-diagrams review --models MODEL` | 审阅构图候选 |

完整图册的执行章节提供可调 Prompt 长度、Batch 和激活精度的逻辑状态容量计算器。[本轮覆盖与验证](docs/coverage.md) · [独立视觉复审](benchmarks/visual/expanded_review/README.md) · [v0.4 构图对比](benchmarks/visual/v04/README.md)。

## 实现与验证

[绘图引擎](src/llm_architecture_diagrams/) 分为架构语义、模型适配、源码分析、证据、渲染、执行分析和网站生成。69 个完整图册均绑定架构、配置与源码版本，其中 65 个通过适配器重建，4 个固定人工审阅的源码规范，共核对 1,273 项配置事实（1,159 项来自精确配置，114 项来自适配快照）。小规模测试的版本与当前架构一致时才展示对应验证状态，早期看图写代码结果保留为历史证据。每个模型的数据集中放在 [data/models](data/models/)，共用的固定源码存于 [data/upstream](data/upstream/)。

| 核验 | 已记录结果 |
| --- | --- |
| Qwen4 五个机制看图写代码 | [21/21 个精简数值场景](benchmarks/diagram_to_code/qwen4/results_round2.json) |
| 跨家族机制重建 | [16/16 个精简场景](benchmarks/diagram_to_code/cross_family/results_round2.json) |
| GPT-OSS、Nemotron 主干重建 | [6/6 项检查](benchmarks/diagram_to_code/cross_family/backbone.json) |
| 新机制独立看图写代码 | [9/9 个精简场景](benchmarks/diagram_to_code/expanded/results_round1.json) |
| 版本绑定的残差与 Router 独立看图重建 | [6/6 个精简场景](benchmarks/diagram_to_code/contracts/results_round1.json) |
| 五类新增机制独立看图写代码 | [16/16 个精简场景](benchmarks/diagram_to_code/advanced/results_round2.json) |
| 跨层 KV 共享、PLE 和稀疏索引独立看图写代码 | [18/18 个精简场景](benchmarks/diagram_to_code/sharing/results_round2.json) |
| 循环共享层、AttnRes、KDA、mHC 与压缩 DSA 独立看图写代码 | [18/18 个精简场景](benchmarks/diagram_to_code/recurrent/results_round2.json) |
| iHC、按头门控 MLA、分组裁剪 MoE、异构潜在 MoE 与 LongRoPE 独立看图写代码 | [15/15 个精简场景](benchmarks/diagram_to_code/variants/results_round2.json) |
| Kimi Linear 路由与 NoPE MLA、共享循环 mHC、DeepSeek V4 压缩与 Hash MoE | [15/15 个精简场景](benchmarks/diagram_to_code/frontier/results_round1.json) |
| DeepSeek V4.1 CSA2、Single-Pass mHC 与 Engram 独立看图写代码 | [12/15 → 15/15 个精简场景](benchmarks/diagram_to_code/v41/results_round2.json) |
| 新机制源码数值对照 | [9/9 项检查](benchmarks/expanded/report.json) |
| 随机权重小规模 Transformers 执行 | [11 个通过，1 个不可用](benchmarks/runtime/report.json) |

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite all
```

运行官方模型类的小规模执行需要 `.[runtime]` 依赖。数值测试覆盖明确声明的数学契约，逻辑成本来自已建模算术及状态，实际硬件延迟和完整训练成本仍需实测。

[工程设计](docs/architecture.md) · [数据规范](docs/data-format.md) · [贡献指南](CONTRIBUTING.md) · [路线图](ROADMAP.md) · [更新日志](CHANGELOG.md)

Apache-2.0 许可。保留固定上游源码的原始 Apache-2.0 或 MIT 许可证及版权声明，详见 [NOTICE](NOTICE)，不分发模型权重。本项目独立于模型提供商和 Sebastian Raschka 的架构图库，借鉴其架构教学图的信息组织方式。
