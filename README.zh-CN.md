# LLM Architecture Diagrams

[打开在线模型图册（中文）](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [English](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=en)

面向大语言模型架构学习的开源绘图引擎。由公开配置、源码及官方架构说明构建统一架构语义 IR，将模型压缩成可以顺着读完的总图，并提供机制详情、训练/Prefill/Decode、状态和成本比较。每个模型均提供 SVG、统一页幅 PDF、JSON spec 和公开证据。

当前覆盖 **27 个模型家族、76 个模型**，包括 33 个完整源码图册和 43 个架构概览（含报告公开的 MiniMax M4）。架构概览依据已固定的公开配置、模型说明、报告及可读源码展示主干和关键机制，算子验证与执行成本分析待补全。完整图册见 [catalog](examples/catalog.json)，架构概览见 [overview catalog](examples/overview_catalog.json)，网站合并目录见 [catalog](docs/catalog.json)。

## 运行

```bash
python -m pip install -r requirements.txt
python build_site.py --output docs
python verify_site.py
python -m http.server 8000 --directory docs
```

`--incremental` 仅复用输入指纹和产物摘要均匹配的图册。`--only MODEL_ID` 更新模型时保留完整站点目录，其他模型必须具备可复用产物。所有构建先在临时目录生成并验收，成功后才替换发布目录。

生成单个模型图册：

```bash
python learning_views.py --spec examples/specs/qwen4_35b_a3b.json \
  --reference-spec examples/specs/qwen3_8_flash_next.json \
  --output output/qwen4 --pdf
```

## 验证

- 已固定的配置与源码用于形状、拓扑、数学语义和运行状态的交叉检查。
- 数学 L3 图收缩得到 L2 模块概览，保留输入输出和依赖关系；总图优先完整主干与关键结构。
- 实际 PyTorch 及 Transformers 降维模型验证投影维度、缓存推理与整序列 logits、一阶梯度与部分 `torch.export` 图。
- Qwen4 五个机制进行独立看图写代码实验。第一轮 18/21，通过修复 GDN 的 epsilon 语义后，共 21/21 个数值场景通过。
- 新增 GPT-OSS Attention Sink、DeepSeek-V3.2 DSA Indexer、GLM-5 MoE 和 Nemotron-3-Nano Mamba-2 的独立盲测。第一轮 15/16，修正 GLM 路由归一化分母的 `1e-20` 后，新的独立实现通过 16/16。使用仓库固定源码中的纯 PyTorch 数学路径对照精简张量；复现命令为 `python benchmark_blind.py`，第二轮使用 `--router-candidate validation/blind_vnext_round2/router.py`。
- GPT-OSS 和 Nemotron 3 Nano 两个主干的独立重建也验证了层序列、残差路径、数值输出、操作顺序及梯度，共 6/6 项检查通过。算子采用测试提供的 callable，复现命令为 `python benchmark_backbone.py`。
- 所有发布图经过几何检查，结果见 `docs/quality.json`。

统一架构 IR 现包含原始配置摘要、字段匹配结果、模块级证据和已审核的计算节点级证据。概览的可用图粒度标记为 L2。网站支持[机制索引](https://luhao-lab.github.io/llm-architecture-diagrams/mechanisms.html?lang=zh)、按 Hugging Face 配置仓库创建日期排序，以及图内放大阅读。模型对比单列计算量覆盖范围。

成本属于已知逻辑状态和算术估计。实际完整模型性能、硬件优化和无法取得的源代码保留其证据边界。更多内容见英文 README 和 [ROADMAP](ROADMAP.md)。
