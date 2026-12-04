# LLM Architecture Diagrams

[打开在线模型图册（中文）](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [English](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=en)

面向大语言模型架构学习的开源绘图引擎。由公开配置、源码及官方架构说明构建统一架构语义 IR，将模型压缩成可以顺着读完的总图，并提供机制详情、训练/Prefill/Decode、状态和成本比较。每个模型均提供 SVG、统一页幅 PDF、JSON spec 和公开证据。

当前覆盖 **27 个模型家族、76 个模型**，包括 33 个完整源码图册和 43 个架构概览（含报告公开的 MiniMax M4）。架构概览依据已固定的公开配置、模型说明、报告及可读源码展示主干和关键机制，算子验证与执行成本分析待补全。完整图册见 [catalog](examples/catalog.json)，架构概览见 [overview catalog](examples/overview_catalog.json)，网站合并目录见 [catalog](docs/catalog.json)。

## 运行

```bash
python -m pip install -r requirements.txt
python build_site.py --output docs
python -m http.server 8000 --directory docs
```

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
- 所有发布图经过几何检查，结果见 `docs/quality.json`。

成本属于已知逻辑状态和算术估计。实际完整模型性能、硬件优化和无法取得的源代码保留其证据边界。更多内容见英文 README 和 [ROADMAP](ROADMAP.md)。
