# LLM Architecture Diagrams

[打开在线模型图册（中文）](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [English](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=en)

面向大语言模型架构学习的开源绘图引擎。由公开配置、源码及官方架构说明构建统一架构语义 IR，将模型压缩成可以顺着读完的总图，并提供机制详情、训练/Prefill/Decode、状态和成本比较。每个模型均提供 SVG、统一页幅 PDF、JSON spec 和源码证据。

首版覆盖 10 个模型家族的 28 份真实配置，包括 Qwen、DeepSeek、OpenAI gpt-oss、GLM、MiniMax、Nemotron、Llama、Gemma、Mistral/Mixtral、Phi。模型目录及具体范围见 [catalog](examples/catalog.json)。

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
