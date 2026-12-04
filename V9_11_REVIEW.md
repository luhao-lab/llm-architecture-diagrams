# V9.11 完整学习图册验收 · 2026-12-04

## 改造目标

保留 V9.10 已确认的整机主图，以源码数学等价、可逐级展开的计算图生成学习图册。读者可以沿 token 到 logits 的主路径理解模型，再选择重要机制深入到足以编写参考实现的计算粒度，最后从训练、Prefill、Decode 理解状态和计算成本。

| 层级 | 表达 | 生成依据 |
| --- | --- | --- |
| L1 | 整机、层规律、主要模块 | `main.graph` 和 `main.abstraction.groups` |
| L2 | 模块核心计算和输入输出 | `abstraction` 对 L3 有证据的连通子图进行收缩 |
| L3 | 投影、归一化、状态更新、索引、门控及关键公式 | 源码固定版本、配置绑定、`learning_detail` |

Qwen4 与 Flash-Next 均已更新。PLE 补齐 N-gram hash、边界重置、门控和卷积残差。HC 展示跨 stream 的压缩、门控读取、增量写回和最终归并。GDN 展示 QKV、因果卷积、归一化、衰减和写入门、Delta Rule 与输出门。QSA 区分索引压缩分支、完整 KV bank、因果选择及稀疏注意力。MoE 区分可微路由权重与离散索引、SwiGLU 专家、共享专家与加权聚合。配置中未显式给出 `norm_topk_prob`，保留源码的条件分支并覆盖两种设置。

执行视图直接使用状态接口，训练阶段展示 loss、梯度和条件辅助损失，Prefill 展示状态填充，Decode 展示读取和更新。状态契约覆盖 GDN 递归与卷积历史、QSA KV 与压缩索引及尾组、PLE N-gram 和卷积历史。状态量按声明精度统计，逻辑 FLOPs 按机制分解并明确范围。结果不包含完整归一化、激活、Top-K、反向算术、通信、优化内核或物理内存分配，也不作为真实延迟或吞吐测量。

Vision Encoder 及多模态输入路径单独绘制，保留 patch、视觉 Transformer、merge、视觉 token 替换及位置输入的来源。MTP 在配置中声明一层辅助模块，已读固定版本 HF forward 无对应可验证执行路径，保留此边界且暂不绘制其计算细节。

## 独立图到代码复现

独立阅读者只接收机制 PNG、函数签名和依赖说明，按图实现 PyTorch 参考函数。`atlas_reference_check.py` 对照按固定 Qwen4 数学 forward 编写的降维 reference。使用合成权重比较输出、必要状态或选中索引、输入梯度。覆盖 PLE EOS 边界、QSA 完整组和尾组、HC 最终归并、MoE 两种路由权重归一化设置等场景。

| 机制 | Round 1 | Round 2 |
| --- | ---: | ---: |
| PLE | 3/3 | 3/3 |
| HC | 6/6 | 6/6 |
| GDN | 0/3 | 3/3 |
| QSA | 3/3 | 3/3 |
| MoE | 6/6 | 6/6 |
| 合计 | 18/21 | 21/21 |

第一轮 GDN 图没有明确 L2Norm epsilon 的位置，独立实现采用 clamp 语义，导致最大输出绝对误差约 0.001、最大输入梯度绝对误差约 0.0304。源码语义为 `x / sqrt(sum(x²) + 1e-6)`，补进图中。仅 GDN 由新的独立阅读者重新实现，其他四份候选原样保留。第二轮 GDN 三个场景均通过，最大输入梯度绝对误差约 1.91e-6。该试验检验图对数学实现的表达能力，尚未覆盖整模型参数、任意输入、分布式和 GPU 优化执行，也未将 V9.10 做相同条件的全量盲测。

两轮实现与结果分别位于 `output/v9_11/blind/`、`output/v9_11/blind_round2/`、`output/v9_11/blind_scores_round1.json`、`output/v9_11/blind_scores_round2.json`。

## 回归验收

- 82 项单元及集成测试通过（`test_report.log`）。
- 11 张整机图几何检查全部通过（`benchmark_visual/benchmark.json`）。
- 11 份 spec 共 66 张标准学习视图几何检查通过（`learning_benchmark/benchmark.json`）。
- Qwen4、Flash-Next 分别发布 12 张完整学习图，包含 1 主图、5 机制、1 视觉输入、1 总执行图、3 阶段图、1 成本比较。各自 `manifest.json` 记录每页检查结果。
- PDF 采用 Qwen4 12 张 SVG 矢量图和章节书签输出，统一页幅为 1640 × 1320 pt，保持各图宽高比。原始 SVG、PNG、可离线浏览的 `index.html` 随引擎包交付。

## 复现入口

```bash
python -m unittest discover -v
python learning_views.py --spec examples/specs/qwen4_35b_a3b.json --reference-spec examples/specs/qwen3_8_flash_next.json --output output/qwen4_atlas --pdf
python atlas_reference_check.py --candidate-dir output/v9_11/blind_round2 --output output/blind_scores.json
```

固定配置、模型概述、公开源码快照、分析计划和编译后的 spec 位于 `examples/`。来源与版本在计划及 spec 的证据字段中追溯，源码快照许可见 `examples/sources/LICENSE.transformers`。
