"""English / Simplified Chinese labels for the public atlas UI."""
from __future__ import annotations

import re


ZH = {
    'LLM Architecture Diagrams': '大模型架构图谱',
    'Model gallery': '模型图库',
    'Model Preview': '模型预览',
    'Overview': '整机概览',
    'Key mechanisms': '关键机制',
    'Additional scopes': '附加模块',
    'Execution': '执行阶段',
    'Analysis': '对比与分析',
    'Execution overview': '执行概览',
    'Training': '训练',
    'Prefill': 'Prefill',
    'Decode': 'Decode',
    'Cost comparison': '成本对比',
    'Sparse Attention (QSA)': '稀疏注意力（QSA）',
    'Vision & multimodal': '视觉与多模态',
    'MLA + DSA': 'MLA + DSA',
    'Local / global GQA': '局部 / 全局 GQA',
    'GQA · NoPE': 'GQA · 无位置编码',
    'Window / full GQA + sinks': '滑窗 / 全局 GQA + Sink',
    'Models': '模型',
    'Families': '模型家族',
    'Diagrams': '学习图',
    'Compare': '模型对比',
    'Compare models': '模型对比',
    'Compare two models': '对比两个模型',
    'Explore LLM architectures.': '探索大模型架构',
    'Follow the model from tokens to logits. Expand the important mechanisms, inspect state and cache contracts, and compare how modern language models work.': '从 Token 到 Logits 理解模型主干，深入关键机制，查看状态与缓存的数据流，并对比不同大模型的架构与计算成本。',
    'Source-backed LLM architecture diagrams, mechanism breakdowns, and execution costs.': '基于源码的 LLM 架构图、机制详解和执行成本分析。',
    'Source-backed learning atlas · open source': '基于源码的架构学习图册 · 开源',
    'Methodology & reproducibility': '方法与复现说明',
    'Search models, mechanisms…': '搜索模型、架构机制…',
    'Search models': '搜索模型',
    'Filter by model family': '按模型家族筛选',
    'Filter by mechanism': '按架构机制筛选',
    'All families': '全部模型家族',
    'All mechanisms': '全部机制',
    'No models match these filters.': '没有符合筛选条件的模型。',
    '← All models': '← 全部模型',
    'Download atlas PDF': '下载图册 PDF',
    'JSON spec': 'JSON 架构规范',
    'Layers / blocks': '层数 / Block 数',
    'Hidden size': '隐藏维度',
    'Configured context': '配置上下文长度',
    'Parameters': '参数规模',
    'Contents': '目录',
    'Atlas contents': '图册目录',
    'Source references': '源码引用',
    'Sources & scope': '来源与范围',
    'Included reference source snapshot': '仓库内的源码快照',
    'Full-size SVG': '查看原始 SVG',
    'Canonical architecture IR': '统一架构 IR',
    'Execution contracts': '执行与状态契约',
    'Analytical comparison data': '成本估算对比数据',
    'Analytical estimates use logical tensor contracts; no measured latency or checkpoint-weight inference.': '成本基于逻辑张量与状态契约估算，未测量实际延迟，也未加载模型权重推理。',
    'Compare architecture, state and modeled decode arithmetic with consistent assumptions.': '在统一计算假设下，对比模型架构、状态容量与 Decode 算术量。',
    'Same scenario: batch 1, 4,096 prompt tokens, one decode token, two bytes per activation. Only declared state and modeled arithmetic are counted; unavailable or partial coverage is indicated. These are analytical estimates.': '统一场景为 Batch 1、4,096 个 Prompt Token、一次 Decode、每个 Activation 2 字节。仅统计已声明的状态与已建模的计算量，缺失或部分覆盖的项目会标出。这些数值为理论估算。',
    'Property': '属性',
    'Model A': '模型 A',
    'Model B': '模型 B',
    'Model dataflow': '模型主干数据流',
    'DSA token indexer': 'DSA Token 索引器',
    'Decode dataflow': 'Decode 数据流',
    'Dense SwiGLU FFN': 'Dense SwiGLU FFN',
    'Gated DeltaNet': 'Gated DeltaNet',
    'Gated GQA': '门控 GQA',
    'Gated Residual (HC)': '门控残差（HC）',
    'GeGLU FFN': 'GeGLU FFN',
    'Grouped-query attention': '分组查询注意力（GQA）',
    'Grouped-query attention · NoPE': '分组查询注意力（GQA）· 无位置编码',
    'Local and global grouped-query attention': '局部与全局分组查询注意力（GQA）',
    'Logical state and cost comparison': '逻辑状态与计算成本对比',
    'MLA with DeepSeek Sparse Attention': 'MLA 与 DeepSeek 稀疏注意力（DSA）',
    'Mamba-2': 'Mamba-2',
    'Multi-head Latent Attention': '多头潜在注意力（MLA）',
    'N-gram Embedding (PLE)': 'N-gram 嵌入（PLE）',
    'Prefill dataflow': 'Prefill 数据流',
    'Qwen Sparse Attention (QSA)': 'Qwen 稀疏注意力（QSA）',
    'Sparse Mixture of Experts': '稀疏混合专家（MoE）',
    'Sparse MoE': '稀疏 MoE',
    'Training dataflow': '训练数据流',
    'Training · Prefill · Decode': '训练 · Prefill · Decode',
    'Vision encoder and multimodal input': '视觉编码器与多模态输入',
    'Window / full GQA with attention sinks': '滑动窗口/全局 GQA 与 Attention Sink',
    '5 mechanisms blind-tested': '5 个机制通过盲测',
    'Miniature runtime checked': '已验证缩小版运行',
    'Related family miniature checked': '同家族缩小版已验证',
    'Source reviewed': '已审核源码',
    'Source reviewed; runtime unavailable': '已审核源码，暂无运行验证',
    'declared': '已声明',
    'partial': '部分覆盖',
    'unavailable': '暂无数据',
    'Attention sink': 'Attention Sink（注意力汇聚）',
    'DSA': 'DSA（稀疏注意力）',
    'Fused projection': '融合投影',
    'GQA': 'GQA（分组查询注意力）',
    'Gated residual': '门控残差',
    'GeGLU': 'GeGLU',
    'MLA': 'MLA（多头潜在注意力）',
    'MoE': 'MoE（混合专家）',
    'N-gram embedding': 'N-gram 嵌入',
    'QK norm': 'QK 归一化',
    'QSA': 'QSA（Qwen 稀疏注意力）',
    'Sliding-window': '滑动窗口',
    'SwiGLU': 'SwiGLU',
    'DeepSeek': 'DeepSeek（深度求索）',
    'Google': 'Google（谷歌）',
    'Microsoft': 'Microsoft（微软）',
    'NVIDIA': 'NVIDIA（英伟达）',
    'Qwen': 'Qwen（通义千问）',
    'Z.ai': 'Z.ai（智谱）',
    'Alternating local/global attention + GeGLU': '局部与全局注意力交替 + GeGLU',
    'Alternating sliding/full GQA + sink + MoE': '滑动窗口与全局 GQA 交替 + Attention Sink + MoE',
    'Dense GQA': 'Dense GQA',
    'Dense GQA + QK RMSNorm': 'Dense GQA + QK RMSNorm',
    'Dense GQA with QK normalization': 'Dense GQA + QK 归一化',
    'Dense grouped-query attention': 'Dense 分组查询注意力（GQA）',
    'Fused QKV + fused SwiGLU': '融合 QKV 投影 + 融合 SwiGLU',
    'GQA + sparse MoE': 'GQA + 稀疏 MoE',
    'Gated GQA + Gated DeltaNet + MoE': '门控 GQA + Gated DeltaNet + MoE',
    'Heterogeneous Mamba-2, GQA and MoE': 'Mamba-2、GQA 与 MoE 混合架构',
    'Hybrid QSA/GDN, Gated Residual, PLE, MoE': 'QSA/GDN 混合注意力、门控残差、PLE 与 MoE',
    'Local/global GQA + GeGLU': '局部/全局 GQA + GeGLU',
    'MLA + DSA + sparse MoE': 'MLA + DSA + 稀疏 MoE',
    'MLA + grouped expert routing': 'MLA + 分组专家路由',
    'MLA + sparse MoE': 'MLA + 稀疏 MoE',
    'Partial RoPE GQA + sigmoid-routed MoE': 'Partial RoPE GQA + Sigmoid 路由 MoE',
    'Per-layer QK RMSNorm + sparse MoE': '层级 QK RMSNorm + 稀疏 MoE',
    'Text backbone; no checkpoint weights or MTP training path': '文本模型主干。未加载权重，也未覆盖 MTP 训练路径',
    'Text backbone; no checkpoint weights or MTP training path; public mirror configuration, reviewed text forward only': '文本模型主干。未加载权重，也未覆盖 MTP 训练路径；配置来自公开镜像，仅审核文本 Forward',
    'Text backbone; only publicly evidenced forward and logical cost/state. Additional evidenced vision input path; MTP forward unavailable in the snapshot.': '文本模型主干，仅覆盖公开证据支持的 Forward 与逻辑成本/状态。另包含有源码证据的视觉输入路径，当前快照中缺少 MTP Forward。',
    'Text backbone; only publicly evidenced forward and logical cost/state. Auxiliary training/serving implementation excluded.': '文本模型主干，仅覆盖公开证据支持的 Forward 与逻辑成本/状态。辅助训练及服务端实现暂不覆盖。',
    'Text backbone; only publicly evidenced forward and logical cost/state. Configuration from a public mirror.': '文本模型主干，仅覆盖公开证据支持的 Forward 与逻辑成本/状态。配置来自公开镜像。',
    'Reviewed compatible text-backbone variant; auxiliary training and serving paths excluded.': '已审核的兼容文本模型变体。暂不覆盖辅助训练及服务端实现。',
    'Model config': '模型配置',
    'Model overview': '官方模型概述',
}


def zh(text):
    """Keep model names and unrecognized technical names intact."""
    return ZH.get(text, text)


def parameter_zh(text):
    return re.sub(r'\bclass\b', '级', text).replace(' total', ' 总计').replace(' active', ' 激活')


def source_zh(text):
    if text in ZH:
        return zh(text)
    return re.sub(r'\b(config mirror|config|source|forward)\b', lambda match: {
        'config mirror':'配置镜像','config':'配置','source':'源码','forward':'Forward 源码',
    }[match.group()],text)


def localize_model(model):
    """Serialize the Chinese display fields used by both gallery and comparison."""
    row=dict(model)
    for key in ('family','architecture','runtime_label','scope','state_coverage'):
        row[f'{key}_zh']=zh(row[key])
    row['parameters_zh']=parameter_zh(row['parameters'])
    row['mechanism_text_zh']=' · '.join(zh(mechanism) for mechanism in row['mechanisms'])
    return row
