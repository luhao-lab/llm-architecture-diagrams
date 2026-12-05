"""Execute original hash-verified Nemotron-H model/LM forward with reduced weights.

The upstream classes, including mixer block dispatch and packed MoE expert
arithmetic, are compiled directly from the source snapshot. The test only
supplies framework output/cache shims and the logical additive/2D masks. All
source layer types in each actual checkpoint order are retained while reducing
width/head/expert/vocabulary dimensions. No original standard arithmetic is
used as the source oracle.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import nemotron_model as nm
from .recurrent_validation import _Cache, load_oracle as load_mamba_oracle, MAMBA_MODELS
from .routing import LatentMoE
from .validation import read_model, mask_for


class _FrameworkModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def post_init(self):
        # Source initialization is intentionally not compared; weights below
        # are copied from the common synthetic fixture.
        pass


class _Output(SimpleNamespace):
    def __getitem__(self, index):
        if index == 0:
            return self.last_hidden_state
        raise IndexError(index)


class _SourceCache:
    """Logical independent state owners for the pinned source Cache interface."""

    def __init__(self):
        self.recurrent = {}
        self.kv = {}

    def _get(self, layer):
        return self.recurrent.setdefault(layer, _Cache())

    def get_conv_state(self, layer, **kwargs):
        return self._get(layer).get_conv_state(**kwargs)

    def update_conv_state(self, x, layer, **kwargs):
        return self._get(layer).update_conv_state(x, **kwargs)

    def increase_count(self, layer, *args, **kwargs):
        return self._get(layer).increase_count(*args, **kwargs)

    def is_recording_past(self, layer):
        return self._get(layer).is_recording_past()

    def get_recurrent_state(self, layer, **kwargs):
        return self._get(layer).get_recurrent_state(**kwargs)

    def get_recurrent_states_to_keep(self, layer):
        return self._get(layer).get_recurrent_states_to_keep()

    def update_recurrent_state(self, state, layer, **kwargs):
        return self._get(layer).update_recurrent_state(state, **kwargs)

    def update(self, k, v, layer_idx, **kwargs):
        if layer_idx in self.kv:
            prior_k, prior_v = self.kv[layer_idx]
            k, v = torch.cat((prior_k, k), dim=2), torch.cat((prior_v, v), dim=2)
        self.kv[layer_idx] = k, v
        return k, v

    def get_seq_length(self):
        return next(iter(self.kv.values()))[0].shape[2] if self.kv else 0

    def pairs(self, config):
        output = []
        for layer, kind in enumerate(config["layer_types"]):
            if kind == "full_attention":
                output.append(self.kv[layer])
            elif kind == "linear_attention":
                cache = self.recurrent[layer]
                output.append((cache.conv, cache.state))
        return tuple(output)


class _GenerationMixin:
    pass


class _MambaInit:
    @staticmethod
    def copy_(param, value):
        param.data.copy_(value)

    @staticmethod
    def ones_(param):
        param.data.fill_(1)


def load_source_model(model):
    mamba_cls, _, record = load_mamba_oracle(model)
    ns = mamba_cls.__init__.__globals__
    _, raw, source = read_model(model)
    names = {"NemotronHRMSNorm", "NemotronHAttention", "NemotronHMLP", "NemotronHExperts", "NemotronHTopkRouter",
             "NemotronHMoE", "NemotronHBlock", "NemotronHModel", "NemotronHForCausalLM", "repeat_kv", "eager_attention_forward"}
    nodes = []
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            nodes.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MIXER_TYPES" for t in node.targets):
            nodes.append(node)
    if {node.name for node in nodes if hasattr(node, "name")} != names:
        raise ValueError("Required source classes unavailable")
    for node in nodes:
        for subnode in ast.walk(node):
            if isinstance(subnode, (ast.ClassDef, ast.FunctionDef)):
                subnode.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    ns.update(GradientCheckpointingLayer=nn.Module, NemotronHPreTrainedModel=_FrameworkModel,
              GenerationMixin=_GenerationMixin, init=_MambaInit,
              ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
              MoeModelOutputWithPast=lambda **kw: _Output(**kw, hidden_states=None, attentions=None, router_logits=None),
              MoeCausalLMOutputWithPast=SimpleNamespace,
              slice_logits_to_keep=lambda hidden, keep: hidden if keep == 0 else hidden[:, -keep:],
              DynamicCache=lambda **kw: _SourceCache())
    ns["ACT2FN"]["relu2"] = lambda x: F.relu(x).square()
    exec(compile(tree, str(source), "exec"), ns)
    return ns["NemotronHForCausalLM"], raw, record


def source_layer_types(raw):
    """Independent interpretation of pinned configuration schema, not reference schedule."""
    cfg = raw.get("llm_config", raw.get("text_config", raw))
    if cfg.get("layers_block_type") is not None:
        # Source configuration remaps the legacy names before Model.__init__.
        legacy = {"mamba": "linear_attention", "attention": "full_attention"}
        return [legacy.get(k, k) for k in cfg["layers_block_type"]]
    if cfg.get("layer_types") is not None:
        return list(cfg["layer_types"])
    # Compile the actual `_pattern_to_list` source for the Nano legacy config.
    from llm_architecture_diagrams.paths import ROOT
    path = ROOT / "data/upstream/sources/9ef5d8329720aedc/configuration_nemotron_h.py"
    tree = ast.parse(path.read_text())
    fn = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "NemotronHConfig"
              for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_pattern_to_list")
    fn.decorator_list = []
    ns = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), ns)
    return ns["_pattern_to_list"](cfg["hybrid_override_pattern"])


def reduced_config(raw, *, shorten=False):
    cfg = dict(raw.get("llm_config", raw.get("text_config", raw)))
    kinds = source_layer_types(raw)
    if shorten:
        # Graph fixture only, never report this as the full-depth parity case.
        needed = set(kinds)
        end = max(kinds.index(k) for k in needed) + 1
        kinds = kinds[:max(end, 4)]
    groups = 2 if cfg.get("n_group", 1) > 1 else 1
    cfg.update(hidden_size=12, vocab_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
               mamba_num_heads=4, mamba_head_dim=3, n_groups=2, ssm_state_size=3, conv_kernel=3, chunk_size=4,
               n_routed_experts=4, num_local_experts=4, num_experts_per_tok=2, n_group=groups, topk_group=1,
               moe_intermediate_size=5, moe_shared_expert_intermediate_size=8,
               moe_latent_size=4 if cfg.get("moe_latent_size") else None, intermediate_size=8,
               num_hidden_layers=len(kinds), layers_block_type=kinds, layer_types=kinds,
               attention_dropout=0., time_step_limit=(0., float("inf")), use_mamba_kernels=True,
               _attn_implementation="eager")
    return cfg


def pair_and_copy(actual, source):
    """Map standard parameters to the original packed/source parameters."""
    pairs = []
    with torch.no_grad():
        def pair(a, b, name, index=None):
            target = b if index is None else b[index]
            target.copy_(a)
            pairs.append((name, a, b, index))

        def same(a, b, prefix):
            actual_params = dict(a.named_parameters())
            source_params = dict(b.named_parameters())
            if actual_params.keys() != source_params.keys():
                raise ValueError(f"Parameter map mismatch at {prefix}")
            for name, param in actual_params.items():
                pair(param, source_params[name], f"{prefix}.{name}")

        same(actual.embedding, source.model.embeddings, "embedding")
        same(actual.norm, source.model.norm_f, "norm")
        same(actual.lm_head, source.lm_head, "lm_head")
        for i, (a, b) in enumerate(zip(actual.stack.layers, source.model.layers)):
            if a.kind != b.block_type:
                raise ValueError(f"Layer kind mismatch {i}: {a.kind} != {b.block_type}")
            same(a.norm, b.norm, f"layer_{i}.norm")
            a, b = a.mixer, b.mixer
            prefix = f"layer_{i}.mixer"
            if actual.stack.layers[i].kind != "moe":
                same(a, b, prefix)
                continue
            # Original gate stores FP32 projection/correction separately.
            b.gate.weight.data = b.gate.weight.data.float()
            b.gate.e_score_correction_bias = b.gate.e_score_correction_bias.float()
            pair(a.router.projection.weight, b.gate.weight, prefix + ".router")
            b.gate.e_score_correction_bias.copy_(a.router.correction_bias)
            for e, expert in enumerate(a.experts.experts):
                pair(expert.up_proj.weight, b.experts.up_proj, prefix + f".experts.{e}.up", e)
                pair(expert.down_proj.weight, b.experts.down_proj, prefix + f".experts.{e}.down", e)
            same(a.shared, b.shared_experts, prefix + ".shared")
            if isinstance(a, LatentMoE):
                same(a.latent_down, b.fc1_latent_proj, prefix + ".latent_down")
                same(a.latent_up, b.fc2_latent_proj, prefix + ".latent_up")
    return pairs


def initialize(actual):
    """Moderate nonzero synthetic parameters; stable full-depth reduced stack."""
    with torch.no_grad():
        for name, p in actual.named_parameters():
            if name.endswith(("norm.weight", "norm_f.weight")):
                p.uniform_(.85, 1.15)
            elif name.endswith("A_log"):
                p.uniform_(-.4, .4)
            elif name.endswith("dt_bias"):
                p.uniform_(-1., .5)
            elif name.endswith(".D"):
                p.uniform_(.85, 1.15)
            else:
                p.normal_(std=.055)
        for layer in actual.stack.layers:
            if layer.kind == "moe":
                count = layer.mixer.router.correction_bias.numel()
                layer.mixer.router.correction_bias.copy_(torch.linspace(-.02, .02, count))


def source_run(source, ids, *, cache, past, dtype):
    mask = mask_for(ids.shape[0], ids.shape[1], past).to(dtype)
    # Passing a source-supported precomputed dict avoids recreating HF's mask
    # factory. The actual original Model and LM Forward methods run unchanged.
    mapping = {"full_attention": mask, "linear_attention": None}
    return source(input_ids=ids, attention_mask=mapping, cache=cache, use_cache=cache is not None).logits


def compare(a, b, *, bf16):
    tol = .025 if bf16 else 7e-5
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    return float((a.float() - b.float()).abs().max())


def check_model(model, dtype=torch.float32):
    source_cls, raw, record = load_source_model(model)
    config = reduced_config(raw)
    torch.manual_seed(1011)
    actual = nm.build_nemotron_model(config, dtype=dtype)
    source = source_cls(SimpleNamespace(**config)).to(dtype=dtype)
    initialize(actual)
    pairs = pair_and_copy(actual, source)
    kinds = source_layer_types(raw)
    if [layer.kind for layer in actual.stack.layers] != kinds:
        raise AssertionError("Source checkpoint layer ordering changed")
    ids = torch.randint(config["vocab_size"], (2, 5))
    bf16 = dtype == torch.bfloat16
    errors = []
    actual.train(not bf16)
    source.train(not bf16)
    out, _ = actual.forward_tokens(ids)
    expected = source_run(source, ids, cache=None, past=0, dtype=dtype)
    errors.append(compare(out, expected, bf16=bf16))
    if not bf16:
        out.square().mean().backward()
        expected.square().mean().backward()
        for name, a, b, index in pairs:
            ga = a.grad if a.grad is not None else torch.zeros_like(a)
            gb = b.grad if b.grad is not None else torch.zeros_like(b)
            if index is not None:
                gb = gb[index]
            try:
                errors.append(compare(ga, gb, bf16=False))
            except AssertionError as exc:
                raise AssertionError(f"Gradient mismatch: {name}") from exc

    actual.eval()
    source.eval()
    with torch.no_grad():
        full, full_state = actual.forward_tokens(ids)
        source_cache = _SourceCache()
        expected_full = source_run(source, ids, cache=source_cache, past=0, dtype=dtype)
        errors.append(compare(full, expected_full, bf16=bf16))
        errors.extend(compare(a, b, bf16=bf16) for pair, expected_pair in zip(full_state, source_cache.pairs(config))
                      for a, b in zip(pair, expected_pair))
        source_cache = _SourceCache()
        state, chunks, source_chunks = None, [], []
        for start, stop in ((0, 2), (2, 4), (4, 5)):
            y, state = actual.forward_tokens(ids[:, start:stop], state)
            expected_y = source_run(source, ids[:, start:stop], cache=source_cache, past=start, dtype=dtype)
            chunks.append(y)
            source_chunks.append(expected_y)
            errors.append(compare(y, expected_y, bf16=bf16))
            errors.extend(compare(a, b, bf16=bf16) for pair, expected_pair in zip(state, source_cache.pairs(config))
                          for a, b in zip(pair, expected_pair))
        errors.extend((compare(torch.cat(chunks, 1), full, bf16=bf16),
                       compare(torch.cat(source_chunks, 1), expected_full, bf16=bf16)))
    return {"model": model, "case": "full-depth-reduced-text-backbone", "dtype": str(dtype).removeprefix("torch."),
            "layers": len(kinds), "checks": len(errors), "max_abs_error": max(errors), "passed": True,
            "source_path": record["source_file"], "source_sha256": record["source_sha256"]}


def run():
    cases = [check_model(model) for model in MAMBA_MODELS]
    cases.append(check_model("nemotron_3_5_lightning", dtype=torch.bfloat16))
    return {"scope": "Actual original full LM Forward over all exact layer types at reduced hidden/head/expert dimensions; synthetic CPU weights; independent original-source arithmetic; logical cache fixture; no real checkpoint or production kernels.",
            "cases": cases}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))
