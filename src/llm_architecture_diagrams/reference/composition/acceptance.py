"""Reproduce the frozen model onboarding and dynamic attention trace gates.

These are reduced CPU fixtures and real-config Meta construction checks.
Expanded ATen replay of a concrete sparse fixture does not certify other
input values, runtime kernels, a full sparse checkpoint, or layout reuse.
"""

import argparse
import inspect
from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten

from llm_architecture_diagrams.paths import ROOT
from ..deepseek_v41_attention import V41AttentionSlice
from ..models import build_model, registered_models
from ..qsa import Qwen4QSAAttention
from ..unified_compile import compile_example, read_variants
from ..validation import digest, read_model
from .compile import MODELS, STAMP, Compiler, scenario

# Freeze before running. Select existing, source-bound builders across the
# five execution shapes available here. Loop has no full registered builder.
SAMPLE = (
    ("llama_3_1_8b", "dense"), ("qwen3_8b", "dense"),
    ("llama_3_2_3b", "dense"), ("qwen3_30b_a3b", "MoE"),
    ("gpt_oss_20b", "MoE + SWA"), ("glm_5", "DSA"),
    ("deepseek_v3_2", "DSA"), ("qwen3_5_397b", "GDN + Attention"),
    ("nemotron_3_nano", "SSM + Attention"), ("nemotron_3_ultra", "SSM + MoE"),
)


def signature(value):
    flat, _ = tree_flatten(value)
    return [{"shape": list(x.shape), "dtype": str(x.dtype).removeprefix("torch.")}
            for x in flat if torch.is_tensor(x)]


def replay(module, examples):
    # Preload Dynamo before entering the proxy mode (older Torch releases do
    # this lazily). Real tracing specializes the tested data-dependent guards.
    import torch._dynamo  # noqa: F401
    from torch.fx.experimental.proxy_tensor import make_fx

    with torch.no_grad():
        baseline = module(*examples)
        graph = make_fx(module, _error_on_data_dependent_ops=False)(*examples)
        torch.testing.assert_close(tree_flatten(graph(*examples))[0], tree_flatten(baseline)[0])
        # Change the floating-point hidden states while preserving the input
        # contract and state/count guards. Avoid treating cached constants as inputs.
        altered = (examples[0] + .17, *examples[1:])
        torch.testing.assert_close(tree_flatten(graph(*altered))[0], tree_flatten(module(*altered))[0])
    operations = Counter(str(node.target) for node in graph.graph.nodes if node.op == "call_function")
    lines, start = inspect.getsourcelines(module.forward)
    source = Path(inspect.getsourcefile(module.forward)).resolve().relative_to(ROOT)
    return {
        "mode": "concrete-aten-fx-replay",
        "operators": sum(operations.values()),
        "inputs": signature(examples),
        "outputs": signature(baseline),
        "replays": 2,
        "source": {"path": source.as_posix(), "start": start, "end": start + len(lines) - 1,
                   "symbol": type(module).__name__ + ".forward"},
        "fx_code": graph.code,
    }


def sparse_fixtures():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(928)
        qsa = Qwen4QSAAttention(8, 2, 1, 4, 3, 4, 2, 4).eval()
        x, angle = torch.randn(1, 5, 8), torch.randn(1, 5, 2)
        q_prefill = (x[:, :4], angle[:, :4].cos(), angle[:, :4].sin(), torch.arange(5)[None])
        q_state = qsa(*q_prefill)[-1]
        q_decode = (x[:, 4:], angle[:, 4:].cos(), angle[:, 4:].sin(), torch.arange(6)[None], q_state)
        deepseek = V41AttentionSlice(12, 4, 8, 6, 2, 5, 3, 2, 3, 8, 1, 1, 1).eval()
        y, angle = torch.randn(1, 5, 12), torch.randn(1, 5, 4)
        d_prefill = (y[:, :4], angle.cos(), angle.sin())
        d_state = deepseek(*d_prefill)[1]
        d_decode = (y[:, 4:], angle.cos(), angle.sin(), d_state)
        return {
            "qwen4-qsa-attention": {phase: replay(qsa, args)
                                    for phase, args in (("prefill", q_prefill), ("decode", q_decode))},
            "deepseek-v41-full-reindex-reuse": {phase: replay(deepseek, args)
                                               for phase, args in (("prefill", d_prefill), ("decode", d_decode))},
        }


def onboarding():
    variants = {id: item for item in read_variants() if item.get("coverage") == "full_reference"
                for id in item["models"]}
    registered = registered_models()
    reference = ROOT / "src/llm_architecture_diagrams/reference"
    stamps = {name: digest(reference / name) for name in STAMP}
    rows = []
    for model, family in SAMPLE:
        binding = registered[model]
        full = build_model(model)
        parameters = list(full.parameters())
        if not parameters or any(parameter.device.type != "meta" for parameter in parameters):
            raise ValueError(f"Invalid real-config Meta construction for {model}")
        row = {"model": model, "family": family, "builder": binding.builder,
               "config_sha256": digest(ROOT / "data/models" / model / "config.json"),
               "meta_parameters": sum(p.numel() for p in parameters)}
        if family == "dense":
            _, config, _ = read_model(model)
            compiler = Compiler("prefill", stamps)
            program = compiler.programs
            root = compiler.compile(*scenario(config, "prefill"), config=config)
            row.update(mode="composed-fx-meta", component_invocations=len(program),
                       output_ports=len(program[root]["output_ports"]), workbench=model in MODELS)
        else:
            evidence = variants[model]
            traced = compile_example(evidence["example"])
            row.update(mode=traced["mode"], display_mode=traced["display_mode"], workbench=False,
                       output_ports=len(traced["outputs"]), fallback=traced["fallback_error_type"])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = ("qsa.py", "deepseek_v41_attention.py", "composition/acceptance.py")
    prefix = Path("src/llm_architecture_diagrams/reference")
    result = {
        "version": 1, "torch": torch.__version__, "models": onboarding(),
        "sparse_fixtures": sparse_fixtures(),
        "sources": {str(prefix / path): digest(ROOT / prefix / path) for path in paths},
    }
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
