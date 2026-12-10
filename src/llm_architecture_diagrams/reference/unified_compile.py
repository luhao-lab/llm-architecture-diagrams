"""Compile executable reference examples to the common IR.

This is the extension entry point for the standard library.  A reduced fixture
executes before compilation.  Symbolic FX + Meta propagation are preferred;
dynamic modules may be declared semantic leaves, whose *sample-specific*
shape contracts are obtained from the actual forward call rather than inferred
from a model name or a hand-written dependency graph.

The CPU fixture is a shape/execution check, not an independent source oracle.
Independent parity evidence belongs to the mechanism's validation record.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import inspect
import io
import json
import keyword
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils._pytree import tree_leaves

from llm_architecture_diagrams.paths import ROOT
from .fx_ir import UnrepresentedMutationError, compile_fx

PACKAGE = Path(__file__).parent
METADATA_PATTERN = "*_extended.json"
CATALOG_FILE = "extended_ir.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(target):
    """Resolve a symbol from the reference package, never arbitrary user code."""
    module, symbol = target.split(":", 1)
    if not module.isidentifier() or not symbol.isidentifier():
        raise ValueError(f"Invalid reference symbol {target!r}")
    return getattr(importlib.import_module(f"{__package__}.{module}"), symbol)


def make_input(description):
    """Create a deterministic, reduced example tensor or nested input contract."""
    if description is None or isinstance(description, (str, bool, int, float)):
        return description
    if isinstance(description, list):
        return tuple(make_input(item) for item in description)
    if "items" in description:
        return tuple(make_input(item) for item in description["items"])
    dtype = getattr(torch, description.get("dtype", "float32"))
    shape = tuple(description["shape"])
    fill = description.get("fill", "randn")
    if fill == "zeros":
        return torch.zeros(shape, dtype=dtype)
    if fill == "ones":
        return torch.ones(shape, dtype=dtype)
    if fill == "ids":
        return torch.randint(description.get("high", 8), shape, dtype=dtype)
    if fill == "negatives":
        return -torch.rand(shape, dtype=dtype)
    if fill == "positive":
        return torch.rand(shape, dtype=dtype) + 0.1
    if fill != "randn":
        raise ValueError(f"Unknown fixture fill: {fill}")
    return torch.randn(shape, dtype=dtype)


def sample(case):
    if "factory" in case:
        module, inputs = resolve(case["factory"])()
        names = case.get("input_names")
    else:
        cls = resolve(case["target"])
        module = cls(*case.get("args", []), **case.get("kwargs", {}))
        inputs = tuple(make_input(description) for description in case["inputs"])
        names = case.get("input_names") or [
            d.get("name", f"input_{i}") if isinstance(d, dict) else f"input_{i}"
            for i, d in enumerate(case["inputs"])
        ]
    if not isinstance(module, nn.Module):
        raise TypeError("A reference fixture must return an nn.Module")
    inputs = tuple(inputs)
    if names is None:
        names = list(inspect.signature(module.forward).parameters)[:len(inputs)]
    if len(names) != len(inputs):
        raise ValueError("Example input names must describe every provided argument")
    if len(set(names)) != len(names) or any(not name.isidentifier() or keyword.iskeyword(name) or name == "self" for name in names):
        raise ValueError("Input names must be unique Python identifiers")
    module.train(case.get("train", False))
    return module, inputs, names


def _literal_input(value):
    """Only specialize metadata/literal control inputs, never a tensor's values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_literal_input(v) for v in value)
    return False


def _forward_wrapper(module, names, constants=None):
    # FX must see explicit positional arguments, including the phase's supplied
    # cache/state but not omitted optional defaults. The names have been
    # identifier-validated; executable math remains in the original module.
    constants = constants or {}
    namespace = {f"_literal_{name}": value for name, value in constants.items()}
    signature = "".join(", " + name for name in names if name not in constants)
    arguments = ", ".join(f"_literal_{name}" if name in constants else name for name in names)
    exec(f"def forward(self{signature}):\n    return self.mechanism({arguments})", namespace)
    cls = type("ReferenceExample", (nn.Module,), {"forward": namespace["forward"]})
    wrapper = cls()
    wrapper.mechanism = module
    return wrapper


def tensor_tree(value, name):
    """Record logical tensor shapes, dtypes and bytes at an execution boundary."""
    if torch.is_tensor(value):
        return [{
            "name": name, "shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch."),
            "bytes": value.numel() * value.element_size(),
        }]
    if isinstance(value, (list, tuple)):
        return [record for i, item in enumerate(value) for record in tensor_tree(item, f"{name}.{i}")]
    if isinstance(value, dict):
        return [record for key, item in value.items() for record in tensor_tree(item, f"{name}.{key}")]
    return []


def _signature(value):
    if torch.is_tensor(value):
        return ("tensor", tuple(value.shape), value.dtype)
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_signature(item) for item in value))
    if isinstance(value, dict):
        return ("dict", tuple((key, _signature(item)) for key, item in value.items()))
    return (type(value), value)


def _meta(value):
    if torch.is_tensor(value):
        return torch.empty(tuple(value.shape), device="meta", dtype=value.dtype)
    if isinstance(value, tuple):
        return tuple(_meta(item) for item in value)
    if isinstance(value, list):
        return [_meta(item) for item in value]
    if isinstance(value, dict):
        return {key: _meta(item) for key, item in value.items()}
    return value


def _tensor_versions(values):
    return [(value, value._version) for value in tree_leaves(values)
            if torch.is_tensor(value) and not torch.is_inference(value)]


def _check_tensor_versions(versions, where):
    if any(value._version != version for value, version in versions):
        raise UnrepresentedMutationError(f"Observed input or registered state mutation at {where}")


def _capture(module, inputs, leaf_types, *, boundary_only=False):
    """Capture verified leaf result signatures using this exact CPU execution."""
    traces = {}
    handles = []

    for path, child in module.named_modules():
        if not isinstance(child, leaf_types):
            continue
        traces[path] = {}

        snapshots = []
        if not boundary_only:
            def snapshot(leaf, args, kwargs, stack=snapshots):
                stack.append(_tensor_versions((args, kwargs, list(leaf.buffers()), list(leaf.parameters()))))

            handles.append(child.register_forward_pre_hook(snapshot, with_kwargs=True))

        def record(_module, args, kwargs, out, path=path, stack=snapshots):
            if not boundary_only:
                _check_tensor_versions(stack.pop(), path or "root")
            key = (_signature(args), _signature(kwargs))
            known = traces[path].get(key)
            result = _meta(out)
            if known is not None and _signature(known) != _signature(result):
                raise ValueError(f"Data-dependent shape at {path!r} is not a fixed sample contract")
            traces[path][key] = result

        handles.append(child.register_forward_hook(record, with_kwargs=True))
    try:
        versions = [] if boundary_only else _tensor_versions(
            (inputs, list(module.buffers()), list(module.parameters()))
        )
        with torch.no_grad():
            output = module(*inputs)
        _check_tensor_versions(versions, "root")
    finally:
        for handle in handles:
            handle.remove()
    return output, traces


def _shape_rule(module, *args, **kwargs):
    key = (_signature(args), _signature(kwargs))
    contracts = module._reference_shape_contracts
    if key not in contracts:
        raise ValueError("Semantic leaf called with a shape not observed in the CPU example")
    return contracts[key]


def _trace(module, inputs, names, leaf_types, leaf_operations=(), constant_inputs=(),
           *, boundary_only=False):
    # Work on copies: some reference cache implementations update tensors.
    cpu = copy.deepcopy(module)
    output, traces = _capture(cpu, copy.deepcopy(inputs), leaf_types, boundary_only=boundary_only)
    meta = copy.deepcopy(module).to("meta")
    for path, child in meta.named_modules():
        if path in traces:
            child._reference_shape_contracts = traces[path]
    constants = {name: value for name, value in zip(names, inputs) if name in constant_inputs}
    if set(constants) != set(constant_inputs) or not all(_literal_input(v) for v in constants.values()):
        raise ValueError("Constant fixture inputs must be named non-tensor literal control values")
    wrapper = _forward_wrapper(meta, names, constants)
    traced_inputs = tuple(_meta(value) for name, value in zip(names, inputs) if name not in constants)
    # Shapes are propagated in Meta with only explicitly observed dynamic
    # leaves substituted.  Failure is not hidden as numerical source parity.
    graph, code = compile_fx(
        wrapper, traced_inputs,
        leaf_modules=leaf_types, leaf_operations=leaf_operations,
        shape_rules={item: _shape_rule for item in leaf_types},
    )
    for node in graph["nodes"]:
        label = node["label"]
        if label == "Mechanism":
            label = type(module).__name__
        elif label.startswith("Mechanism "):
            label = label.removeprefix("Mechanism ")
        node["label"] = label
    # Leaf names are presentation only. On a DSA prefill fixture the actual
    # invoked layers expose a typed output (hidden, persistent state, selected
    # IDs). Read their real owner property, rather than inferring an index
    # owner from a model name or manually wiring a cross-layer edge.
    if type(module).__name__ == "DSADecoderLM":
        nodes = {node["id"]: node for node in graph["nodes"]}
        for i, layer in enumerate(module.layers):
            key = f"mechanism_layers_{i}"
            if key in nodes:
                owner = layer.attention.indexer is not None
                nodes[key]["label"] = f"DSA layer {i} · {'owner' if owner else 'reader'}"
        for name, source, index in re.findall(r"^\s*(\w+) = (mechanism_layers_\d+)\[(\d+)\]", code, flags=re.MULTILINE):
            if name in nodes and source in nodes and int(index) < 3:
                nodes[name]["label"] = ("Hidden states", "Updated state", "Index IDs")[int(index)]
    return graph, code, output


def _boundary_graph(module, inputs, names):
    return _trace(module, inputs, names, (type(module),), boundary_only=True)


def _drawability(graph):
    """Keep expanded CI artifacts even when the compact mobile view is dense."""
    ranks = {n["rank"] for n in graph["nodes"]}
    parallel = max(sum(n["rank"] == rank for n in graph["nodes"]) for rank in ranks)
    return len(graph["nodes"]) <= 75 and parallel <= 8 and len(ranks) <= 42


def _tensor_projection(graph, code):
    """Display only tensor dataflow where FX materializes shape bookkeeping.

    Remove known non-tensor .shape/.dtype/.device/.ndim queries and their
    scalar indexing nodes when the consumer also consumes a real tensor.
    This is an explicitly labelled subgraph, not a contraction inventing
    transitive edges; the untouched complete graph/code stay in the catalog.
    """
    from llm_architecture_diagrams.core.semantic_graph import canonical_graph, ranks_for
    nodes = {node["id"]: node for node in graph["nodes"]}
    parents, children = defaultdict(list), defaultdict(list)
    for edge in graph["edges"]:
        parents[edge["to"]].append(edge)
        children[edge["from"]].append(edge)
    roots = set(re.findall(r"^\s*(\w+) = \w+\.(?:shape|dtype|device|ndim)\b", code, flags=re.MULTILINE))
    remove = {id for id in roots if id in nodes and not nodes[id].get("sub")}
    changed = True
    while changed:
        before = len(remove)
        for id, node in nodes.items():
            if (id.startswith("getitem") and not node.get("sub") and parents[id]
                    and all(edge["from"] in remove for edge in parents[id])):
                remove.add(id)
        changed = len(remove) != before
    if not remove:
        return None
    # Leave a metadata chain intact when removing it would obscure the only
    # source of a live tensor (e.g. an arange created from a sequence length).
    if any(not any(parent["from"] not in remove and parent.get("tensors") for parent in parents[edge["to"]])
           for id in remove for edge in children[id] if edge["to"] not in remove):
        return None
    projected_nodes = [copy.deepcopy(node) for id, node in nodes.items() if id not in remove]
    projected_edges = [copy.deepcopy(edge) for edge in graph["edges"] if edge["from"] not in remove and edge["to"] not in remove]
    ranks = ranks_for([node["id"] for node in projected_nodes], projected_edges)
    sizes, positions = Counter(ranks.values()), defaultdict(int)
    for node in projected_nodes:
        rank = ranks[node["id"]]
        node.update(rank=rank, lane=(positions[rank] + .5) / sizes[rank], width=min(.75, .88/sizes[rank]))
        positions[rank] += 1
    return canonical_graph({"nodes": projected_nodes, "edges": projected_edges})


def _cost(module, inputs):
    # This is intentionally a lower-bound *operator count*, not kernel latency
    # or theoretical model FLOPs; convolutions / GEMM recognized by torch's
    # profiler count, unsupported operations do not.
    params = sum(parameter.numel() for parameter in module.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())
    # Avoid backend-specific profiler effects in the reproducible IR. Count
    # known Linear and Conv1d operations in the actual forward via hooks:
    # 2 FLOPs per multiply-add (bias, activations and dynamic math excluded).
    counted = []
    handles = []

    def linear(child, args, out):
        if torch.is_tensor(out):
            counted.append(2 * out.numel() * child.in_features)

    def conv(child, args, out):
        if isinstance(out, (tuple, list)) and out:
            out = out[0]
        if torch.is_tensor(out):
            counted.append(2 * out.numel() * child.in_channels // child.groups * child.kernel_size[0])

    for child in module.modules():
        if isinstance(child, nn.Linear):
            handles.append(child.register_forward_hook(linear))
        elif isinstance(child, nn.Conv1d):
            handles.append(child.register_forward_hook(conv))
    try:
        with torch.no_grad():
            module(*copy.deepcopy(inputs))
    finally:
        for handle in handles:
            handle.remove()
    return {
        "parameters": params, "parameter_bytes": parameter_bytes,
        "counted_linear_conv_flops": sum(counted),
        "counted_calls": len(counted),
        "scope": "Reduced fixture; lower-bound FLOPs for observed nn.Linear/Conv1d tensor outputs (2 FLOPs/MAC). Other arithmetic, any discarded convolution outputs, backward, cache allocation and kernel overhead not counted.",
    }


def compile_example(case):
    """Compile one fixture; the full graph and reduced boundary are separate.

    If a root is opaque (or direct FX fails), the contract graph is explicitly
    identified as such.  Its edge set is created by FX tracing the real call,
    and its outputs come from the observed CPU run.  No data-dependent internal
    edges are guessed. A later richer fixture can expose submodule boundaries.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3407)
        module, inputs, names = sample(case)
        constant_inputs = tuple(case.get("constant_inputs", []))
        leaf_types = tuple(resolve(item) for item in case.get("leaf_types", []))
        leaf_operations = tuple(resolve(item) for item in case.get("leaf_operations", []))
        error = None
        if case.get("opaque", False):
            graph, code, output = _boundary_graph(module, inputs, names)
            mode = "runtime-verified-boundary"
        else:
            try:
                # ShapeProp logs a traceback before raising; a recorded error
                # type is enough for the explicit fallback classification.
                with contextlib.redirect_stderr(io.StringIO()):
                    graph, code, output = _trace(module, inputs, names, leaf_types, leaf_operations, constant_inputs)
                mode = "fx-meta-with-verified-leaves" if leaf_types else "fx-meta"
            except Exception as exc:
                error = type(exc).__name__
                graph, code, output = _boundary_graph(module, inputs, names)
                mode = "runtime-verified-boundary"
        boundary, boundary_code, _ = _boundary_graph(module, inputs, names)
        projection = None
        if mode != "runtime-verified-boundary":
            projection = _tensor_projection(graph, code)
        if projection and _drawability(projection):
            display, display_mode = projection, "tensor-projection"
        elif mode != "runtime-verified-boundary" and _drawability(graph):
            display, display_mode = graph, "expanded"
        else:
            display, display_mode = boundary, "boundary"
        inputs_record = [
            row for name, value in zip(names, inputs) for row in tensor_tree(value, name)
        ]
        output_record = tensor_tree(output, "output")
        if not output_record:
            raise ValueError("No tensor output in executable mechanism fixture")
        cost = _cost(copy.deepcopy(module), inputs)
        state_names = tuple(case.get("state_names", []))
        known_state = [row for row in (*inputs_record, *output_record)
                       if any(row["name"] == name or row["name"].startswith(name + ".") for name in state_names)]
        return {
            "mode": mode, "fallback_error_type": error,
            "constant_inputs": json.loads(json.dumps({name: value for name, value in zip(names, inputs) if name in constant_inputs and mode != "runtime-verified-boundary"})),
            "display_mode": display_mode,
            "graph": graph, "fx_code": code, "display_graph": display,
            "boundary_graph": boundary, "boundary_fx_code": boundary_code,
            "inputs": inputs_record, "outputs": output_record,
            "state": known_state,
            "cost": cost,
        }


def read_variants(root=ROOT):
    metadata = []
    seen = set()
    for path in sorted((root / "data/reference").glob(METADATA_PATTERN)):
        records = json.loads(path.read_text())["variants"]
        for record in records:
            id = record["id"]
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", id) or id in seen:
                raise ValueError(f"Invalid or duplicate variant id: {id}")
            if not record["family"] or not record["title"]:
                raise ValueError(f"Missing family/title for {id}")
            seen.add(id)
            metadata.append({**record, "metadata_file": path.relative_to(root).as_posix()})
    return metadata


def generate(root=ROOT):
    variants = read_variants(root)
    records = []
    source_paths = set()
    for metadata in variants:
        id = metadata["id"]
        module = metadata["module"]
        if Path(module).name != module or not module.endswith(".py"):
            raise ValueError(f"Invalid module path in {id}")
        source_paths.add(f"src/llm_architecture_diagrams/reference/{module}")
        source_paths.add(metadata["metadata_file"])
        for path in metadata.get("source_paths", []):
            source_paths.add(path)
        for path in metadata.get("test_paths", []):
            source_paths.add(path)
        validation = metadata.get("validation")
        if isinstance(validation, dict) and isinstance(validation.get("report"), str):
            report = validation["report"]
            if report.startswith("data/reference/") and report.endswith(".json"):
                source_paths.add(report)
        example = metadata.get("example")
        if example:
            for target in [example.get("target"), example.get("factory"), *example.get("leaf_types", []), *example.get("leaf_operations", [])]:
                if target:
                    source_paths.add(f"src/llm_architecture_diagrams/reference/{target.split(':',1)[0]}.py")
            print(f"compile {id}", flush=True)
            trace = compile_example(example)
        else:
            trace = None
        records.append({**metadata, "trace": trace})
    # Include transitive standard implementation files, not just displayed
    # symbols. Any changed mechanism invalidates the frozen publication.
    source_paths.update(path.relative_to(root).as_posix() for path in PACKAGE.glob("*.py")
                        if path.name not in {"extended_publication.py","coverage.py"})
    source_paths.update(path.relative_to(root).as_posix() for path in (root / "tests").glob("test_reference*.py"))
    files = {}
    for relative in sorted(source_paths):
        path = root / relative
        if path.is_absolute() and not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Source evidence path escapes the repository: {relative}")
        if not path.is_file():
            raise ValueError(f"Missing extended reference evidence: {relative}")
        files[relative] = digest(path)
    return {"schema_version": 1, "source_hashes": files, "variants": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/reference" / CATALOG_FILE)
    args = parser.parse_args()
    result = generate()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(result['variants'])} registered variants; {sum(v['trace'] is not None for v in result['variants'])} executable graph fixtures")


if __name__ == "__main__":
    main()
