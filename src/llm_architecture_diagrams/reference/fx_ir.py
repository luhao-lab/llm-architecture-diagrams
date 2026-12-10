"""Shared FX-to-IR compiler: execution supplies dependencies, Meta supplies shapes."""
from __future__ import annotations

from collections import Counter, defaultdict

from torch.fx import GraphModule, Node, Tracer
from torch.fx.passes.shape_prop import ShapeProp

from llm_architecture_diagrams.core.semantic_graph import canonical_graph


def tensor_records(meta, name):
    if hasattr(meta, "shape"):
        return [{"name": name, "shape": list(meta.shape)}]
    if isinstance(meta, (tuple, list)):
        return [tensor for i, item in enumerate(meta)
                for tensor in tensor_records(item, f"{name}.{i}")]
    if isinstance(meta, dict):
        return [tensor for key, item in meta.items()
                for tensor in tensor_records(item, f"{name}.{key}")]
    return []


def output_nodes(value):
    if isinstance(value, Node):
        return [value]
    if isinstance(value, (tuple, list)):
        return [node for item in value for node in output_nodes(item)]
    if isinstance(value, dict):
        return [node for item in value.values() for node in output_nodes(item)]
    raise ValueError("Reference graph output must be a tensor or collection of tensors")


class UnrepresentedMutationError(ValueError):
    """Expanded FX dataflow cannot show this mutation as an explicit edge."""


class ReferenceTracer(Tracer):
    """Preserve reusable semantic module boundaries, such as GQA or DecoderStack."""

    def __init__(self, leaf_modules, leaf_operations):
        super().__init__(autowrap_functions=leaf_operations)
        self.leaf_modules = leaf_modules

    def is_leaf_module(self, module, qualified_name):
        return isinstance(module, self.leaf_modules) or super().is_leaf_module(module, qualified_name)


def summarize_shapes(tensors):
    counts = Counter(tuple(record["shape"]) for record in tensors)
    return " + ".join((f"{count} × " if count > 1 else "") + str(list(shape))
                      for shape, count in counts.items())


class ContractShapeProp(ShapeProp):
    """Meta-only shape propagation for reviewed data-dependent leaf modules."""

    def __init__(self, module, shape_rules):
        super().__init__(module)
        self.shape_rules = shape_rules

    def call_module(self, target, args, kwargs):
        module = self.fetch_attr(target)
        for cls, rule in self.shape_rules.items():
            if isinstance(module, cls):
                return rule(module, *args, **kwargs)
        return super().call_module(target, args, kwargs)


def compile_fx(module, examples, *, leaf_operations=(), leaf_modules=(), shape_rules=None, display=None, pin_inputs=None,
               output_display=(), edge_display=None):
    """Trace forward execution; profiles may change labels/positions, never edges.

    The currently supported input domain consists of explicit tensor inputs.
    Phase-specific control paths should be traced separately with an appropriate
    module configuration. No allocations depend on model weights if modules
    and inputs are constructed on the meta device.
    """
    display, pin_inputs, edge_display = display or {}, pin_inputs or {}, edge_display or {}
    tracer = ReferenceTracer(leaf_modules, leaf_operations)
    graph = tracer.trace(module)
    traced = GraphModule(tracer.root, graph)
    order = {node: position for position, node in enumerate(traced.graph.nodes)}
    for node in traced.graph.nodes:
        if node.op == "call_module" and not node.users:
            raise UnrepresentedMutationError(f"Unused opaque call may write hidden state: {node.name}")
        name = getattr(node.target, "__name__", node.target)
        if node.op not in {"call_function", "call_method"} or not isinstance(name, str):
            continue
        inplace = (name.endswith("_") and not name.endswith("__")) or name in {"setitem", "__setitem__"}
        mutated = node.kwargs.get("out")
        if inplace and node.args:
            mutated = node.args[0]
        if inplace or mutated is not None:
            reads_old_node = isinstance(mutated, Node) and any(
                order[user] > order[node] for user in mutated.users
            )
            if not node.users or reads_old_node:
                raise UnrepresentedMutationError(f"Possible mutation without an explicit edge: {node.name}")
    traced.graph.eliminate_dead_code()
    traced.recompile()
    ContractShapeProp(traced, shape_rules or {}).propagate(*examples)
    ranks = {}
    for node in traced.graph.nodes:
        ranks[node.name] = max((ranks[parent.name] + 1 for parent in node.all_input_nodes), default=0)
    by_name = {node.name: node for node in traced.graph.nodes}
    for name, consumer in pin_inputs.items():
        if by_name[name].op != "placeholder" or by_name[name] not in by_name[consumer].all_input_nodes:
            raise ValueError("Only an actual input may be positioned near its actual consumer")
        ranks[name] = ranks[consumer] - 1

    nodes, edges = [], []

    def add(node_id, parent, rank, style, name, role="normal"):
        tensors = tensor_records(parent.meta.get("tensor_meta"), parent.name)
        shapes = summarize_shapes(tensors)
        item = {"id": node_id, "label": name, "rank": rank, "role": role, "sub": shapes}
        allowed = {"label", "lane", "width", "role", "shape", "suffix"}
        if set(style) - allowed:
            raise ValueError("Display metadata cannot modify dependencies or tensor contracts")
        item.update({key: val for key, val in style.items() if key != "suffix"})
        item["sub"] += style.get("suffix", "")
        nodes.append(item)

    def connect(parent, target):
        edge = {"from": parent.name, "to": target,
                "tensors": tensor_records(parent.meta.get("tensor_meta"), parent.name)}
        style = edge_display.get((parent.name, target), {})
        if set(style) - {"kind", "label", "route", "from_port", "to_port", "from_frac", "to_frac"}:
            raise ValueError("Edge metadata cannot modify dependencies or tensor contracts")
        edge.update(style)
        edges.append(edge)

    for node in traced.graph.nodes:
        if node.op == "output":
            parents = output_nodes(node.args[0])
            if output_display and len(output_display) != len(parents):
                raise ValueError("Output profile does not match returned tensors")
            for index, parent in enumerate(parents):
                node_id = f"output_{index}_{parent.name}"
                style = output_display[index] if output_display else {}
                add(node_id, parent, ranks[node.name], style, f"Output {index + 1}")
                connect(parent, node_id)
            continue
        add(node.name, node, ranks[node.name], display.get(node.name, {}),
            node.name.replace("_", " ").title(), "key" if node.op.startswith("call_") else "normal")
        for parent in node.all_input_nodes:
            connect(parent, node.name)

    # Unknown mechanisms get a deterministic generic rank/lane layout.
    counts = Counter(node["rank"] for node in nodes)
    indices = defaultdict(int)
    for node in nodes:
        rank = node["rank"]
        count = counts[rank]
        node.setdefault("lane", (indices[rank] + .5) / count)
        node.setdefault("width", min(.75, .88 / count))
        indices[rank] += 1
    return canonical_graph({"nodes": nodes, "edges": edges}), str(traced.code)
