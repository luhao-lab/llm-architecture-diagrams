"""Build Dense model, Stack, Block, GQA and Core from native PyTorch calls."""

from collections import defaultdict
import inspect
import json
import operator
from pathlib import Path
import re

import torch
from torch import nn
from torch.fx import GraphModule, Interpreter, Node
from torch.fx.node import map_arg

from llm_architecture_diagrams.paths import ROOT
from ..attention import AttentionCore
from ..compile import compile_graph
from ..decoder import DecoderLM, DecoderStack, build_dense_decoder
from ..decoder_compile import attention_graph, block_graph, ffn_graph, model_graph, primary_output_view
from ..fx_ir import ReferenceTracer, compile_fx
from ..validation import digest, read_model
from .catalog import COMPONENTS, definitions
from .ports import Ref, dependencies, key, leaves, port, verify_expansion
from .views import primitive_view


MODELS = ("llama_3_1_8b", "qwen3_8b")
PHASES = {"prefill": (2, 0), "decode": (1, 3)}
LEAF_TYPES = tuple(item for item in COMPONENTS if inspect.isclass(item))
LEAF_FUNCTIONS = tuple(item for item in COMPONENTS if inspect.isfunction(item))
STAMP = ("attention.py", "primitives.py", "decoder.py", "fx_ir.py", "compile.py",
         "decoder_compile.py", "composition/catalog.py", "composition/compile.py", "composition/ports.py", "composition/views.py")


def contract(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}


def map_tree(value, visit, path=()):
    if isinstance(value, (tuple, list)):
        return tuple(map_tree(child, visit, (*path, i)) for i, child in enumerate(value))
    if isinstance(value, dict):
        return {k: map_tree(child, visit, (*path, k)) for k, child in value.items()}
    return visit(value, path) if torch.is_tensor(value) else None


def tensor_ports(value):
    # Keep a tensor contract atomic even though it serializes as a dict.
    found = {}
    map_tree(value, lambda x, path: found.update({port(path): contract(x)}))
    return found


class Calls(Interpreter):
    def __init__(self, module):
        super().__init__(module)
        self.values = {}
        self.arguments = {}

    def run_node(self, node):
        self.arguments[node.name] = self.fetch_args_kwargs_from_env(node)
        result = super().run_node(node)
        self.values[node.name] = result
        return result


class StackCall(nn.Module):
    """Specialize only the Python tuple length; values remain FX input ports."""

    def __init__(self, stack):
        super().__init__()
        self.stack = stack

    def forward(self, x, cos, sin, attention_mask, caches):
        pairs = tuple((caches[i][0], caches[i][1]) for i in range(len(self.stack.layers)))
        return self.stack(x, cos, sin, attention_mask, pairs)


class ModelCall(nn.Module):
    """Expose the model's fixed cache tuple to the fully expanded FX trace."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, position_ids, attention_mask, caches):
        pairs = tuple((caches[i][0], caches[i][1]) for i in range(len(self.model.stack.layers)))
        return self.model(input_ids, position_ids, attention_mask, pairs)


def trace(module, args, *, expand=False):
    wrapper = StackCall(module) if isinstance(module, DecoderStack) else module
    if expand and isinstance(module, DecoderLM):
        wrapper = ModelCall(module)
    leaves_to_trace = () if expand else LEAF_TYPES
    if isinstance(module, DecoderStack) and not expand:
        leaves_to_trace = tuple(cls for cls in LEAF_TYPES if cls is not DecoderStack)
    leaf_functions = tuple(fn for fn in LEAF_FUNCTIONS if fn is not wrapper) if not expand else ()
    tracer = ReferenceTracer(leaves_to_trace, leaf_functions)
    tracer.record_stack_traces = not expand
    traced = tracer.trace(wrapper)
    fx = GraphModule(tracer.root, traced)
    with torch.no_grad():
        calls = Calls(fx)
        calls.run(*args)
    return fx, calls


def symbols(module):
    # PyTorch repr covers shapes and submodule structure. These scalar
    # forward controls are deliberately included even when repr omits them.
    return {"type": type(module).__name__, "repr": repr(module),
            "controls": [[name, child.training,
                          {attr: getattr(child, attr) for attr in ("eps", "dropout", "groups", "scale", "frequency_policy")
                           if hasattr(child, attr)}]
                         for name, child in module.named_modules()]}


def call_site(node, root):
    reference = root / "src/llm_architecture_diagrams/reference"
    for file, line in reversed(re.findall(r'File "([^"]+)", line (\d+)', node.stack_trace or "")):
        path = Path(file).resolve()
        if path.is_relative_to(reference) and "composition" not in path.parts:
            return {"path": path.relative_to(root).as_posix(), "line": int(line)}
    return None


def parameter_aliases(module):
    if not isinstance(module, nn.Module):
        return []
    groups = defaultdict(list)
    for name, param in module.named_parameters(remove_duplicate=False):
        groups[id(param)].append(name)
    return [names for names in groups.values() if len(names) > 1]


def asset_geometry(graph):
    return {
        "nodes": [[n["id"], n["rank"], n.get("lane"), n.get("width"), n["role"]] for n in graph["nodes"]],
        "edges": [[e["from"], e["to"], e.get("kind"), e.get("route"), e.get("from_port"),
                   e.get("to_port"), e.get("from_frac"), e.get("to_frac")] for e in graph["edges"]],
    }


class Compiler:
    def __init__(self, phase, source_hashes, root=ROOT):
        self.root = root
        self.phase = phase
        self.source_hashes = source_hashes
        self.programs = {}
        self.assets = {}

    def compile(self, module, args, *, config=None):
        component = COMPONENTS[type(module) if isinstance(module, nn.Module) else module]
        definition = key(component.definition(self.root, self.source_hashes))
        signature = symbols(module) if isinstance(module, nn.Module) else {"type": module.__name__}
        aliases = parameter_aliases(module)
        invocation = {"definition": definition, "module": signature, "inputs": tensor_ports(args),
                      "phase": self.phase, "source": self.source_hashes, "parameter_aliases": aliases}
        if config is not None:
            invocation["model_config"] = key(config)
        program_id = key(invocation)
        if program_id in self.programs:
            return program_id
        program = self.capture(module, args)
        direct = self.capture(module, args, expand=True)
        expected = dependencies(direct, {})
        verify_expansion(program, self.programs, expected)
        program.update(level=component.level, definition=definition, dependencies=expected, invocation=invocation,
                       asset=self.graph(component.level, module, args, config, program_id, program))
        self.programs[program_id] = program
        return program_id

    def capture(self, module, args, *, expand=False):
        fx, run = trace(module, args, expand=expand)
        refs, inputs, operations = {}, {}, []
        for node in fx.graph.nodes:
            value = run.values[node.name]
            if node.op == "placeholder":
                refs[node.name] = map_tree(value, lambda x, p: Ref(port((node.name, *p)), contract(x)))
                inputs.update({r.endpoint: r.contract for _, r in leaves(refs[node.name])})
                continue
            a, kw = map_arg((node.args, node.kwargs), lambda n: refs[n.name])
            if node.op == "output":
                output = {port(p): r.endpoint for p, r in leaves(a[0])}
                return {"inputs": inputs, "outputs": output, "output_ports": tensor_ports(value),
                        "operations": operations}
            if (node.op == "call_function" and node.target is operator.getitem
                    and isinstance(a[0], (tuple, dict))):
                refs[node.name] = a[0][node.args[1]]
                continue
            refs[node.name] = map_tree(value, lambda x, p: Ref(node.name + port(p), contract(x)))
            child = fx.get_submodule(node.target) if node.op == "call_module" else None
            symbol = type(child).__name__ if child is not None else getattr(node.target, "__name__", str(node.target))
            op = {"id": node.name, "symbol": f"{node.op}:{symbol}", "outputs": tensor_ports(value),
                  "inputs": {port(p): r.endpoint for p, r in leaves((a, kw)) if isinstance(r, Ref)}}
            if not expand:
                source = call_site(node, self.root)
                if source:
                    op["source"] = source
            if node.op == "call_function" and node.target in LEAF_FUNCTIONS:
                child = node.target
            target = type(child) if isinstance(child, nn.Module) else child
            if target in COMPONENTS and not expand:
                src_args, src_kw = run.arguments[node.name]
                binding = inspect.signature(child.forward if isinstance(child, nn.Module) else child).bind(*a, **kw)
                op["inputs"] = {port((name, *p)): r.endpoint for name, arg in binding.arguments.items()
                                for p, r in leaves(arg)}
                if src_kw:
                    raise ValueError("Dense composition expects positional child calls")
                op.update(target=node.target if isinstance(child, nn.Module) else child.__name__,
                          child=self.compile(child, src_args))
            operations.append(op)
        raise ValueError("Missing FX output")

    def graph(self, level, module, args, config, program_id, program):
        if level == "stack":
            return None
        if level == "model":
            graph, _ = model_graph(module, args, config)
        elif level == "block":
            graph, _ = block_graph(module, args)
        elif level == "gqa":
            graph, _ = attention_graph(module, args)
        elif level == "swiglu":
            graph, _ = ffn_graph(module, args[0])
        elif level == "core":
            q, k = args[:2]
            graph, _ = compile_graph(q.shape[1], k.shape[1], q.shape[-1], batch=q.shape[0],
                                     query_tokens=q.shape[-2], key_tokens=k.shape[-2])
        else:
            graph, _ = compile_fx(module, args)
            graph = primitive_view(level, graph)
        if level in {"model", "block", "gqa"}:
            graph = primary_output_view(graph)
        topology = [[op["symbol"], op["inputs"], list(op["outputs"])] for op in program["operations"]]
        template = key({"profile": "dense-fx-v1", "level": level, "ports": topology,
                        **asset_geometry(graph)})
        view = key({"template": template, "graph": graph, "phase": self.phase,
                    "invocation": program_id, "source": self.source_hashes})
        self.assets.setdefault(view, {"level": level, "template": template, "graph": graph})
        return view


def scenario(config, phase):
    q, past = PHASES[phase]
    module = build_dense_decoder(config, device="meta").eval()
    pair = tuple(torch.empty(1, config["num_key_value_heads"], past, config["head_dim"], device="meta")
                 for _ in range(2))
    ids = torch.empty(1, q, dtype=torch.long, device="meta")
    mask = torch.empty(1, 1, q, past + q, device="meta")
    positions = torch.empty_like(ids)
    caches = tuple(tuple(torch.empty_like(value) for value in pair) for _ in module.stack.layers)
    return module, (ids, positions, mask, caches)


def generate(root=ROOT):
    package = root / "src/llm_architecture_diagrams/reference"
    source = {name: digest(package / name) for name in STAMP}
    result = {"version": 2, "source": source, "models": {}, "programs": {}, "assets": {},
              "definitions": definitions(root, source), "comparison": {}}
    for phase in PHASES:
        compiler = Compiler(phase, source, root)
        for model in MODELS:
            _, config, _ = read_model(model, root)
            module, args = scenario(config, phase)
            program = compiler.compile(module, args, config=config)
            record = result["models"].setdefault(model, {
                "config_sha256": digest(root / "data/models" / model / "config.json"), "phases": {}})
            record["phases"][phase] = program
        if phase == "decode":
            assets = []
            for heads in (32, 24):
                core = AttentionCore(heads, 8, 128).eval()
                q = torch.empty(1, heads, 1, 128, device="meta")
                kv = torch.empty(1, 8, 4, 128, device="meta")
                mask = torch.empty(1, 1, 1, 4, device="meta")
                program = compiler.compile(core, (q, kv, kv, mask))
                assets.append(compiler.programs[program]["asset"])
            result["comparison"] = dict(zip(("32Q / 8KV", "24Q / 8KV"), assets))
        result["programs"].update(compiler.programs)
        result["assets"].update(compiler.assets)
    return result


if __name__ == "__main__":
    target = ROOT / "data/reference/dense_composition.json"
    catalog = generate()
    sections = []
    for section, entries in catalog.items():
        if isinstance(entries, dict):
            lines = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}"
                               for k, v in entries.items())
            encoded = "{\n" + lines + "\n  }"
        else:
            encoded = json.dumps(entries)
        sections.append(f"  {json.dumps(section)}: {encoded}")
    target.write_text("{\n" + ",\n".join(sections) + "\n}\n", encoding="utf-8")
