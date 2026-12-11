"""Check the Dense reader's call bindings against its reviewed overview."""

from collections import Counter

from .ports import port


GQA_OVERVIEW_EDGES = Counter({
    ("x", "qproj"): 1, ("x", "kproj"): 1, ("x", "vproj"): 1,
    ("qproj", "qk"): 1, ("kproj", "qk"): 1, ("qk", "attn"): 2,
    ("vproj", "attn"): 1, ("attn", "out"): 1,
})


def _require(condition, location):
    if not condition:
        raise ValueError(f"Dense overview contract: {location}")


def _ops(program):
    return {op["id"]: op for op in program["operations"]}


def _binding(ops, id, inputs, location):
    actual = ops.get(id, {}).get("inputs")
    _require(actual == inputs, f"{location}/{id}: expected {inputs}, got {actual}")


def _gqa(program, qk_norm, location):
    ops = _ops(program)
    for projection in ("q_proj", "k_proj", "v_proj"):
        _binding(ops, projection, {'[0,0]': '["x"]'}, location)

    for suffix, projection in (("", "q"), ("_1", "k"), ("_2", "v")):
        _binding(ops, f"reshape{suffix}", {'[0,0]': f"{projection}_proj[]"}, location)
        _binding(ops, f"transpose{suffix}", {'[0,0]': f"reshape{suffix}[]"}, location)

    _require(("q_norm" in ops, "k_norm" in ops) == (qk_norm, qk_norm),
             f"{location}: Q/K norm coverage")
    if qk_norm:
        _binding(ops, "q_norm", {'["x"]': "transpose[]"}, location)
        _binding(ops, "k_norm", {'["x"]': "transpose_1[]"}, location)
    _binding(ops, "apply_rotary_pair", {
        '["q"]': "q_norm[]" if qk_norm else "transpose[]",
        '["k"]': "k_norm[]" if qk_norm else "transpose_1[]",
        '["cos"]': '["cos"]', '["sin"]': '["sin"]',
    }, location)
    _binding(ops, "cat", {'[0,0,0]': '["past_key"]', '[0,0,1]': "apply_rotary_pair[1]"}, location)
    _binding(ops, "cat_1", {'[0,0,0]': '["past_value"]', '[0,0,1]': "transpose_2[]"}, location)
    _binding(ops, "core", {
        '["q"]': "apply_rotary_pair[0]", '["k"]': "cat[]", '["v"]': "cat_1[]",
        '["attention_mask"]': '["attention_mask"]',
    }, location)
    for id, origin in (("transpose_3", "core[0]"), ("reshape_3", "transpose_3[]"),
                       ("contiguous", "reshape_3[]"), ("o_proj", "contiguous[]")):
        _binding(ops, id, {'[0,0]': origin}, location)
    _require(program["outputs"].get("[0]") == "o_proj[]" and
             program["outputs"].get("[2]") == "cat[]" and
             program["outputs"].get("[3]") == "cat_1[]", f"{location}: returned attention and KV")


def _block(program, programs, qk_norm, location):
    ops = _ops(program)
    _binding(ops, "attention_norm", {'["x"]': '["x"]'}, location)
    _binding(ops, "attention", {
        '["x"]': "attention_norm[]", '["cos"]': '["cos"]', '["sin"]': '["sin"]',
        '["attention_mask"]': '["attention_mask"]',
        '["past_key"]': '["past_key"]', '["past_value"]': '["past_value"]',
    }, location)
    _binding(ops, "add", {'[0,0]': '["x"]', '[0,1]': "attention[0]"}, location)
    _binding(ops, "ffn_norm", {'["x"]': "add[]"}, location)
    _binding(ops, "ffn", {'["x"]': "ffn_norm[]"}, location)
    _binding(ops, "add_1", {'[0,0]': "add[]", '[0,1]': "ffn[]"}, location)
    _require(program["outputs"] == {"[0]": "add_1[]", "[1]": "attention[2]", "[2]": "attention[3]"},
             f"{location}: layer returns")
    _gqa(programs[ops["attention"]["child"]], qk_norm, f"{location}/attention")


def verify_dense_overview(spec, model, programs, audit):
    """Check projected Dense semantics and the inset's rendered edge multiset.

    The reviewed main diagram's geometry is outside the edge audit. The inset
    audit identifies graphical endpoints and multiplicities, while the trace
    checks the independently named Q/K/V ports.
    """
    location = spec["title"]
    layer_count = spec["main"]["layers"]
    gqa = next(module for module in spec["modules"] if module["id"] == "gqa")
    _require(gqa["count"] == f"{layer_count} layers", f"{location}: overview GQA repetition")
    edges = Counter((edge["from"], edge["to"]) for edge in audit["edges"]
                    if edge["panel"] == "module:gqa")
    _require(edges == GQA_OVERVIEW_EDGES, f"{location}: rendered GQA inset edge multiplicity")
    rotary = next(node["label"] for node in audit["nodes"]
                  if node["panel"] == "module:gqa" and node["id"] == "qk")
    expected_norm = rotary == "Q/K RMSNorm + RoPE"
    _require(expected_norm or rotary == "RoPE on Q/K", f"{location}: unrecognized Q/K overview label")

    factors = {port((key,)): port((key,)) for key in ("cos", "sin", "attention_mask")}
    for phase, root_id in model["phases"].items():
        scope = f"{location}/{phase}"
        root = programs[root_id]
        for names in root["invocation"]["parameter_aliases"]:
            owners = {name.split(".")[2] for name in names if name.startswith("stack.layers.")}
            _require(len(owners) <= 1, f"{scope}: parameter aliases across decoder layers")
        ops = _ops(root)
        _binding(ops, "embedding", {'[0,0]': '["input_ids"]'}, scope)
        _binding(ops, "rope", {'["x"]': "embedding[]", '["position_ids"]': '["position_ids"]'}, scope)
        caches = {port(("caches", i, k)) for i in range(layer_count) for k in range(2)}
        _binding(ops, "stack", {
            '["x"]': "embedding[]", '["cos"]': "rope[0]", '["sin"]': "rope[1]",
            '["attention_mask"]': '["attention_mask"]', **{key: key for key in sorted(caches)},
        }, scope)
        _binding(ops, "final_norm", {'["x"]': "stack[0]"}, scope)
        _binding(ops, "lm_head", {'[0,0]': "final_norm[]"}, scope)
        _require(root["outputs"] == {
            "[0]": "lm_head[]",
            **{port((1, i, k)): "stack" + port((1, i, k))
               for i in range(layer_count) for k in range(2)},
        }, f"{scope}: model returns")
        stack = programs[ops["stack"]["child"]]
        _require(len(stack["operations"]) == layer_count, f"{scope}: decoder repetition count")
        previous = '["x"]'
        returns = {}
        checked = set()
        for index, layer in enumerate(stack["operations"]):
            key = f"stack_layers_{index}"
            _require(layer["id"] == key and layer["target"] == f"stack.layers.{index}",
                     f"{scope}: ordered layer occurrence {index}")
            _require(layer["inputs"] == {
                '["x"]': previous, **factors,
                '["past_key"]': port(("caches", index, 0)),
                '["past_value"]': port(("caches", index, 1)),
            }, f"{scope}/{key}: residual and per-layer cache inputs")
            for k in range(2):
                returns[port((1, index, k))] = key + port((k + 1,))
            previous = key + "[0]"
            if layer["child"] not in checked:
                _block(programs[layer["child"]], programs, expected_norm, f"{scope}/{key}")
                checked.add(layer["child"])
        _require(stack["outputs"] == {"[0]": previous, **returns}, f"{scope}: stack residual and KV returns")
