"""Typed edges and exact child bindings for composed reference graphs."""

from dataclasses import dataclass
from hashlib import sha256
import json


def key(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def leaves(tree, path=()):
    if isinstance(tree, (tuple, list)):
        for index, child in enumerate(tree):
            yield from leaves(child, (*path, index))
    elif isinstance(tree, dict):
        for name, child in tree.items():
            yield from leaves(child, (*path, name))
    elif tree is not None:
        yield path, tree


def port(path):
    return json.dumps(path, separators=(",", ":"))


@dataclass(frozen=True)
class Ref:
    endpoint: str
    contract: dict


def dependencies(program, programs):
    """Expand typed call bindings to a boundary input/output reachability map."""
    contracts = dict(program["inputs"])
    ancestry = {name: {name} for name in contracts}
    for op in program["operations"]:
        for name in op["inputs"].values():
            if name not in ancestry:
                raise ValueError(f"Unbound input {name}")
        if "child" in op:
            child = programs[op["child"]]
            if op["outputs"] != child["output_ports"]:
                raise ValueError("Call output ports differ from the actual traced child")
            if {p: contracts[name] for p, name in op["inputs"].items()} != child["inputs"]:
                raise ValueError("Call input bindings do not satisfy the traced child contract")
            for p, parent_inputs in child["dependencies"].items():
                ancestry[op["id"] + p] = set().union(*(ancestry[op["inputs"][k]] for k in parent_inputs))
        else:
            reach = set().union(*(ancestry[name] for name in op["inputs"].values()))
            for p in op["outputs"]:
                ancestry[op["id"] + p] = reach
        contracts.update({op["id"] + p: value for p, value in op["outputs"].items()})
    if {name: contracts[ref] for name, ref in program["outputs"].items()} != program["output_ports"]:
        raise ValueError("Returned tensors differ from the traced output port contract")
    return {name: sorted(ancestry[ref]) for name, ref in program["outputs"].items()}


def verify_expansion(program, programs, direct):
    if dependencies(program, programs) != direct:
        raise ValueError("Expanded child bindings differ from the direct forward dependencies")
