"""Explicit logical state ownership and execution schedules.

State metadata does not execute a layer or allocate a serving cache. Tensor
inputs and outputs remain part of the mechanism forward contract. A slot names
one logical allocation, irrespective of the number of readers or parameter
sharing. The schedule can therefore account for bytes without counting reads.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Mapping


DTYPE_BYTES = {"bool": 1, "int8": 1, "uint8": 1, "float16": 2,
               "bfloat16": 2, "float32": 4, "int32": 4, "int64": 8}


@dataclass(frozen=True)
class StateSlot:
    """A unique sequence/request state allocation, not a parameter tensor.

    `shape` uses concrete dimensions or caller-bound symbolic dimensions (e.g.
    B, S). A sliding-window consumer may bind S to its *allocated* window,
    rather than sequence length; a recurrent slot has no S dimension. Dtype
    records logical storage, not the reference's compute accumulation dtype.
    External inputs may be read before the first scheduled write (decode).
    """

    name: str
    owner: str
    shape: tuple[int | str, ...]
    dtype: str
    lifetime: str = "sequence"
    external: bool = False

    def __post_init__(self):
        if not self.name or not self.owner or not self.shape:
            raise ValueError("State slot needs name, owner and shape")
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"Unsupported logical state dtype: {self.dtype}")
        if self.lifetime not in {"sequence", "request", "step"}:
            raise ValueError("Unsupported state lifetime")
        if any(not isinstance(x, (int, str)) or (isinstance(x, int) and x < 0)
               or (isinstance(x, str) and not x) for x in self.shape):
            raise ValueError("State dimensions must be nonnegative or named")

    def concrete_shape(self, symbols: Mapping[str, int]) -> tuple[int, ...]:
        dims = tuple(symbols[d] if isinstance(d, str) else d for d in self.shape)
        if any(not isinstance(d, int) or d < 0 for d in dims):
            raise ValueError(f"Invalid dimension bindings for {self.name}")
        return dims

    def nbytes(self, symbols: Mapping[str, int]) -> int:
        return prod(self.concrete_shape(symbols)) * DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class ExecutionStep:
    """One actual invocation; parameter identity is deliberately independent.

    `actor` is the logical state writer identity. A shared parameter layer can
    be called by multiple different actors with distinct state ownership.
    """

    name: str
    parameter_layer: str
    actor: str
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionPlan:
    """Ordered plan for a single train/prefill/decode forward.

    Input state may be external for pre-existing state or empty-cache tensors.
    A slot is never duplicated for its consumers. This is logical accounting;
    hardware-specific padding, paging, quantization metadata and temporaries
    are intentionally not silently added.
    """

    phase: str
    steps: tuple[ExecutionStep, ...]
    slots: tuple[StateSlot, ...] = ()

    def __post_init__(self):
        if self.phase not in {"train", "prefill", "decode"}:
            raise ValueError(f"Unknown execution phase: {self.phase}")
        slots = {slot.name: slot for slot in self.slots}
        if len(slots) != len(self.slots):
            raise ValueError("A state allocation must have exactly one name")
        if len({step.name for step in self.steps}) != len(self.steps):
            raise ValueError("Execution invocation names must be unique")
        available = {slot.name for slot in self.slots if slot.external}
        for step in self.steps:
            if not step.name or not step.actor or not step.parameter_layer:
                raise ValueError("Each invocation needs an actor and parameter layer")
            for name in step.reads:
                if name not in slots or name not in available:
                    raise ValueError(f"{step.name}: state {name} is unavailable")
            for name in step.writes:
                if name not in slots or slots[name].owner != step.actor:
                    raise ValueError(f"{step.name}: {name} has a different state owner")
                available.add(name)
        if available != set(slots):
            raise ValueError(f"State has no writer or external input: {set(slots) - available}")

    @property
    def parameter_layers(self):
        return len({step.parameter_layer for step in self.steps})

    @property
    def execution_layers(self):
        return len(self.steps)

    def state_nbytes(self, symbols: Mapping[str, int], *, lifetime="sequence") -> int:
        return sum(slot.nbytes(symbols) for slot in self.slots if slot.lifetime == lifetime)

    def state_by_owner(self, symbols: Mapping[str, int], *, lifetime="sequence") -> dict[str, int]:
        totals: dict[str, int] = {}
        for slot in self.slots:
            if slot.lifetime == lifetime:
                totals[slot.owner] = totals.get(slot.owner, 0) + slot.nbytes(symbols)
        return totals


def decoder_kv_plan(depth, kv_heads, head_dim, *, phase="decode", dtype="bfloat16"):
    """Plan for independent full-attention DecoderLayers; one K/V per layer."""
    if min(depth, kv_heads, head_dim) <= 0:
        raise ValueError("Layer and head dimensions must be positive")
    steps, slots = [], []
    for i in range(depth):
        name = f"layer_{i}"
        names = tuple(f"{name}.{field}" for field in ("key", "value"))
        # For train no persistent cache is assumed. Prefill and decode use
        # sequence-lifetime slots; decode reads the old accumulated tensors.
        if phase == "train":
            steps.append(ExecutionStep(name, name, name))
            continue
        slots.extend(StateSlot(slot, name, ("B", kv_heads, "S", head_dim), dtype,
                               external=phase == "decode") for slot in names)
        steps.append(ExecutionStep(name, name, name, names if phase == "decode" else (), names))
    return ExecutionPlan(phase, tuple(steps), tuple(slots))
