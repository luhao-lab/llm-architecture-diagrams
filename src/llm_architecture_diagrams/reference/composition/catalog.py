"""Versioned definitions for the executable components exposed in the atlas."""
from dataclasses import dataclass
import inspect
from pathlib import Path

from ..attention import AttentionCore, GQA
from ..decoder import DecoderLayer, DecoderLM, DecoderStack, SwiGLU
from ..primitives import RMSNorm, RotaryEmbedding, apply_rotary_pair
from .ports import key


@dataclass(frozen=True)
class Component:
    name: str
    level: str
    implementation: object

    def source(self, root):
        forward = (self.implementation.forward if inspect.isclass(self.implementation)
                   else self.implementation)
        lines, start = inspect.getsourcelines(forward)
        return {
            "path": Path(inspect.getsourcefile(forward)).resolve().relative_to(root).as_posix(),
            "start": start,
            "end": start + len(lines) - 1,
            "symbol": forward.__qualname__,
        }

    def definition(self, root, stamp):
        source = self.source(root)
        return {
            "name": self.name,
            "level": self.level,
            "source": {**source, "sha256": stamp[Path(source["path"]).name]},
        }


COMPONENTS = {
    component.implementation: component
    for component in (
        Component("DecoderLM", "model", DecoderLM),
        Component("DecoderStack", "stack", DecoderStack),
        Component("DecoderLayer", "block", DecoderLayer),
        Component("GQA", "gqa", GQA),
        Component("AttentionCore", "core", AttentionCore),
        Component("SwiGLU", "swiglu", SwiGLU),
        Component("RMSNorm", "rmsnorm", RMSNorm),
        Component("RoPE factors", "rope_factors", RotaryEmbedding),
        Component("RoPE rotation", "rope", apply_rotary_pair),
    )
}


def definitions(root, stamp):
    records = [spec.definition(root, stamp) for spec in COMPONENTS.values()]
    return {key(record): record for record in records}
