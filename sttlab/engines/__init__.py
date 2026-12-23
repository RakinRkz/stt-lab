"""Engine registry. Add a new engine by writing an adapter and listing it in `make_engine`."""
from __future__ import annotations

from .base import Engine
from .moonshine import VARIANTS as MOONSHINE_VARIANTS, MoonshineEngine
from .whistle import WhistleEngine

# What `bench` runs when --engines is not given: Whistle plus the three Moonshine streaming sizes.
DEFAULT_SPECS = ["whistle", "moonshine:tiny-streaming", "moonshine:small-streaming", "moonshine:medium-streaming"]
ALL_SPECS = ["whistle"] + [f"moonshine:{v}" for v in MOONSHINE_VARIANTS]


def make_engine(spec: str, **kw) -> Engine:
    if spec == "whistle":
        return WhistleEngine(**kw)
    if spec == "moonshine":
        return MoonshineEngine("medium-streaming", **kw)
    if spec.startswith("moonshine:"):
        return MoonshineEngine(spec.split(":", 1)[1], **kw)
    raise ValueError(f"unknown engine {spec!r}; try one of {ALL_SPECS}")


__all__ = ["Engine", "make_engine", "DEFAULT_SPECS", "ALL_SPECS"]
