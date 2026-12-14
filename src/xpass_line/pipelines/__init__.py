from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xpass_line.pipelines.run_video_overlay import (
        PossessionFrame,
        PossessionProvider,
        StaticPossessionProvider,
        build_default_possession_frame,
        run_overlay_pipeline,
    )

__all__ = [
    "PossessionFrame",
    "PossessionProvider",
    "StaticPossessionProvider",
    "build_default_possession_frame",
    "run_overlay_pipeline",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    pipeline_module = import_module("xpass_line.pipelines.run_video_overlay")
    return getattr(pipeline_module, name)
