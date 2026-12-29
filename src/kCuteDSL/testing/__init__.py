from __future__ import annotations

from kCuteDSL.testing.differential import (
    assert_graph_capture_matches_eager,
    assert_kernel_matches_ref,
)
from kCuteDSL.testing.stateful import SmemPipelineStateMachine
from kCuteDSL.testing.strategies import (
    aligned_and_tail_sizes,
    cute_shapes,
    pipeline_stage_counts,
    power_of_two,
    tile_configs,
)
from kCuteDSL.testing.symbolic import CrossHairResult, run_crosshair, symbolic_verified

__all__ = [
    "CrossHairResult",
    "SmemPipelineStateMachine",
    "aligned_and_tail_sizes",
    "assert_graph_capture_matches_eager",
    "assert_kernel_matches_ref",
    "cute_shapes",
    "pipeline_stage_counts",
    "power_of_two",
    "run_crosshair",
    "symbolic_verified",
    "tile_configs",
]
