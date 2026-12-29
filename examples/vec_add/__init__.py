"""Golden kCuteDSL OOP example: vectorized 1D elementwise addition."""

from __future__ import annotations

from examples.vec_add.kernel import VecAddKernel
from examples.vec_add.model import VecAddIndexModel
from examples.vec_add.spec import VecAddSpec

__all__ = ["VecAddIndexModel", "VecAddKernel", "VecAddSpec"]
