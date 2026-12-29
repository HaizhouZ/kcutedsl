"""Design by Contract (DbC) host-layer facade powered by ``icontract`` and ``beartype``.

Provides unified behavioral & runtime-type contracts for pure-Python host layers
(``Protocol``/``ABC`` high-level interfaces, ``KernelSpec``, ``IndexModel``,
``KernelWorkspace`` host methods):
- ``require`` / ``ensure`` / ``invariant`` / ``snapshot`` (``icontract``):
  Executable preconditions, postconditions, and inherited class invariants (LSP),
  natively verified with Z3 via CrossHair (``--analysis_kind=asserts,icontract``).
- ``host_contract`` / ``beartype``:
  O(1) runtime PEP 484 type enforcement on host boundaries.
- ``ContractBase``:
  Combines ``icontract.DBC`` with ``ABC`` so invariants and pre/postconditions
  declared on abstract base interfaces automatically propagate to all subclasses.

IMPORTANT (enforced statically by ``KC303``):
NEVER decorate ``@cute.kernel`` or ``@cute.jit`` device functions with
``@host_contract``, ``@beartype``, or ``@icontract.*`` — CuTe DSL's MLIR AST
tracer must inspect unwrapped kernel functions directly with zero host overhead.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from beartype import beartype
from beartype.roar import BeartypeException
from icontract import DBC, ViolationError, ensure, invariant, require, snapshot


class ContractBase(DBC):
    """Abstract base class with inherited Design-by-Contract invariants (``icontract.DBC``).

    Any ``@invariant``, ``@require``, or ``@ensure`` declared on a ``ContractBase``
    subclass is automatically inherited and enforced on every concrete subclass
    (Liskov Substitution Principle).
    """

    def __init__(self) -> None:
        pass


def host_contract[F: Callable[..., Any]](fn: F) -> F:
    """Apply O(1) runtime type enforcement (``beartype``) to a host-side callable.

    Compose directly with ``@require`` / ``@ensure`` on host interfaces, workspaces,
    and AOT dispatchers. Statically forbidden on ``@cute.kernel`` / ``@cute.jit``
    by ``KC303``.
    """
    return beartype(fn)  # type: ignore[return-value]


def dbc_class[C: type[Any]](cls: C) -> C:
    """Apply ``beartype`` runtime type checking to all public host methods of ``cls``.

    Skips dunder methods and any method already decorated with CuTe DSL markers.
    """
    for name, attr in list(vars(cls).items()):
        if name.startswith("_"):
            continue
        if callable(attr) and not hasattr(attr, "_dsl_object"):
            setattr(cls, name, beartype(attr))
    return cls


__all__ = [
    "BeartypeException",
    "ContractBase",
    "ViolationError",
    "beartype",
    "dbc_class",
    "ensure",
    "host_contract",
    "invariant",
    "require",
    "snapshot",
]
