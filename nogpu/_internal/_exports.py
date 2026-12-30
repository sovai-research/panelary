"""Lazy re-exports for packages that install Polars accessors or top-level verbs."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any


def deferred_exports(
    namespace: dict[str, Any],
    sources: dict[str, tuple[str, ...]],
    *,
    default_module: str | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build PEP 562 hooks without importing the numerical implementations."""
    package = namespace["__name__"]
    modules = {name: module for module, names in sources.items() for name in names}
    # Large catalogues already enumerate their public functions in __all__.
    if default_module is not None:
        for name in namespace["__all__"]:
            if name not in namespace:
                modules.setdefault(name, default_module)

    def resolve(name: str) -> Any:
        if name not in modules:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(f"{package}.{modules[name]}"), name)
        namespace[name] = value
        return value

    def names() -> list[str]:
        return sorted(namespace.keys() | modules.keys())

    return resolve, names
