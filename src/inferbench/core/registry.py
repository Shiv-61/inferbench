"""Component registry for backends, reporters, and extensions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from inferbench.core.exceptions import RegistryError

T = TypeVar("T")


class Registry(Generic[T]):
    """Generic named registry supporting lazy factory registration."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, Callable[..., T]] = {}

    def register(
        self, name: str, factory: Callable[..., T] | None = None, *, overwrite: bool = False
    ) -> Callable[..., Any]:
        """Register a factory function or class under a normalized name."""
        key = name.strip().lower()
        if not key:
            raise RegistryError(f"{self.kind} name must be a non-empty string")

        def _decorator(target: Callable[..., T]) -> Callable[..., T]:
            if key in self._entries and not overwrite:
                raise RegistryError(f"{self.kind} '{key}' is already registered")
            self._entries[key] = target
            return target

        if factory is not None:
            return _decorator(factory)
        return _decorator

    def get(self, name: str) -> Callable[..., T]:
        """Retrieve a registered factory by name."""
        key = name.strip().lower()
        if key not in self._entries:
            available = ", ".join(sorted(self._entries)) or "<none>"
            raise RegistryError(
                f"Unknown {self.kind} '{name}'. Available {self.kind}s: {available}"
            )
        return self._entries[key]

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        """Instantiate a registered component."""
        factory = self.get(name)
        return factory(*args, **kwargs)

    def list(self) -> list[str]:
        """Return sorted names of registered entries."""
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._entries


# Built-in registries; populated lazily by backend/reporting modules.
BACKEND_REGISTRY: Registry[object] = Registry("backend")
REPORTER_REGISTRY: Registry[object] = Registry("reporter")
