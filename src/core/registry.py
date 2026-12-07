"""Method-agnostic registry for plugging in new CFD models and experiment methods."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Lightweight named registry enabling clean extension with new CFD methods/models."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        normalized = key.lower().strip()

        def decorator(obj: T) -> T:
            if normalized in self._items:
                raise KeyError(
                    f"Duplicate registration for {normalized!r} in {self.name} registry."
                )
            self._items[normalized] = obj
            return obj

        return decorator

    def get(self, key: str) -> T:
        normalized = key.lower().strip()
        if normalized not in self._items:
            available = ", ".join(sorted(self._items))
            raise KeyError(
                f"Unknown {self.name} {key!r}. Available options: [{available}]."
            )
        return self._items[normalized]

    def list(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, key: str) -> bool:
        return key.lower().strip() in self._items


MODEL_REGISTRY: Registry[Callable[..., Any]] = Registry("model")
METHOD_REGISTRY: Registry[Callable[..., Any]] = Registry("method")
