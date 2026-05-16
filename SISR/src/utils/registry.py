from __future__ import annotations


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, object] = {}

    def register(self, name: str, value: object) -> None:
        if name in self._items:
            raise KeyError(f"{name} is already registered")
        self._items[name] = value

    def get(self, name: str) -> object:
        if name not in self._items:
            raise KeyError(f"{name} is not registered")
        return self._items[name]

    def keys(self) -> list[str]:
        return sorted(self._items)

