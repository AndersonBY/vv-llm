"""Resolve public re-exports without importing unrelated SDKs."""

from importlib import import_module
from sys import modules
from collections.abc import Callable


def lazy_exports(module: str, exports: dict[str, str], submodules: tuple[str, ...] = ()) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    namespace = vars(modules[module])
    package = modules[module].__package__

    def resolve(name: str) -> object:
        if name in submodules:
            return import_module(f".{name}", package)
        if name not in exports:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        value = vars(import_module(exports[name], package))[name]
        namespace[name] = value
        return value

    def names() -> list[str]:
        return sorted(namespace.keys() | exports.keys() | set(submodules))

    return resolve, names
