"""Executor-owned plugin bootstrap over the marie plugin daemon."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.plugins.embedded import EmbeddedPlugins

__all__ = ["EmbeddedPlugins"]


def __getattr__(name: str) -> type["EmbeddedPlugins"]:
    if name == "EmbeddedPlugins":
        from marie.plugins.embedded import EmbeddedPlugins

        return EmbeddedPlugins
    raise AttributeError(name)
