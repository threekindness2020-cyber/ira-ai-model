"""Tools, and the envelope every tool must return.

The rule from the harness literature that this file enforces: **the model decides, the harness
acts.** A tool call is a proposal until this layer validates it, and the result is a typed
envelope rather than prose — because an agent that has to infer "did that work, and is it worth
retrying?" from a paragraph of text turns a rate limit into a reasoning problem.

So every result carries four machine-readable fields: `ok`, `data`, `error`, `retryable`. A tool
that cannot say whether its failure is retryable is a tool the loop has to guess about.

Two refusals, both deliberate:
  * an unknown tool name is rejected, not silently skipped;
  * a missing required argument is rejected before the call, not after.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolResult:
    ok: bool
    data: object = None
    error: str = ""
    retryable: bool = False
    meta: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return f"ok={self.ok} error={self.error!r} retryable={self.retryable}"


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., ToolResult]
    requires: tuple = ()          # argument names that must be present
    side_effects: bool = False    # True means the harness must ask before calling

    def call(self, **kwargs) -> ToolResult:
        missing = [r for r in self.requires if kwargs.get(r) in (None, "")]
        if missing:
            return ToolResult(False, error=f"missing argument(s): {', '.join(missing)}",
                              retryable=False, meta={"rejected_by": "harness"})
        try:
            res = self.fn(**kwargs)
        except Exception as e:                     # a tool must never crash the loop
            return ToolResult(False, error=f"{type(e).__name__}: {e}", retryable=True,
                              meta={"raised": True})
        if not isinstance(res, ToolResult):
            return ToolResult(False, error="tool returned a non-envelope result", retryable=False,
                              meta={"rejected_by": "harness"})
        return res


class ToolRegistry:
    """A small, named surface. Every entry is a contract the model can reason over."""

    def __init__(self):
        self.tools: dict[str, Tool] = {}
        self.calls: list[dict] = []

    def add(self, tool: Tool) -> "ToolRegistry":
        if not isinstance(tool, Tool):
            raise TypeError("registry entries must be Tool instances")
        if (not isinstance(tool.name, str) or not tool.name.strip()
                or tool.name != tool.name.strip() or not isinstance(tool.description, str)
                or not tool.description.strip()):
            raise ValueError("a tool needs a name and a description: the description IS the contract")
        if not callable(tool.fn):
            raise TypeError(f"tool {tool.name!r} must have a callable implementation")
        if tool.name in self.tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        if not isinstance(tool.requires, tuple) or any(
            not isinstance(name, str) or not name for name in tool.requires
        ):
            raise ValueError("tool requirements must be a tuple of non-empty argument names")
        self.tools[tool.name] = tool
        return self

    def get(self, name: str):
        return self.tools.get(name)

    def call(self, name: str, **kwargs) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            res = ToolResult(False, error=f"unknown tool: {name}", retryable=False,
                             meta={"rejected_by": "harness"})
        else:
            res = tool.call(**kwargs)
        self.calls.append({"tool": name, "args": sorted(kwargs), "ok": res.ok,
                           "error": res.error, "retryable": res.retryable})
        return res

    def catalogue(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())
