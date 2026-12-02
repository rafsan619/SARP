"""Tool registry: each tool has a name, a description the model reads, a JSON schema for its input,
and a Python function. The registry validates the model's arguments before anything runs, so a bad
call becomes a clear error message back to the model, never a crash and never a silent guess."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable

from jsonschema import Draft202012Validator


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                      # JSON schema (object) for the arguments
    fn: Callable[..., dict]               # receives the validated arguments as keyword arguments
    ends_turn: bool = False               # e.g. ask_counsellor: the loop stops and waits for the human

    def __post_init__(self):
        self._validator = Draft202012Validator(self.parameters)

    def validate(self, arguments: dict) -> list[str]:
        problems = []
        for error in sorted(self._validator.iter_errors(arguments), key=lambda e: list(e.path)):
            where = ".".join(str(p) for p in error.path) or "arguments"
            problems.append(f"{where}: {error.message}")
        return problems


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: dict                         # what the model sees (JSON-serialisable)
    error: str | None = None
    duration_s: float = 0.0

    def for_model(self) -> str:
        payload = self.content if self.ok else {"error": self.error, **self.content}
        return json.dumps(payload, ensure_ascii=False, default=str)


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self.tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self.tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def names(self) -> list[str]:
        return list(self.tools)

    # What the model is shown ----------------------------------------------------------
    def native_specs(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}} for t in self.tools.values()]

    def prompt_description(self) -> str:
        return "\n\n".join(f"- {t.name}: {t.description}\n  arguments (JSON schema): {json.dumps(t.parameters)}"
                           for t in self.tools.values())

    # Running a call ----------------------------------------------------------------------
    def run(self, name: str, arguments: dict) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(name, False, {"available_tools": self.names()},
                              error=f"There is no tool called {name!r}.")
        if not isinstance(arguments, dict):
            return ToolResult(name, False, {}, error="Arguments must be a JSON object.")
        # Models often send null for "not given"; treat that as leaving the argument out.
        arguments = {k: v for k, v in arguments.items() if v is not None}
        problems = tool.validate(arguments)
        if problems:
            missing = [p.split("'")[1] for p in problems if "is a required property" in p and "'" in p]
            hint = (f" Missing: {', '.join(missing)}. Ask the counsellor for exactly these, do not guess."
                    if missing else " Fix these values, or ask the counsellor.")
            return ToolResult(name, False, {"problems": problems},
                              error="The arguments are invalid: " + "; ".join(problems) + "." + hint)
        started = time.perf_counter()
        try:
            content = tool.fn(**arguments)
        except ToolInputError as error:   # input that passed the schema but is still wrong (e.g. unknown country)
            return ToolResult(name, False, error.details, error=str(error), duration_s=time.perf_counter() - started)
        except Exception as error:        # a bug in the tool: report it, do not crash the agent
            return ToolResult(name, False, {}, error=f"Tool failed: {type(error).__name__}: {error}",
                              duration_s=time.perf_counter() - started)
        return ToolResult(name, True, content, duration_s=time.perf_counter() - started)


class ToolInputError(ValueError):
    """Raised by a tool when its input is well-formed but cannot be used; the message goes to the model."""

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details
