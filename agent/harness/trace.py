"""Run traces: one JSON file per agent run with every step, so runs can be inspected and scored.

Traces go to ../agent_data/traces (outside the repository, like the chat database), because they hold
the counsellor's case text.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_DIR = Path(os.environ.get("SARP_TRACE_DIR",
                                  Path(__file__).resolve().parents[3] / "agent_data" / "traces"))


@dataclass
class Step:
    index: int
    kind: str                     # "guard" | "llm" | "tool" | "stop"
    detail: dict
    at_s: float                   # seconds since the run started


@dataclass
class Trace:
    model: str
    user_message: str
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    steps: list[Step] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    final_answer: str | None = None
    stop_reason: str | None = None
    tool_calls: int = 0
    tool_errors: int = 0
    format_errors: int = 0
    llm_calls: int = 0
    llm_seconds: float = 0.0
    mode: str | None = None
    guard: dict | None = None       # input guardrail decision: category and who decided
    grounding_blocks: int = 0       # tool calls blocked because an argument was not from the counsellor
    output_ungrounded: int = 0      # figures in the first answer that no tool result supported
    narrated_tool_calls: int = 0    # answers that described a tool call instead of making it
    listener: Callable[[str, dict], None] | None = field(default=None, repr=False)   # live view (the website)

    def add(self, kind: str, **detail) -> None:
        self.steps.append(Step(len(self.steps) + 1, kind, detail, round(time.time() - self.started, 3)))
        self.notify(kind, **detail)

    def notify(self, kind: str, **detail) -> None:
        """Tell a live viewer about a step; a viewer that fails never stops the agent."""
        if self.listener is not None:
            try:
                self.listener(kind, detail)
            except Exception:
                pass

    @property
    def tools_used(self) -> list[str]:
        return [s.detail["name"] for s in self.steps if s.kind == "tool"]

    def summary(self) -> dict:
        return {"run_id": self.run_id, "model": self.model, "mode": self.mode, "stop_reason": self.stop_reason,
                "llm_calls": self.llm_calls, "tool_calls": self.tool_calls, "tool_errors": self.tool_errors,
                "format_errors": self.format_errors, "tools_used": self.tools_used, "guard": self.guard,
                "grounding_blocks": self.grounding_blocks, "output_ungrounded": self.output_ungrounded,
                "narrated_tool_calls": self.narrated_tool_calls,
                "llm_seconds": round(self.llm_seconds, 2), "total_seconds": round(time.time() - self.started, 2)}

    def save(self, directory: Path | None = None) -> Path:
        directory = Path(directory or DEFAULT_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        data = {**self.summary(), "user_message": self.user_message, "final_answer": self.final_answer,
                "steps": [asdict(s) for s in self.steps]}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return path
