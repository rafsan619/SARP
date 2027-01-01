"""Hermes Agent (Nous Research), through its own Python class, as `hermes -z` uses it.

Off: memory, context files, self-review, and every built-in toolset (shell, files, browser, web...). Only the SARP
tool server is enabled. Its settings live in a throw-away HERMES_HOME.
"""
import contextlib
import logging
import os
import sys
import tempfile
from pathlib import Path

from worker import MAX_CALLS, MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve

HOME = Path(tempfile.mkdtemp(prefix="hermes-home-"))
os.environ["HERMES_HOME"] = str(HOME)
(HOME / "config.yaml").write_text(f"""
model:
  provider: custom
  default: "{MODEL}"
  base_url: "{MODEL_URL}/v1"
  api_key: local
  context_length: 65536
mcp_servers:
  sarp:
    url: "{TOOLS_URL}"
    tools:
      resources: false
      prompts: false
tools:
  tool_search:
    enabled: "off"
memory:
  memory_enabled: false
  user_profile_enabled: false
""", encoding="utf-8")
sys.path.insert(0, str(Path(os.environ["BENCH_ENVS"]) / "hermes_src"))

from hermes_cli.mcp_startup import ensure_mcp_discovery_before_agent_build  # noqa: E402
from run_agent import AIAgent  # noqa: E402

ensure_mcp_discovery_before_agent_build(logger=logging.getLogger("bench"), timeout=60, single_query=True)


def run(message: str) -> str:
    with contextlib.redirect_stdout(sys.stderr):        # its progress lines must not mix with our replies
        agent = AIAgent(base_url=f"{MODEL_URL}/v1", api_key="local", provider="custom", model=MODEL, platform="cli",
                        enabled_toolsets=["sarp"], quiet_mode=True, max_iterations=MAX_CALLS,
                        ephemeral_system_prompt=SYSTEM, skip_memory=True, skip_context_files=True,
                        skip_background_review=True)
        agent.suppress_status_output = True
        return agent.run_conversation(message).get("final_response") or ""


serve(run)
