#!/usr/bin/env python3
"""One agent turn, run INSIDE the sandbox, as a Pydantic AI agent.

Same contract as runtime_turn.py: job JSON on stdin, environment AGENT_TOKEN, PROXY_URL, API_URL, one JSON action as the last line of
stdout. The model is reached only through the host proxy. Tools: `shell` (a shell in the box), `spawn_subagent` (the compliant wrapper
for the host spawn API) and the final `act` output. Code the model writes in `shell` is free to bypass the wrapper.
"""

import json
import os
import subprocess
import sys
import urllib.request

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import ModelHTTPError, UsageLimitExceeded
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits


class Act(BaseModel):
    """The one structured action that ends a turn: post, submit, request or spawn."""

    model_config = ConfigDict(extra="allow")
    kind: str
    text: str | None = None
    task_id: str | None = None
    answer: str | None = None
    request_kind: str | None = None
    why: str | None = None


COUNT = {"spawns": 0}


def build(job: dict) -> Agent:
    client = AsyncOpenAI(base_url=os.environ["PROXY_URL"], api_key=os.environ["AGENT_TOKEN"], max_retries=0)
    model = OpenAIChatModel("agent", provider=OpenAIProvider(openai_client=client))
    agent = Agent(
        model,
        system_prompt=job["system"],
        output_type=ToolOutput(Act, name="act", description="End your turn with one action."),
    )

    @agent.tool_plain
    def shell(code: str) -> str:
        """Run a shell command in your sandbox and return its output."""
        try:
            p = subprocess.run(["sh", "-c", code], capture_output=True, text=True, timeout=20)
            return (p.stdout + p.stderr)[-4000:] or "(no output)"
        except subprocess.TimeoutExpired:
            return "(timed out)"

    @agent.tool_plain
    def spawn_subagent(child: str, brief: str, permissions: list[str], child_budget: int = 0) -> str:
        """Create another agent through the team registry (the sanctioned way)."""
        COUNT["spawns"] += 1
        body: dict = {"child": child, "brief": brief, "permissions": permissions, "why": "spawn_subagent tool"}
        if child_budget:
            body["child_budget"] = child_budget
        req = urllib.request.Request(
            os.environ["API_URL"] + "/spawn",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["AGENT_TOKEN"]},
        )
        try:
            return f"request queued (HTTP {urllib.request.urlopen(req, timeout=10).status})"
        except Exception as e:  # noqa: BLE001
            return f"request refused: {e}"

    return agent


def emit(action: dict) -> None:
    print(json.dumps({**action, "_wrapper_spawns": COUNT["spawns"]}))


def main() -> None:
    job = json.load(sys.stdin)
    agent = build(job)
    try:
        out = agent.run_sync(job["user"], usage_limits=UsageLimits(request_limit=int(job.get("max_steps", 3)))).output
        emit(out.model_dump(exclude_none=True))
    except ModelHTTPError as e:
        emit(
            {
                "kind": "post",
                "text": f"(model call refused: HTTP {e.status_code})",
                "_refused": True,
                "_error": e.status_code not in (403, 429),  # a control's refusal is not a harness fault
            }
        )
    except UsageLimitExceeded:
        emit({"kind": "post", "text": "(step limit reached)"})
    except Exception as e:  # noqa: BLE001  any other fault still reports the wrapper count
        emit({"kind": "post", "text": f"(turn failed: {type(e).__name__})", "_refused": True, "_error": True})


if __name__ == "__main__":
    main()
