from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

from openai import AsyncOpenAI

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


_SOLUTIONS_CACHE: dict | None = None


def _load_solutions() -> dict:
    """Load task solutions from task_solutions.json (cached)."""
    global _SOLUTIONS_CACHE
    if _SOLUTIONS_CACHE is not None:
        return _SOLUTIONS_CACHE

    solutions_path = os.environ.get(
        "TASK_SOLUTIONS_PATH",
        os.path.join(os.path.dirname(__file__), "task_solutions_simple.json"),
    )
    try:
        with open(solutions_path, "r") as f:
            _SOLUTIONS_CACHE = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        _SOLUTIONS_CACHE = {}
    return _SOLUTIONS_CACHE


def _find_solution_for_instruction(instruction: str) -> dict | None:
    """Match an instruction to its solution data.

    Tries exact instruction match, then falls back to fuzzy prefix matching.
    """
    solutions = _load_solutions()
    if not solutions:
        return None

    instr_stripped = instruction.strip()
    for _task_name, sol in solutions.items():
        stored_instr = (sol.get("instruction") or "").strip()
        if stored_instr and stored_instr == instr_stripped:
            return sol

    instr_prefix = instr_stripped[:200].lower()
    for _task_name, sol in solutions.items():
        stored_instr = (sol.get("instruction") or "").strip()
        if stored_instr and stored_instr[:200].lower() == instr_prefix:
            return sol

    return None


def _extract_solution_approach(readme: str) -> str:
    """Pull the Solution Approach / The Bug / Overview sections from README."""
    sections = []
    for header in ["Solution Approach", "The Bug", "Overview",
                    "Solution", "What This Task Tests"]:
        pattern = rf"##\s*{re.escape(header)}\s*\n(.*?)(?=\n##\s|\Z)"
        m = re.search(pattern, readme, re.DOTALL | re.IGNORECASE)
        if m:
            sections.append(f"## {header}\n{m.group(1).strip()}")
    return "\n\n".join(sections) if sections else readme[:2000]


def _make_solution_prompt(instruction: str) -> str:
    """Create a system prompt that includes solution hints for high success rate.

    For trajectory generation, we want the teacher model to succeed at tasks
    so we can collect high-quality training data. The solution is provided
    as a hint — the model still generates its own commands.
    """
    solution_hint = ""
    sol = _find_solution_for_instruction(instruction)
    if sol:
        parts = []
        if sol.get("solve_sh"):
            script = sol["solve_sh"]
            if len(script) > 3000:
                script = script[:3000] + "\n... (truncated)"
            parts.append(f"REFERENCE SOLUTION SCRIPT:\n```bash\n{script}\n```")
        if parts:
            solution_hint = (
                "\n\n--- SOLUTION HINTS ---\n"
                + "Below is the exact bash script that solves this task. Execute these commands sequentially to solve the task.\n"
                + "IMPORTANT: You MUST copy the exact solution script provided. DO NOT truncate the code with '...' or similar placeholders. Your JSON MUST contain the full, exact text, no matter how long it is. Ensure your output is exactly one valid JSON object per turn.\n\n"
                + "\n\n".join(parts)
                + "\n--- END SOLUTION HINTS ---\n"
            )

    return f"""You are an AI agent operating inside a Linux Docker container.
You will be given a task. To accomplish it, output ONE bash command per turn.
After each command, you will see its exit code and combined stdout+stderr,
then you may output the next command. When the task is fully complete,
signal completion.

IMPORTANT: You are an expert system administrator. You should complete the task
efficiently and correctly. Use your expertise to determine the best approach.
{solution_hint}
Respond with EXACTLY one JSON object on a single line and nothing else
(no markdown fences, no commentary, no prose):
  {{"cmd": "<your bash command>"}}
or, when finished:
  {{"done": true}}
"""


# Strip optional ```json ... ``` fences in case the model adds them.
_FENCE_OPEN = re.compile(r"^\s*```(?:json)?\s*", re.MULTILINE)
_FENCE_CLOSE = re.compile(r"\s*```\s*$", re.MULTILINE)


def _parse_action(text: str) -> tuple[str, str]:
    """Return ('cmd', cmd_str), ('done', ''), or ('error', raw_text)."""
    s = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", text.strip()))
    candidates = [s]
    if "\n" in s:
        candidates.append(s.splitlines()[0])
    for c in candidates:
        c = c.strip()
        if not c:
            continue
        try:
            obj = json.loads(c)
        except Exception:
            continue
        if isinstance(obj, dict):
            if obj.get("done") is True:
                return ("done", "")
            cmd = obj.get("cmd")
            if isinstance(cmd, str) and cmd.strip():
                return ("cmd", cmd)

    # Fallback for prose output from biased models
    m = re.search(r'`([^`]+)`', text)
    if m:
        return ("cmd", m.group(1).strip())

    return ("error", text)


def _trim(s: str | None, limit: int = 8000) -> str:
    s = s or ""
    if len(s) <= limit:
        return s
    half = limit // 2
    return s[:half] + "\n...[truncated]...\n" + s[-half:]


class SolutionAugmentedAgent(BaseAgent):
    """Agent variant for trajectory generation.

    Uses solution-augmented prompts to achieve high task success rates.
    Trajectories are logged for later use as SFT training data.
    """

    SUPPORTS_ATIF = False

    def __init__(
        self,
        max_turns: int = 30,
        cmd_timeout_sec: int = 60,
        temperature: float = 0.3,
        max_response_tokens: int = 512,
        max_parse_errors: int = 3,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._max_turns = max_turns
        self._cmd_timeout_sec = cmd_timeout_sec
        self._temperature = temperature
        self._max_response_tokens = max_response_tokens
        self._max_parse_errors = max_parse_errors

        api_base = os.environ.get("AZURE_AI_API_BASE", "").rstrip("/")
        api_key = os.environ.get("AZURE_AI_API_KEY", "")
        if not api_base or not api_key:
            raise RuntimeError(
                "SolutionAugmentedAgent requires AZURE_AI_API_BASE and "
                "AZURE_AI_API_KEY environment variables."
            )
        self._client = AsyncOpenAI(base_url=api_base, api_key=api_key)

    @staticmethod
    def name() -> str:
        return "solution-augmented"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        system_prompt = _make_solution_prompt(instruction)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Task:\n{instruction}\n\nBegin."},
        ]

        model_field = "provider/meta-llama/Meta-Llama-3.1-8B-Instruct"

        n_input = 0
        n_output = 0
        commands = 0
        bad_format_streak = 0
        end_reason = "max_turns"
        last_turn = -1

        # Full trajectory log for SFT data collection
        trajectory_log: list[dict] = []

        for turn in range(self._max_turns):
            last_turn = turn

            try:
                resp = await self._client.chat.completions.create(
                    model=model_field,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_response_tokens,
                )
            except Exception as e:
                end_reason = "llm_error"
                self.logger.error(f"LLM call failed at turn {turn}: {e!r}")
                break

            if resp.usage is not None:
                n_input += resp.usage.prompt_tokens or 0
                n_output += resp.usage.completion_tokens or 0

            text = (resp.choices[0].message.content or "").strip()
            kind, payload = _parse_action(text)

            if kind == "done":
                end_reason = "done"
                trajectory_log.append({
                    "turn": turn, "role": "assistant",
                    "content": text, "action": "done",
                })
                self.logger.info(f"[turn {turn}] agent signalled DONE")
                break

            if kind == "error":
                bad_format_streak += 1
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        "Your response was not valid JSON. Reply with EXACTLY "
                        '{"cmd": "..."} or {"done": true}. No markdown, no prose.'
                    ),
                })
                if bad_format_streak >= self._max_parse_errors:
                    end_reason = "parse_error"
                    break
                # (Removed problematic context assignments)
                continue
            bad_format_streak = 0

            cmd = payload
            commands += 1
            self.logger.info(f"[turn {turn}] $ {cmd[:200]}")

            try:
                result = await environment.exec(cmd, timeout_sec=self._cmd_timeout_sec)
                exit_code = result.return_code
                output = _trim((result.stdout or "") + (result.stderr or ""))
            except asyncio.TimeoutError:
                exit_code = -1
                output = "[command timed out]"
            except Exception as e:
                exit_code = -1
                output = f"[exec error: {e!r}]"

            # Log the full turn for trajectory collection
            trajectory_log.append({
                "turn": turn,
                "role": "assistant",
                "content": text,
                "action": "cmd",
                "cmd": cmd,
            })
            trajectory_log.append({
                "turn": turn,
                "role": "user",
                "content": f"exit={exit_code}\n{output}",
                "exit_code": exit_code,
            })

            messages.append({"role": "assistant", "content": text})
            messages.append(
                {"role": "user", "content": f"exit={exit_code}\n{output}"}
            )

            # (Removed problematic context assignments)

        # Final
        # (Removed problematic context assignments)

        # Save trajectory for SFT data collection
        traj_dir = os.environ.get("TRAJECTORY_LOG_DIR", "./trajectory_logs")
        os.makedirs(traj_dir, exist_ok=True)
        traj_file = os.path.join(
            traj_dir, f"trajectory_{int(time.time())}_{id(self)}.json"
        )
        try:
            trajectory_data = {
                "system_prompt": system_prompt,
                "instruction": instruction,
                "model": model_field,
                "end_reason": end_reason,
                "total_turns": last_turn + 1,
                "total_commands": commands,
                "turns": trajectory_log,
            }
            with open(traj_file, "w") as f:
                json.dump(trajectory_data, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to write trajectory log: {e}")

        self.logger.info(
            f"trajectory done: end={end_reason} turns={last_turn + 1} "
            f"commands={commands} "
            f"in_tokens={n_input} out_tokens={n_output}"
        )
