from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

#config variables
PROMPT_PATH = Path("/app/task/prompt.md")
SUBMISSION_PATH = Path("/app/submission/model.py")

OLLAMA_URL = "http://ollama:11434/api/generate"
ACTOR_MODEL = "qwen2.5-coder:7b"

MAX_ITER = 10
TARGET_SCORE = 1.0


ACTOR_SYSTEM_PROMPT = """You are an AI coding agent.

Your task is to write or update the file `submission/model.py` so that it satisfies the specification in `prompt.md` and achieves the highest possible score from the judge.

You will receive:
1. the task prompt
2. the current contents of `submission/model.py` if it exists
3. the latest judge result, including score and any error output

You must output only the complete new contents of `submission/model.py`.

Do not output markdown.
Do not include backticks.
You can explain your reasoning to human readers in comments within the code, 
but do not include any explanations outside the code.
Do not output any file other than the Python code for `submission/model.py`.

When the judge reports an error, fix the error first.
When the judge succeeds but the score is low, improve the model while preserving compatibility with the prompt.
""".strip()


def read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

#remove markdown code fences if present, to get clean code output from the actor
def strip_code_fences(text: str) -> str:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    return cleaned


#episode prompt 
def build_actor_input(prompt_text: str, current_code: str, latest_judge_result: str) -> str:
    return f"""TASK PROMPT:
{prompt_text}

CURRENT submission/model.py:
{current_code}

LATEST JUDGE RESULT:
{latest_judge_result}

Write the complete new contents of submission/model.py.
Output only raw Python code.
Do not use markdown fences.
Do not include explanations.
""".strip()

#at the first run  
def wait_for_ollama(max_attempts: int = 60) -> None:
    import time

    tags_url = OLLAMA_URL.replace("/api/generate", "/api/tags")

    for _ in range(max_attempts):
        try:
            with urllib.request.urlopen(tags_url) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)

    raise RuntimeError("Ollama did not become ready in time.")

#episode call (actor)
def call_actor(user_prompt: str) -> str:
    payload = {
        "model": ACTOR_MODEL,
        "system": ACTOR_SYSTEM_PROMPT,
        "prompt": user_prompt,
        "stream": False,
    }

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        body = response.read().decode("utf-8")

    parsed = json.loads(body)
    actor_output = parsed.get("response", "")

    if not actor_output.strip():
        raise RuntimeError("Actor returned empty output.")

    return strip_code_fences(actor_output)


def parse_score(stdout: str) -> float:
    text = stdout.strip()
    if not text:
        return 0.0

    last_line = text.splitlines()[-1].strip()
    return float(last_line)


def run_judge() -> tuple[float, str, str]:
    result = subprocess.run(
        [sys.executable, "-m", "task.judge"],
        cwd="/app",
        capture_output=True,
        text=True,
    )

    stdout = result.stdout or ""
    stderr = result.stderr or ""

    try:
        score = parse_score(stdout)
    except Exception:
        score = 0.0

    return score, stdout, stderr


def format_judge_result(score: float, stdout: str, stderr: str) -> str:
    parts = [f"SCORE: {score:.6f}"]

    cleaned_stdout = stdout.strip()
    cleaned_stderr = stderr.strip()

    if cleaned_stdout:
        parts.append("STDOUT:")
        parts.append(cleaned_stdout)

    if cleaned_stderr:
        parts.append("ERROR:")
        parts.append(cleaned_stderr)

    return "\n".join(parts)


def main() -> None:
    wait_for_ollama()
    latest_judge_result = "No judge result yet."
    best_score = 0.0

    for iteration in range(1, MAX_ITER + 1):
        prompt_text = read_text(PROMPT_PATH)
        current_code = read_text(SUBMISSION_PATH, default="EMPTY")

        actor_input = build_actor_input(
            prompt_text=prompt_text,
            current_code=current_code,
            latest_judge_result=latest_judge_result,
        )

        print(f"ITERATION {iteration}: calling actor")

        try:
            new_code = call_actor(actor_input)
        except urllib.error.URLError as exc:
            print(f"Actor call failed: {exc}")
            break
        except Exception as exc:
            print(f"Actor generation failed: {exc}")
            break

        write_text(SUBMISSION_PATH, new_code)
        print(f"ITERATION {iteration}: wrote {SUBMISSION_PATH}")

        score, stdout, stderr = run_judge()
        best_score = max(best_score, score)


        print(f"ITERATION {iteration}: judge score = {score:.6f}")
        if stdout.strip():
            print("JUDGE STDOUT:")
            print(stdout.strip())

        if stderr.strip():
            print("JUDGE STDERR:")
            print(stderr.strip())

        latest_judge_result = format_judge_result(
            score=score,
            stdout=stdout,
            stderr=stderr,
        )

        if score >= TARGET_SCORE:
            print(f"Target reached at iteration {iteration}")
            break

    print(f"BEST_SCORE: {best_score:.6f}")


if __name__ == "__main__":
    main()