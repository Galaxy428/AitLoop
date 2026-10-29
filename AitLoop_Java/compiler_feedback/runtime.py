from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence

def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)

def atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    os.replace(temporary, path)

def strip_code_fences(text: str) -> str:
    value = str(text or "").strip()
    fence = re.search(r"```(?:java)?\s*(.*?)```", value, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return value.replace("```java", "").replace("```", "").strip()

class FeedbackLLMClient:
    """Small OpenAI-compatible client with retry and environment-only secrets."""

    def __init__(
        self,
        model: str,
        base_url: str,
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        disable_thinking: bool = False,
    ) -> None:
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Environment variable LLM_API_KEY must contain the model API key")
        try:
            from openai import OpenAI
        except ImportError:  # pragma: no cover - depends on server environment
            OpenAI = None  # type: ignore[assignment,misc]
        self.client = OpenAI(api_key=api_key, base_url=base_url) if OpenAI else None
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.disable_thinking = disable_thinking

    def _stdlib_complete(self, messages: List[Dict[str, str]]) -> str:
        """Call an OpenAI-compatible endpoint without third-party packages."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code} from model endpoint: {body}") from exc
        parsed = json.loads(body)
        content = parsed["choices"][0]["message"]["content"]
        return str(content or "").strip()

    def complete(self, prompt: str, system_prompt: str) -> str:
        last_error: Optional[Exception] = None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        for attempt in range(1, self.max_retries + 1):
            try:
                extra_body: Dict[str, Any] = {}
                if self.reasoning_effort:
                    extra_body["reasoning_effort"] = self.reasoning_effort
                if self.disable_thinking:
                    extra_body["thinking"] = {"type": "disabled"}
                if self.client is None:
                    content = self._stdlib_complete(messages)
                else:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.temperature,
                        timeout=self.timeout,
                        **(  # type: ignore[arg-type]
                            {"max_tokens": self.max_tokens}
                            if self.max_tokens is not None
                            else {}
                        ),
                        **(  # type: ignore[arg-type]
                            {"extra_body": extra_body} if extra_body else {}
                        ),
                    )
                    content = str(response.choices[0].message.content or "").strip()
                if not content:
                    raise RuntimeError("empty model response")
                return content
            except Exception as exc:  # pragma: no cover - external endpoint
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
        raise RuntimeError(f"Feedback model call failed after {self.max_retries} attempts: {last_error}")

def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def records(path):
    text = Path(path).read_text(encoding="utf-8")
    value = json.loads(text) if text.lstrip().startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ValueError(f"Expected a record list: {path}")
    ids = [x.get("instance_id") for x in value]
    if any(not isinstance(x, str) or not re.fullmatch(r"[\w.-]+", x) for x in ids):
        raise ValueError(f"Invalid instance IDs: {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate instance IDs: {path}")
    return value

def environment_name(instance):
    name = instance["repo"].replace("/", "__") + "__" + str(instance["version"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Invalid environment name: {name}")
    return name

def load_template(instance, source_root):
    """Rebuild the evaluation module in isolation, without running any tests."""
    path = PurePosixPath(instance["file_path"])
    if path.is_absolute() or ".." in path.parts or "\\" in str(path):
        raise ValueError("Target path must be repository-relative")
    commit = instance.get("base_commit", "")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("An exact base_commit is required for the target template")
    repo = Path(source_root) / environment_name(instance)
    subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"], cwd=repo,
                   capture_output=True, timeout=60, check=True)
    result = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo,
                            capture_output=True, timeout=60)
    if not instance.get("patch", "").strip():
        raise ValueError("The instance patch is required to rebuild the evaluation template")
    # Git applies only the selected module; test patches and other project files
    # are never materialized. The reference target is removed before model input.
    with tempfile.TemporaryDirectory(prefix="compile-template-") as work:
        target = Path(work) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if result.returncode == 0:
            target.write_bytes(result.stdout)
        subprocess.run(["git", "apply", "--whitespace=nowarn", "--include=" + str(path), "-"],
                       cwd=work, input=instance["patch"], text=True,
                       capture_output=True, timeout=60, check=True)
        return target.read_text(encoding="utf-8")
