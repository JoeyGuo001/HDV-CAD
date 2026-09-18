"""Standard-library clients for DeepSeek and Qwen compatible endpoints."""
from __future__ import annotations
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from .config import QwenConfig
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"

def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request failed: {exc}") from exc



def call_deepseek(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    model: str = DEFAULT_DEEPSEEK_MODEL,
    timeout: int = 180,
    max_tokens: int | None = 8192,
    temperature: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    return post_json(
        _deepseek_url(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload=payload,
        timeout=timeout,
    )



def deepseek_message(raw: dict[str, Any]) -> dict[str, Any]:
    choices = raw.get("choices")
    if isinstance(choices, list) and choices and choices[0].get("finish_reason") == "length":
        raise RuntimeError("DeepSeek response was truncated. Increase deepseek_max_tokens or use null.")
    try:
        return raw["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected DeepSeek response shape: {raw}") from exc

class QwenAPIClient:
    def __init__(self, config: QwenConfig):
        self.config = config

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> tuple[dict[str, Any], str]:
        if not self.config.api_key:
            raise RuntimeError("Missing DASHSCOPE_API_KEY or QWEN_API_KEY.")

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        # 一些 Coder/VL 模型尚不支持 response_format，因此默认关闭并在本地严格解析。
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        raw = post_json(
            self._chat_completions_url(),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout=self.config.timeout,
        )
        return raw, _response_text(raw)

    def _chat_completions_url(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"



def image_content(path: Path) -> dict[str, Any]:
    mime_type = mimetypes.guess_type(str(path))[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
    }



def _response_text(raw: dict[str, Any]) -> str:
    try:
        content = raw["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Qwen response shape: {raw}") from exc
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                texts.append(str(item["text"]))
        return "\n".join(texts).strip()
    return str(content).strip()


def _deepseek_url() -> str:
    base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"
