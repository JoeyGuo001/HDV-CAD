"""Atomic artifact I/O and response extraction."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path
from typing import Any

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")



def read_json(path: Path) -> dict[str, Any]:
    return json.loads(read_text(path))



def strip_markdown_fence(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:python|py|json|text)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text



def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = strip_markdown_fence(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise



def extract_ssr_code(text: str) -> str:
    text = strip_markdown_fence(text)
    marker = "# The total CAD command summary are defined as following code:"
    marker_at = text.find(marker)
    if marker_at >= 0:
        text = text[marker_at + len(marker) :]

    sketch_at = re.search(r"\bsk\d+\s*=\s*Sketch\s*\(", text)
    if sketch_at:
        text = text[sketch_at.start() :]

    end_at = re.search(r"#\s*End of code", text, flags=re.IGNORECASE)
    if end_at:
        text = text[: end_at.end()]

    code = text.strip()
    if "# End of code" not in code:
        code += "\n# End of code"
    if not re.search(r"\bsk\d+\s*=\s*Sketch\s*\(", code):
        raise ValueError("Could not find SSR code beginning with `skN = Sketch(...)`.")
    return code.rstrip() + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
