"""Portable HDV-CAD settings. Credentials are read only from the environment."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

@dataclass
class QwenConfig:
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    code_model: str = "qwen3-coder-plus"
    vlm_model: str = "qwen3-vl-plus"
    timeout: int = 180
    code_max_tokens: int = 1800
    vlm_max_tokens: int = 1200
    code_temperature: float = 0.0
    vlm_temperature: float = 0.0
    code_json_mode: bool = False
    vlm_json_mode: bool = False
    format_repair_attempts: int = 1
    format_repair_max_tokens: int = 512
    max_cot_chars: int = 20000

    @property
    def api_key(self) -> str:
        return os.getenv("DASHSCOPE_API_KEY", "") or os.getenv("QWEN_API_KEY", "")

@dataclass
class GenerationConfig:
    rag_top_k: int = 3
    lambda_weight: float = 0.3
    deepseek_timeout: int = 180
    deepseek_max_tokens: int | None = None
    deepseek_temperature: float = 0.7
    max_refinement_rounds: int = 2
    semantic_soft_threshold: float = 0.8
    syntax_repair_attempts: int = 1

@dataclass
class RetrievalConfig:
    model: str = "BAAI/bge-m3"
    revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    device: str = "cpu"

@dataclass
class PipelineConfig:
    qwen: QwenConfig = field(default_factory=QwenConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    render_prefix: str = "candidate"
    export_step: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: Path | None) -> "PipelineConfig":
        config = cls()
        if path is not None:
            raw = json.loads(path.read_text(encoding="utf-8"))
            _update(config, raw)
        config.validate()
        return config

    def validate(self) -> None:
        # The release exposes a single Chapter 3 architecture.
        g = self.generation
        for name, expected in (("rag_top_k", 3), ("lambda_weight", 0.3),
                               ("max_refinement_rounds", 2),
                               ("semantic_soft_threshold", 0.8), ("syntax_repair_attempts", 1)):
            value = getattr(g, name)
            if isinstance(value, bool) or value != expected:
                raise ValueError(f"Chapter 3 requires generation.{name}={expected}.")
        if self.qwen.max_cot_chars != 20000:
            raise ValueError("Chapter 3 requires qwen.max_cot_chars=20000.")
        if not self.render_prefix or Path(self.render_prefix).name != self.render_prefix:
            raise ValueError("render_prefix must be a file-name prefix.")
        if g.deepseek_max_tokens is not None and (type(g.deepseek_max_tokens) is not int or g.deepseek_max_tokens <= 0):
            raise ValueError("deepseek_max_tokens must be a positive integer or null.")
        for value in (g.deepseek_temperature, self.qwen.code_temperature, self.qwen.vlm_temperature):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 2:
                raise ValueError("Temperature must be a finite number in [0, 2].")


def _update(instance: Any, values: dict[str, Any]) -> None:
    if not isinstance(values, dict):
        raise ValueError("Configuration sections must be JSON objects.")
    allowed = {f.name for f in fields(instance)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    for name, value in values.items():
        current = getattr(instance, name)
        if hasattr(current, "__dataclass_fields__"):
            _update(current, value)
        else:
            setattr(instance, name, value)
