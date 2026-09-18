"""Internal execution and fusion result; verifier protocols live in verifiers.py."""
from dataclasses import asdict, dataclass, field
from typing import Any

@dataclass
class VerifierVerdict:
    is_correct: bool
    error_type: str | None = None
    severity: str = "none"
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    correction_prompt: str = ""
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
