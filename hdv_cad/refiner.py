"""DeepSeek refinement helpers that follow the original Seek-CAD loop."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .api import (
    DEFAULT_DEEPSEEK_MODEL,
    call_deepseek,
    deepseek_message,
)

from .io import extract_ssr_code
from .prompts import PATTERN_TEMPLATE_Q


ALIGNMENT_HINT = "They are not well aligned."


@dataclass
class RefinementOutput:
    ssr_code: str
    prompt: str
    raw_response: dict[str, Any]
    answer: str
    cot: str


class SeekCADRefiner:
    """Generate the next SSR or repair one non-renderable SSR with template Q.

    The caller owns the state machine: in particular, it limits semantic
    refinement to two rounds and permits at most one syntax repair per candidate.
    This adapter performs exactly one DeepSeek call for either public method.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout: int = 180,
        max_tokens: int | None = 8192,
        temperature: float = 0.7,
    ):
        if (
            max_tokens is not None
            and (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or max_tokens <= 0
            )
        ):
            raise ValueError("DeepSeek max_tokens must be a positive integer or None.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise ValueError("DeepSeek temperature must be a finite number within [0, 2].")
        self.model = model or os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = float(temperature)

    def refine(
        self,
        target_description: str,
        previous_ssr: str,
        previous_answer: str,
        f_call: str,
        *,
        knowledge_path: Path | None = None,
    ) -> RefinementOutput:
        """Produce ``I_k`` from ``Cons``, ``I_(k-1)`` and ``F_call``.

        ``target_description`` remains in the public signature so generation and
        refinement callers share a stable interface. Seek-CAD equation (3) does
        not add the target to this refinement prompt: its inputs are the previous
        complete output, feedback, and knowledge constraints.
        """

        del target_description
        knowledge = _read_knowledge(knowledge_path)
        previous_output = previous_answer.strip()
        if not previous_output:
            previous_output = f"```python\n{previous_ssr.strip()}\n```"

        prompt = f"""
{ALIGNMENT_HINT}

# Knowledge Constraints (Cons)
{knowledge}

# Previous Complete DeepSeek Output / SSR
{previous_output}

# F_call
{f_call.strip()}

Please rebuild the Seek-CAD SSR code so the rendered CAD model is better aligned.
Return the complete corrected executable SSR code and end it with `# End of code`.
""".strip()
        return self._complete(prompt, purpose="Seek-CAD refinement")

    def repair_syntax(
        self,
        target_description: str,
        failed_ssr: str,
        compile_error: str,
        *,
        knowledge_path: Path | None = None,
    ) -> RefinementOutput:
        """Apply the original pattern template Q to one failed candidate once."""

        knowledge = _read_knowledge(knowledge_path)
        prompt = f"""
The previous Seek-CAD SSR candidate could not be compiled and rendered by PythonOCC.
Repair only the syntax, SSR API, reference, capitalization, or delimiter problem that
caused this failure. Preserve the intended geometry and do not add new requirements.

# Knowledge Constraints (Cons)
{knowledge}

# Original Target Description
{target_description.strip()}

# Failed Complete SSR
```python
{failed_ssr.strip()}
```

# PythonOCC Compilation / Rendering Error
{compile_error.strip()}

# Pattern Template Q
{PATTERN_TEMPLATE_Q}

Return the complete repaired executable SSR code and end it with `# End of code`.
""".strip()
        return self._complete(prompt, purpose="Seek-CAD syntax repair")

    def _complete(self, prompt: str, *, purpose: str) -> RefinementOutput:
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise RuntimeError(f"Missing DEEPSEEK_API_KEY for {purpose}.")

        raw = call_deepseek(
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            model=self.model,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        message = deepseek_message(raw)
        answer = message.get("content")
        cot = message.get("reasoning_content")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("DeepSeek returned no complete answer.")
        if not isinstance(cot, str) or not cot.strip():
            raise ValueError("DeepSeek must return reasoning_content (complete CoT).")
        return RefinementOutput(
            ssr_code=extract_ssr_code(answer),
            prompt=prompt,
            raw_response=raw,
            answer=answer,
            cot=cot,
        )


def _read_knowledge(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()

