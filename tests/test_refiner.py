from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hdv_cad.refiner import (
    ALIGNMENT_HINT,
    PATTERN_TEMPLATE_Q,
    RefinementOutput,
    SeekCADRefiner,
)


ANSWER = """```python
sk0 = Sketch(plane={})
shape0 = Extrude(sk0, distance=2.0)
# End of code
```"""
RAW_RESPONSE = {
    "choices": [
        {
            "message": {
                "content": ANSWER,
                "reasoning_content": "updated reasoning",
            }
        }
    ],
    "usage": {"total_tokens": 23},
}


class SimplifiedRefinerTests(unittest.TestCase):
    def test_refine_prompt_is_cons_previous_output_and_f_call_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            knowledge_path = Path(temporary) / "Knowledge_Cons.txt"
            knowledge_path.write_text("KNOWLEDGE-CONS-SENTINEL", encoding="utf-8")
            refiner = SeekCADRefiner(
                model="deepseek-test",
                timeout=17,
                max_tokens=321,
                temperature=0.7,
            )
            with (
                patch.dict("os.environ", {"DEEPSEEK_API_KEY": "secret"}),
                patch(
                    "hdv_cad.refiner.call_deepseek",
                    return_value=RAW_RESPONSE,
                ) as call,
            ):
                output = refiner.refine(
                    "TARGET-MUST-NOT-BE-ADDED-TO-REFINEMENT",
                    "SSR-FALLBACK-MUST-NOT-REPLACE-COMPLETE-ANSWER",
                    "PREVIOUS-COMPLETE-DEEPSEEK-OUTPUT",
                    "VISUAL-AND-SEMANTIC-F-CALL",
                    knowledge_path=knowledge_path,
                )

        self.assertIsInstance(output, RefinementOutput)
        self.assertIn(ALIGNMENT_HINT, output.prompt)
        self.assertIn("KNOWLEDGE-CONS-SENTINEL", output.prompt)
        self.assertIn("PREVIOUS-COMPLETE-DEEPSEEK-OUTPUT", output.prompt)
        self.assertIn("VISUAL-AND-SEMANTIC-F-CALL", output.prompt)
        self.assertNotIn("TARGET-MUST-NOT-BE-ADDED-TO-REFINEMENT", output.prompt)
        self.assertNotIn("SSR-FALLBACK-MUST-NOT-REPLACE-COMPLETE-ANSWER", output.prompt)
        for forbidden in (
            "strict regression guard",
            "guarded instruction",
            "protected triplet",
            "edit contract",
            "pairwise",
            "blindly",
            "A/B",
        ):
            self.assertNotIn(forbidden.lower(), output.prompt.lower())

        call.assert_called_once()
        args, kwargs = call.call_args
        self.assertEqual(args[0], [{"role": "user", "content": output.prompt}])
        self.assertEqual(kwargs["api_key"], "secret")
        self.assertEqual(kwargs["model"], "deepseek-test")
        self.assertEqual(kwargs["timeout"], 17)
        self.assertEqual(kwargs["max_tokens"], 321)
        self.assertEqual(kwargs["temperature"], 0.7)
        self.assertIn("sk0 = Sketch", output.ssr_code)
        self.assertEqual(output.answer, ANSWER)
        self.assertEqual(output.cot, "updated reasoning")
        self.assertIs(output.raw_response, RAW_RESPONSE)

    def test_refine_falls_back_to_previous_ssr_when_answer_is_empty(self) -> None:
        refiner = SeekCADRefiner()
        with (
            patch.dict("os.environ", {"DEEPSEEK_API_KEY": "secret"}),
            patch("hdv_cad.refiner.call_deepseek", return_value=RAW_RESPONSE),
        ):
            output = refiner.refine(
                "target",
                "SSR-FALLBACK-SENTINEL",
                "   ",
                "F-CALL-SENTINEL",
            )

        self.assertIn("SSR-FALLBACK-SENTINEL", output.prompt)
        self.assertIn("F-CALL-SENTINEL", output.prompt)

    def test_repair_syntax_reuses_original_pattern_q_and_returns_model_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            knowledge_path = Path(temporary) / "Knowledge_Cons.txt"
            knowledge_path.write_text("SYNTAX-KNOWLEDGE", encoding="utf-8")
            refiner = SeekCADRefiner(model="repair-model")
            with (
                patch.dict("os.environ", {"DEEPSEEK_API_KEY": "secret"}),
                patch(
                    "hdv_cad.refiner.call_deepseek",
                    return_value=RAW_RESPONSE,
                ) as call,
            ):
                output = refiner.repair_syntax(
                    "TARGET-DESCRIPTION",
                    "BROKEN-SSR-SENTINEL",
                    "NameError: shapeO is not defined",
                    knowledge_path=knowledge_path,
                )

        self.assertIn("SYNTAX-KNOWLEDGE", output.prompt)
        self.assertIn("TARGET-DESCRIPTION", output.prompt)
        self.assertIn("BROKEN-SSR-SENTINEL", output.prompt)
        self.assertIn("NameError: shapeO is not defined", output.prompt)
        self.assertIn(PATTERN_TEMPLATE_Q, output.prompt)
        self.assertIn("Repair only", output.prompt)
        self.assertNotIn("regression", output.prompt.lower())
        self.assertNotIn("pairwise", output.prompt.lower())
        call.assert_called_once()
        self.assertEqual(output.cot, "updated reasoning")
        self.assertIn("shape0 = Extrude", output.ssr_code)

    def test_missing_api_key_fails_before_calling_deepseek(self) -> None:
        refiner = SeekCADRefiner()
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("hdv_cad.refiner.call_deepseek") as call,
        ):
            with self.assertRaisesRegex(RuntimeError, "Missing DEEPSEEK_API_KEY"):
                refiner.repair_syntax("target", "broken", "compile error")
        call.assert_not_called()

    def test_temperature_must_be_finite_and_within_api_range(self) -> None:
        for invalid in (-0.1, 2.1, float("nan"), float("inf"), True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    SeekCADRefiner(temperature=invalid)

    def test_none_max_tokens_omits_the_explicit_generation_limit(self) -> None:
        refiner = SeekCADRefiner(max_tokens=None)
        with (
            patch.dict("os.environ", {"DEEPSEEK_API_KEY": "secret"}),
            patch("hdv_cad.refiner.call_deepseek", return_value=RAW_RESPONSE) as call,
        ):
            refiner.refine("target", "ssr", "answer", "feedback")

        self.assertIsNone(call.call_args.kwargs["max_tokens"])

    def test_invalid_max_tokens_is_rejected(self) -> None:
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "max_tokens"):
                    SeekCADRefiner(max_tokens=invalid)


if __name__ == "__main__":
    unittest.main()
