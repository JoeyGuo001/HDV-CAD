from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hdv_cad.config import QwenConfig
from hdv_cad.verifiers import (
    FusionDecision,
    SemanticCodeVerifier,
    SemanticDecision,
    SeekCADVisualVerifier,
    VisualDecision,
    fuse_decisions,
    truncate_visual_cot,
)


class MockClient:
    def __init__(self, response: object):
        self.response = response
        self.calls: list[dict[str, object]] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        raw_text = self.response if isinstance(self.response, str) else json.dumps(self.response)
        return {"usage": {"total_tokens": 11}}, raw_text


class DecisionValueTests(unittest.TestCase):
    def test_decision_to_dict_contracts(self) -> None:
        self.assertEqual(
            SemanticDecision(False, 0.91, "fix it").to_dict(),
            {"is_correct": False, "confidence": 0.91, "feedback": "fix it"},
        )
        self.assertEqual(
            VisualDecision(True, "").to_dict(),
            {"is_correct": True, "feedback": ""},
        )
        self.assertEqual(
            FusionDecision(True, False, "accepted", "").to_dict(),
            {
                "accept": True,
                "needs_refinement": False,
                "reason": "accepted",
                "f_call": "",
            },
        )


class SemanticVerifierTests(unittest.TestCase):
    def test_prompt_contains_full_inputs_and_exactly_one_example_of_each_kind(self) -> None:
        target = "TARGET-SENTINEL\n" + "T" * 2000
        ssr = "SSR-SENTINEL\n" + "shape0 = value\n" * 700
        cot = "COT-SENTINEL\n" + "C" * 3000
        response = {
            "is_correct": False,
            "confidence": 0.937654,
            "feedback": "The requested hole is absent; add its circular cut.",
        }
        client = MockClient(response)
        config = QwenConfig(
            code_model="coder-mock",
            code_max_tokens=321,
            code_temperature=0.25,
            code_json_mode=True,
        )

        output = SemanticCodeVerifier(client, config).verify(target, ssr, cot)

        self.assertIn(target, output.prompt)
        self.assertIn(ssr, output.prompt)
        self.assertIn(cot, output.prompt)
        self.assertEqual(output.prompt.count("# Positive Example"), 1)
        self.assertEqual(output.prompt.count("# Negative Example"), 1)
        static_prompt = output.prompt.replace(target, "").replace(ssr, "").replace(cot, "")
        self.assertNotIn("OCC", static_prompt)
        self.assertNotIn("visual", static_prompt.lower())
        self.assertNotIn("image", static_prompt.lower())
        self.assertEqual(output.decision.confidence, 0.937654)
        self.assertEqual(output.decision.feedback, response["feedback"])
        self.assertEqual(output.parsed, response)
        self.assertEqual(output.raw_response["usage"]["total_tokens"], 11)

        call = client.calls[0]
        self.assertEqual(call["model"], "coder-mock")
        self.assertEqual(call["max_tokens"], 321)
        self.assertEqual(call["temperature"], 0.25)
        self.assertIs(call["json_mode"], True)
        self.assertEqual(call["messages"], [{"role": "user", "content": output.prompt}])

    def test_confidence_is_not_capped_or_calibrated(self) -> None:
        client = MockClient(
            {
                "is_correct": False,
                "confidence": 0.99991,
                "feedback": "The second prism is missing; add it.",
            }
        )
        output = SemanticCodeVerifier(client, QwenConfig()).verify("target", "ssr", "cot")
        self.assertEqual(output.decision.confidence, 0.99991)

    def test_semantic_protocol_errors_raise_value_error(self) -> None:
        invalid_responses = (
            "not-json",
            {"is_correct": False, "confidence": True, "feedback": "fix"},
            {"is_correct": False, "confidence": 1.01, "feedback": "fix"},
            {"is_correct": False, "confidence": 0.9, "feedback": "  "},
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    SemanticCodeVerifier(MockClient(response), QwenConfig()).verify(
                        "target", "ssr", "cot"
                    )

    def test_duplicate_semantic_field_is_rejected(self) -> None:
        raw = (
            '{"is_correct":false,"is_correct":true,'
            '"confidence":0.8,"feedback":"fix"}'
        )
        with self.assertRaisesRegex(ValueError, "repeats field"):
            SemanticCodeVerifier(MockClient(raw), QwenConfig()).verify("t", "s", "c")


class VisualVerifierTests(unittest.TestCase):

    def test_visual_prompt_has_target_head_tail_cot_and_ordered_images(self) -> None:
        target = "TARGET-SENTINEL"
        cot = "COT-HEAD-SENTINEL\n" + "MIDDLE-SENTINEL" * 4000 + "\nCOT-TAIL-SENTINEL"
        client = MockClient(
            {
                "is_correct": False,
                "feedback": "The final model lacks the notch shown in the design logic; add the cut.",
            }
        )
        config = QwenConfig(
            vlm_model="vlm-mock",
            vlm_max_tokens=654,
            vlm_temperature=0.1,
            vlm_json_mode=True,
            max_cot_chars=300,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [
                root / "candidate_step0_MI.png",
                root / "candidate_step1_MI.png",
                root / "candidate_final_MU.png",
            ]
            for index, path in enumerate(paths):
                path.write_bytes(f"image-{index}".encode())
            output = SeekCADVisualVerifier(client, config).verify(target, cot, paths)

        self.assertIn(target, output.prompt)
        self.assertIn("COT-HEAD-SENTINEL", output.prompt)
        self.assertIn("COT-TAIL-SENTINEL", output.prompt)
        self.assertNotIn(cot, output.prompt)
        self.assertIn("middle of CoT omitted", output.prompt)
        self.assertLess(
            output.prompt.index("1. candidate_step0_MI.png"),
            output.prompt.index("2. candidate_step1_MI.png"),
        )
        self.assertLess(
            output.prompt.index("2. candidate_step1_MI.png"),
            output.prompt.index("3. candidate_final_MU.png"),
        )
        self.assertNotIn("SSR-SENTINEL", output.prompt)
        self.assertNotIn("Coder", output.prompt)
        self.assertNotIn("code verifier", output.prompt.lower())
        self.assertEqual(output.decision.feedback, client.response["feedback"])

        call = client.calls[0]
        self.assertEqual(call["model"], "vlm-mock")
        self.assertEqual(call["max_tokens"], 654)
        self.assertEqual(call["temperature"], 0.1)
        self.assertIs(call["json_mode"], True)
        user_content = call["messages"][0]["content"]
        self.assertEqual(
            [part["type"] for part in user_content],
            ["text", "image_url", "image_url", "image_url"],
        )


    def test_visual_protocol_errors_raise_value_error(self) -> None:
        invalid_responses = (
            "not-json",
            {"is_correct": False, "feedback": ""},
        )
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "candidate_final_MU.png"
            image.write_bytes(b"image")
            for response in invalid_responses:
                with self.subTest(response=response):
                    with self.assertRaises(ValueError):
                        SeekCADVisualVerifier(MockClient(response), QwenConfig()).verify(
                            "target", "cot", [image]
                        )

    def test_visual_requires_at_least_one_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires ordered MI/MU"):
            SeekCADVisualVerifier(
                MockClient({"is_correct": True, "feedback": ""}), QwenConfig()
            ).verify("target", "cot", [])

    def test_visual_cot_window_is_bounded_and_prefers_the_tail(self) -> None:
        cot = "H" * 1000 + "MIDDLE-SENTINEL" + "T" * 1000
        excerpt = truncate_visual_cot(cot, 500)

        self.assertLessEqual(len(excerpt), 500)
        self.assertTrue(excerpt.startswith("H"))
        self.assertTrue(excerpt.endswith("T"))
        self.assertNotIn("MIDDLE-SENTINEL", excerpt)
        self.assertGreater(excerpt.count("T"), excerpt.count("H"))

    def test_short_visual_cot_is_not_modified(self) -> None:
        self.assertEqual(truncate_visual_cot("short cot", 20000), "short cot")


class FusionTests(unittest.TestCase):

    def test_both_correct_accept(self) -> None:
        result = fuse_decisions(
            SemanticDecision(True, 0.2, "semantic-ok"),
            VisualDecision(True, "visual-ok"),
        )
        self.assertTrue(result.accept)
        self.assertFalse(result.needs_refinement)
        self.assertEqual(result.reason, "both_verifiers_correct")
        self.assertEqual(result.f_call, "")

    def test_visual_only_error_refines_with_visual_feedback_only(self) -> None:
        result = fuse_decisions(
            SemanticDecision(True, 0.95, "SEMANTIC-CORRECT-SENTINEL"),
            VisualDecision(False, "VISUAL-ERROR-SENTINEL"),
        )
        self.assertFalse(result.accept)
        self.assertTrue(result.needs_refinement)
        self.assertEqual(result.reason, "visual_verifier_incorrect")
        self.assertIn("VISUAL-ERROR-SENTINEL", result.f_call)
        self.assertNotIn("SEMANTIC-CORRECT-SENTINEL", result.f_call)
        self.assertNotIn("Semantic code feedback", result.f_call)

    def test_both_errors_refine_with_both_feedback_channels(self) -> None:
        result = fuse_decisions(
            SemanticDecision(False, 0.1, "SEMANTIC-ERROR-SENTINEL"),
            VisualDecision(False, "VISUAL-ERROR-SENTINEL"),
        )
        self.assertFalse(result.accept)
        self.assertTrue(result.needs_refinement)
        self.assertEqual(result.reason, "both_verifiers_incorrect")
        self.assertIn("SEMANTIC-ERROR-SENTINEL", result.f_call)
        self.assertIn("VISUAL-ERROR-SENTINEL", result.f_call)
        self.assertIn("They are not well aligned.", result.f_call)

    def test_semantic_only_below_threshold_is_soft_accept(self) -> None:
        result = fuse_decisions(
            SemanticDecision(False, 0.799999, "SEMANTIC-SOFT-SENTINEL"),
            VisualDecision(True, "VISUAL-CORRECT-SENTINEL"),
        )
        self.assertTrue(result.accept)
        self.assertFalse(result.needs_refinement)
        self.assertEqual(result.reason, "semantic_low_confidence_soft_error")
        self.assertEqual(result.f_call, "")

    def test_semantic_only_at_threshold_refines_with_semantic_feedback_only(self) -> None:
        result = fuse_decisions(
            SemanticDecision(False, 0.8, "SEMANTIC-HARD-SENTINEL"),
            VisualDecision(True, "VISUAL-CORRECT-SENTINEL"),
        )
        self.assertFalse(result.accept)
        self.assertTrue(result.needs_refinement)
        self.assertEqual(result.reason, "semantic_high_confidence_incorrect")
        self.assertIn("SEMANTIC-HARD-SENTINEL", result.f_call)
        self.assertNotIn("VISUAL-CORRECT-SENTINEL", result.f_call)
        self.assertNotIn("# Visual feedback", result.f_call)

    def test_invalid_threshold_is_rejected(self) -> None:
        semantic = SemanticDecision(False, 0.9, "fix")
        visual = VisualDecision(True, "")
        for threshold in (-0.1, 1.1, float("nan"), True, "0.8"):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    fuse_decisions(semantic, visual, threshold)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
