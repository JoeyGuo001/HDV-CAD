from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from hdv_cad.config import QwenConfig
from hdv_cad.verifiers import (
    SemanticCodeVerifier,
    SeekCADVisualVerifier,
    VisualVerifierNoSignalError,
    fuse_decisions,
)
from hdv_cad.pipeline import HDVCADPipeline


class SequenceClient:
    """Return one canned model response per chat call and retain call metadata."""

    def __init__(self, *responses: object):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if not self.responses:
            raise AssertionError("unexpected extra format-repair request")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        call_index = len(self.calls)
        raw_response = {
            "usage": {
                "prompt_tokens": call_index,
                "completion_tokens": call_index + 1,
                "total_tokens": 2 * call_index + 1,
            }
        }
        raw_text = response if isinstance(response, str) else json.dumps(response)
        return raw_response, raw_text


def _make_image(root: Path) -> Path:
    image = root / "candidate_final_MU.png"
    image.write_bytes(b"image")
    return image


class StrictAndLocalRecoveryTests(unittest.TestCase):
    def test_invalid_recovery_budget_is_rejected_before_any_api_call(self) -> None:
        for config in (
            QwenConfig(format_repair_attempts=2),
            QwenConfig(format_repair_attempts=True),
            QwenConfig(format_repair_max_tokens=0),
        ):
            with self.subTest(config=config):
                client = SequenceClient(
                    {"is_correct": True, "confidence": 0.9, "feedback": ""}
                )
                with self.assertRaises(ValueError):
                    SemanticCodeVerifier(client, config)
                self.assertEqual(client.calls, [])

    def test_strict_semantic_response_keeps_one_call_and_strict_audit(self) -> None:
        client = SequenceClient(
            {"is_correct": True, "confidence": 0.97, "feedback": ""}
        )

        output = SemanticCodeVerifier(client, QwenConfig()).verify("target", "ssr", "cot")

        self.assertEqual(len(client.calls), 1)
        self.assertTrue(output.decision.is_correct)
        self.assertEqual(output.parse_audit["mode"], "strict")
        self.assertEqual(output.parse_audit["repairs"], [])
        self.assertFalse(output.parse_audit["format_repair_used"])
        self.assertEqual(output.format_repair_prompt, "")
        self.assertEqual(output.format_repair_raw_text, "")
        self.assertIsNone(output.format_repair_raw_response)

    def test_fenced_json_with_surrounding_prose_is_repaired_locally(self) -> None:
        client = SequenceClient(
            "Here's the result:\n```json\n"
            '{"is_correct":false,"confidence":0.91,"feedback":"Add the missing cut."}'
            "\n```\nThis is the final verdict."
        )

        output = SemanticCodeVerifier(client, QwenConfig()).verify("target", "ssr", "cot")

        self.assertEqual(len(client.calls), 1, "zero-cost local cleanup must not call the API")
        self.assertFalse(output.decision.is_correct)
        self.assertEqual(output.decision.confidence, 0.91)
        self.assertEqual(output.decision.feedback, "Add the missing cut.")
        self.assertEqual(output.parse_audit["mode"], "local_repair")
        self.assertTrue(output.parse_audit["repairs"])
        self.assertFalse(output.parse_audit["format_repair_used"])

    def test_alias_extra_fields_and_safe_scalar_types_are_normalized_locally(self) -> None:
        client = SequenceClient(
            {
                "correct": "incorrect",
                "confidence_score": "91%",
                "reason": ["The inner hole is missing.", "Add the concentric cut."],
                "analysis": "non-protocol commentary that is safe to discard",
            }
        )

        output = SemanticCodeVerifier(client, QwenConfig()).verify("target", "ssr", "cot")

        self.assertEqual(len(client.calls), 1)
        self.assertEqual(
            output.parsed,
            {
                "is_correct": False,
                "confidence": 0.91,
                "feedback": "The inner hole is missing.\nAdd the concentric cut.",
            },
        )
        self.assertEqual(output.parse_audit["mode"], "local_repair")
        self.assertGreaterEqual(len(output.parse_audit["repairs"]), 4)

    def test_visual_extra_field_and_feedback_list_are_repaired_without_rejudging(self) -> None:
        client = SequenceClient(
            {
                "is_correct": "fail",
                "feedback": ["Step 2 is unmatched.", "Correct the second extrusion."],
                "analysis": "non-protocol narrative that is safe to discard",
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            image = _make_image(Path(temporary))
            output = SeekCADVisualVerifier(client, QwenConfig()).verify(
                "target", "cot", [image]
            )

        self.assertEqual(len(client.calls), 1)
        self.assertFalse(output.decision.is_correct)
        self.assertIn("Step 2 is unmatched.", output.decision.feedback)
        self.assertIn("Correct the second extrusion.", output.decision.feedback)
        self.assertEqual(output.parse_audit["mode"], "local_repair")


class SingleFormatRepairTests(unittest.TestCase):
    def test_missing_critical_semantic_field_triggers_exactly_one_same_model_reformat(self) -> None:
        malformed = '{"is_correct":false,"feedback":"The hole is missing."}'
        client = SequenceClient(
            malformed,
            {
                "is_correct": False,
                "confidence": 0.94,
                "feedback": "The hole is missing.",
            },
        )
        config = QwenConfig(
            code_model="semantic-model",
            code_max_tokens=1800,
            format_repair_attempts=1,
            format_repair_max_tokens=333,
        )

        output = SemanticCodeVerifier(client, config).verify("target", "ssr", "cot")

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["model"], "semantic-model")
        self.assertEqual(client.calls[1]["model"], "semantic-model")
        self.assertEqual(client.calls[1]["max_tokens"], 333)
        repair_messages = client.calls[1]["messages"]
        self.assertIn(
            json.dumps(malformed, ensure_ascii=False),
            repair_messages[1]["content"],
        )
        self.assertEqual(output.parse_audit["mode"], "model_reformat")
        self.assertTrue(output.parse_audit["format_repair_used"])
        self.assertFalse(output.decision.is_correct)
        self.assertEqual(output.decision.confidence, 0.94)
        self.assertIsNotNone(output.format_repair_raw_response)
        self.assertTrue(output.format_repair_prompt)

    def test_duplicate_or_conflicting_fields_are_not_resolved_by_choosing_a_winner(self) -> None:
        malformed_responses = (
            (
                '{"is_correct":false,"is_correct":true,'
                '"confidence":0.9,"feedback":"fix"}'
            ),
            (
                '{"is_correct":false,"correct":true,'
                '"confidence":0.9,"feedback":"fix"}'
            ),
        )
        for malformed in malformed_responses:
            with self.subTest(malformed=malformed):
                client = SequenceClient(
                    malformed,
                    {"is_correct": False, "confidence": 0.9, "feedback": "fix"},
                )

                output = SemanticCodeVerifier(client, QwenConfig()).verify(
                    "target", "ssr", "cot"
                )

                self.assertEqual(len(client.calls), 2)
                self.assertEqual(output.parse_audit["mode"], "model_reformat")
                self.assertTrue(output.parse_audit.get("strict_error"))
                self.assertFalse(output.decision.is_correct)

    def test_two_json_objects_are_ambiguous_and_require_same_vlm_reformat(self) -> None:
        ambiguous = (
            '{"is_correct":true,"feedback":""}\n'
            '{"is_correct":false,"feedback":"Images do not match."}'
        )
        client = SequenceClient(
            ambiguous,
            {"is_correct": False, "feedback": "Images do not match."},
        )
        config = QwenConfig(vlm_model="visual-model", format_repair_max_tokens=222)
        with tempfile.TemporaryDirectory() as temporary:
            image = _make_image(Path(temporary))
            output = SeekCADVisualVerifier(client, config).verify("target", "cot", [image])

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["model"], "visual-model")
        self.assertEqual(client.calls[1]["max_tokens"], 222)
        self.assertTrue(
            all(isinstance(message["content"], str) for message in client.calls[1]["messages"]),
            "format-only recovery must not resend any image attachment",
        )
        self.assertEqual(output.parse_audit["mode"], "model_reformat")
        self.assertFalse(output.decision.is_correct)

    def test_second_malformed_response_raises_after_exactly_two_calls(self) -> None:
        client = SequenceClient(
            {"is_correct": False, "feedback": "missing confidence"},
            {"is_correct": False, "feedback": "still missing confidence"},
        )

        with self.assertRaises(ValueError):
            SemanticCodeVerifier(client, QwenConfig(format_repair_attempts=1)).verify(
                "target", "ssr", "cot"
            )

        self.assertEqual(len(client.calls), 2, "format recovery must remain strictly bounded")

    def test_format_repair_can_be_disabled_and_then_fails_after_one_call(self) -> None:
        client = SequenceClient({"is_correct": False, "feedback": "missing confidence"})

        with self.assertRaises(ValueError):
            SemanticCodeVerifier(client, QwenConfig(format_repair_attempts=0)).verify(
                "target", "ssr", "cot"
            )

        self.assertEqual(len(client.calls), 1)

    def test_contentless_gibberish_is_not_turned_into_an_invented_verdict(self) -> None:
        client = SequenceClient(
            "not-json and no CAD judgement was returned",
            {"is_correct": True, "confidence": 0.9, "feedback": ""},
        )

        with self.assertRaisesRegex(ValueError, "no recoverable judgement signal"):
            SemanticCodeVerifier(client, QwenConfig(format_repair_attempts=1)).verify(
                "target", "ssr", "cot"
            )

        self.assertEqual(len(client.calls), 1)

    def test_visual_no_signal_retries_the_exact_request_once(self) -> None:
        client = SequenceClient(
            "",
            {"is_correct": True, "feedback": ""},
        )
        with tempfile.TemporaryDirectory() as temporary:
            image = _make_image(Path(temporary))
            output = SeekCADVisualVerifier(client, QwenConfig()).verify(
                "target", "cot", [image]
            )

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["messages"], client.calls[1]["messages"])
        self.assertTrue(output.decision.is_correct)
        self.assertEqual(output.parse_audit["vlm_request_attempts"], 2)
        self.assertTrue(output.parse_audit["retried_after_no_signal"])
        self.assertEqual(len(output.no_signal_attempts), 1)

    def test_visual_no_signal_twice_stops_after_one_retry(self) -> None:
        client = SequenceClient("", "response without a judgement")
        with tempfile.TemporaryDirectory() as temporary:
            image = _make_image(Path(temporary))
            with self.assertRaises(VisualVerifierNoSignalError) as caught:
                SeekCADVisualVerifier(client, QwenConfig()).verify("target", "cot", [image])

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(caught.exception.attempts), 2)

    def test_api_failure_is_not_misclassified_as_a_json_format_error(self) -> None:
        client = SequenceClient(RuntimeError("transport failed"))

        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            SemanticCodeVerifier(client, QwenConfig()).verify("target", "ssr", "cot")

        self.assertEqual(len(client.calls), 1)

    def test_recovery_changes_only_representation_not_fusion_truth_table(self) -> None:
        semantic_client = SequenceClient(
            "```json\n"
            '{"is_correct":"false","confidence":"0.79",'
            '"feedback":["Minor uncertainty."]}\n```'
        )
        visual_client = SequenceClient({"is_correct": True, "feedback": ""})
        semantic = SemanticCodeVerifier(semantic_client, QwenConfig()).verify(
            "target", "ssr", "cot"
        )
        with tempfile.TemporaryDirectory() as temporary:
            image = _make_image(Path(temporary))
            visual = SeekCADVisualVerifier(visual_client, QwenConfig()).verify(
                "target", "cot", [image]
            )

        fusion = fuse_decisions(semantic.decision, visual.decision, soft_threshold=0.8)

        self.assertTrue(fusion.accept)
        self.assertFalse(fusion.needs_refinement)
        self.assertEqual(fusion.reason, "semantic_low_confidence_soft_error")


class RecoveryArtifactTests(unittest.TestCase):
    def test_pipeline_writes_audit_and_only_real_format_repair_artifacts(self) -> None:
        strict_client = SequenceClient(
            {"is_correct": True, "confidence": 0.9, "feedback": ""}
        )
        strict_output = SemanticCodeVerifier(strict_client, QwenConfig()).verify(
            "target", "ssr", "cot"
        )
        repair_client = SequenceClient(
            {"is_correct": False},
            {"is_correct": False, "feedback": "The final image is unmatched."},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = _make_image(root)
            repair_output = SeekCADVisualVerifier(repair_client, QwenConfig()).verify(
                "target", "cot", [image]
            )
            strict_dir = root / "strict"
            repaired_dir = root / "repaired"
            strict_dir.mkdir()
            repaired_dir.mkdir()

            HDVCADPipeline._write_semantic_output(strict_dir, strict_output)
            HDVCADPipeline._write_visual_output(repaired_dir, repair_output)

            strict_audit = json.loads(
                (strict_dir / "semantic_parse_audit.json").read_text(encoding="utf-8")
            )
            repaired_audit = json.loads(
                (repaired_dir / "visual_parse_audit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(strict_audit["mode"], "strict")
            self.assertFalse(strict_audit["format_repair_used"])
            self.assertFalse(
                (strict_dir / "qwen_semantic_format_repair_raw.json").exists(),
                "an empty placeholder would be incorrectly counted as another API call",
            )
            self.assertEqual(repaired_audit["mode"], "model_reformat")
            self.assertTrue(repaired_audit["format_repair_used"])
            self.assertTrue((repaired_dir / "qwen_vlm_format_repair_prompt.txt").is_file())
            self.assertTrue((repaired_dir / "qwen_vlm_format_repair_raw_text.txt").is_file())
            repair_raw = json.loads(
                (repaired_dir / "qwen_vlm_format_repair_raw.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(repair_raw["usage"]["total_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
