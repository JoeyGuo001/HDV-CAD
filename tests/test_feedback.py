from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from hdv_cad.config import PipelineConfig
from hdv_cad.verifiers import (
    SemanticDecision,
    SemanticVerifierOutput,
    VisualDecision,
    VisualVerifierNoSignalError,
    VisualVerifierOutput,
)
from hdv_cad.pipeline import (
    HDVCADPipeline,
)
from hdv_cad.refiner import RefinementOutput


def semantic_output(
    is_correct: bool,
    *,
    confidence: float = 0.95,
    feedback: str | None = None,
) -> SemanticVerifierOutput:
    if feedback is None:
        feedback = "" if is_correct else "SEMANTIC-ERROR: correct the SSR geometry."
    decision = SemanticDecision(is_correct, confidence, feedback)
    return SemanticVerifierOutput(
        decision=decision,
        prompt="semantic prompt",
        raw_text="semantic raw",
        raw_response={"usage": {"total_tokens": 3}},
        parsed=decision.to_dict(),
    )


def visual_output(
    is_correct: bool,
    *,
    feedback: str | None = None,
) -> VisualVerifierOutput:
    if feedback is None:
        feedback = "" if is_correct else "VISUAL-ERROR: align the rendered construction with the CoT."
    decision = VisualDecision(is_correct, feedback)
    return VisualVerifierOutput(
        decision=decision,
        prompt="visual prompt",
        raw_text="visual raw",
        raw_response={"usage": {"total_tokens": 4}},
        parsed=decision.to_dict(),
    )


def generated(ssr: str, *, answer: str, cot: str) -> RefinementOutput:
    return RefinementOutput(
        ssr_code=ssr,
        prompt=f"prompt for {ssr}",
        raw_response={"usage": {"total_tokens": 5}},
        answer=answer,
        cot=cot,
    )


def successful_compile(candidate) -> tuple[dict, list[Path]]:
    image_dir = candidate.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    images = [
        image_dir / "candidate_step0_MI.png",
        image_dir / "candidate_final_MU.png",
    ]
    for image in images:
        image.write_bytes(b"png")
    return {"ok": True, "stage": "compile_render"}, images


def failed_compile(candidate) -> tuple[dict, list[Path]]:
    return {
        "ok": False,
        "stage": "compile_render",
        "error": f"CompileError: {candidate.ssr_code}",
    }, []


def assert_no_old_selection_artifacts(test: unittest.TestCase, work_dir: Path) -> None:
    test.assertFalse(list(work_dir.rglob("candidate_comparison.json")))
    test.assertFalse(list(work_dir.rglob("regression_report.json")))
    test.assertFalse(any("pairwise" in path.name.lower() for path in work_dir.rglob("*")))


class RefinementLoopTests(unittest.TestCase):
    def make_pipeline(self) -> HDVCADPipeline:
        config = PipelineConfig()
        config.generation.max_refinement_rounds = 2
        config.generation.syntax_repair_attempts = 1
        pipeline = HDVCADPipeline(config, qwen_client=Mock())
        pipeline.semantic_verifier = Mock()
        pipeline.visual_verifier = Mock()
        pipeline.refiner = Mock()
        return pipeline




    def test_chain_advances_i0_to_i1_to_i2_without_rollback(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        pipeline.semantic_verifier.verify.side_effect = [
            semantic_output(False, feedback="SEM-0"),
            semantic_output(False, feedback="SEM-1"),
            semantic_output(True),
        ]
        pipeline.visual_verifier.verify.side_effect = [
            visual_output(False, feedback="VIS-0"),
            visual_output(False, feedback="VIS-1"),
            visual_output(True),
        ]
        pipeline.refiner.refine.side_effect = [
            generated("I1-SSR", answer="I1-ANSWER", cot="I1-COT"),
            generated("I2-SSR", answer="I2-ANSWER", cot="I2-COT"),
        ]

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            round_zero = work_dir / "round_0"
            round_zero.mkdir()
            (round_zero / "deepseek_answer.txt").write_text("I0-ANSWER", encoding="utf-8")
            summary = pipeline.verify_and_refine(
                "TARGET",
                "I0-SSR",
                work_dir,
                cot="I0-COT",
            )

            self.assertEqual(summary["final_round"], 2)
            self.assertEqual(summary["semantic_iteration"], 2)
            self.assertEqual(summary["feedback_iteration_count"], 2)
            self.assertFalse(summary["dropped"])
            self.assertEqual(summary["reason"], "both_verifiers_correct")
            self.assertEqual(
                (work_dir / "round_2" / "ssr_code.py").read_text(encoding="utf-8"),
                "I2-SSR",
            )
            assert_no_old_selection_artifacts(self, work_dir)

        self.assertEqual(
            [call.args[1] for call in pipeline.refiner.refine.call_args_list],
            ["I0-SSR", "I1-SSR"],
        )
        self.assertEqual(
            [call.args[2] for call in pipeline.refiner.refine.call_args_list],
            ["I0-ANSWER", "I1-ANSWER"],
        )
        self.assertIn("SEM-0", pipeline.refiner.refine.call_args_list[0].args[3])
        self.assertIn("VIS-0", pipeline.refiner.refine.call_args_list[0].args[3])
        self.assertIn("SEM-1", pipeline.refiner.refine.call_args_list[1].args[3])
        self.assertIn("VIS-1", pipeline.refiner.refine.call_args_list[1].args[3])
        self.assertEqual(
            [call.args[1] for call in pipeline.semantic_verifier.verify.call_args_list],
            ["I0-SSR", "I1-SSR", "I2-SSR"],
        )
        self.assertEqual(
            [call.args[0] for call in pipeline.visual_verifier.verify.call_args_list],
            ["TARGET", "TARGET", "TARGET"],
        )
        self.assertEqual(
            [call.args[1] for call in pipeline.visual_verifier.verify.call_args_list],
            ["I0-COT", "I1-COT", "I2-COT"],
        )

    def test_round_one_acceptance_stops_early(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        pipeline.semantic_verifier.verify.side_effect = [
            semantic_output(False),
            semantic_output(True),
        ]
        pipeline.visual_verifier.verify.side_effect = [
            visual_output(False),
            visual_output(True),
        ]
        pipeline.refiner.refine.return_value = generated(
            "I1-SSR", answer="I1-ANSWER", cot="I1-COT"
        )

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = pipeline.verify_and_refine("TARGET", "I0-SSR", work_dir, cot="I0-COT")

            self.assertEqual(summary["final_round"], 1)
            self.assertEqual(summary["feedback_iteration_count"], 1)
            self.assertEqual(summary["reason"], "both_verifiers_correct")
            self.assertFalse((work_dir / "round_2").exists())
            assert_no_old_selection_artifacts(self, work_dir)

        pipeline.refiner.refine.assert_called_once()
        self.assertEqual(pipeline._compile_and_render.call_count, 2)
        self.assertEqual(pipeline.semantic_verifier.verify.call_count, 2)
        self.assertEqual(pipeline.visual_verifier.verify.call_count, 2)

    def test_resume_reuses_generated_candidate_compile_and_semantic_checkpoint(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        pipeline.semantic_verifier.verify.side_effect = [
            semantic_output(False),
            semantic_output(True),
        ]
        pipeline.visual_verifier.verify.side_effect = [
            visual_output(False),
            RuntimeError("simulated interruption during round-1 VLM request"),
        ]
        pipeline.refiner.refine.return_value = generated(
            "I1-SSR", answer="I1-ANSWER", cot="I1-COT"
        )

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "round-1 VLM"):
                pipeline.verify_and_refine("TARGET", "I0-SSR", work_dir, cot="I0-COT")

            progress = json.loads(
                (work_dir / "hdv_progress.json").read_text(encoding="utf-8")
            )
            self.assertEqual(progress["phase"], "candidate_ready")
            self.assertEqual(progress["current_candidate"]["artifact_round"], 1)
            self.assertEqual(progress["feedback_iterations"], 1)
            self.assertTrue((work_dir / "round_1" / "ssr_code.py").is_file())
            self.assertTrue((work_dir / "round_1" / "syntax_report.json").is_file())
            self.assertTrue((work_dir / "round_1" / "semantic_verdict.json").is_file())

            pipeline.visual_verifier.verify.side_effect = None
            pipeline.visual_verifier.verify.return_value = visual_output(True)
            summary = pipeline.verify_and_refine(
                "TARGET", "I0-SSR", work_dir, cot="I0-COT"
            )

            self.assertEqual(summary["final_round"], 1)
            self.assertEqual(summary["reason"], "both_verifiers_correct")
            completed = json.loads(
                (work_dir / "hdv_progress.json").read_text(encoding="utf-8")
            )
            self.assertEqual(completed["status"], "completed")

        self.assertEqual(pipeline.refiner.refine.call_count, 1)
        self.assertEqual(pipeline._compile_and_render.call_count, 2)
        self.assertEqual(pipeline.semantic_verifier.verify.call_count, 2)
        self.assertEqual(pipeline.visual_verifier.verify.call_count, 3)

    def test_resume_recovers_deepseek_files_written_before_progress_commit(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        pipeline.semantic_verifier.verify.side_effect = [
            semantic_output(False),
            semantic_output(True),
        ]
        pipeline.visual_verifier.verify.side_effect = [
            visual_output(False),
            visual_output(True),
        ]
        pipeline.refiner.refine.return_value = generated(
            "I1-SSR", answer="I1-ANSWER", cot="I1-COT"
        )
        write_candidate = pipeline._candidate_from_generation
        interrupted = False

        def write_then_interrupt(*args, **kwargs):
            nonlocal interrupted
            candidate = write_candidate(*args, **kwargs)
            if not interrupted:
                interrupted = True
                raise RuntimeError("simulated death before progress commit")
            return candidate

        pipeline._candidate_from_generation = Mock(side_effect=write_then_interrupt)
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "before progress commit"):
                pipeline.verify_and_refine("TARGET", "I0-SSR", work_dir, cot="I0-COT")

            progress = json.loads(
                (work_dir / "hdv_progress.json").read_text(encoding="utf-8")
            )
            self.assertEqual(progress["phase"], "generation_pending")
            self.assertEqual(progress["current_candidate"]["artifact_round"], 0)
            self.assertTrue((work_dir / "round_1" / "candidate_metadata.json").is_file())

            pipeline._candidate_from_generation = write_candidate
            summary = pipeline.verify_and_refine(
                "TARGET", "I0-SSR", work_dir, cot="I0-COT"
            )

            self.assertEqual(summary["final_round"], 1)
            self.assertEqual(summary["reason"], "both_verifiers_correct")

        self.assertEqual(pipeline.refiner.refine.call_count, 1)
        self.assertEqual(pipeline._compile_and_render.call_count, 2)

    def test_round_two_still_incorrect_keeps_i2(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        pipeline.semantic_verifier.verify.return_value = semantic_output(False)
        pipeline.visual_verifier.verify.return_value = visual_output(False)
        pipeline.refiner.refine.side_effect = [
            generated("I1-SSR", answer="I1-ANSWER", cot="I1-COT"),
            generated("I2-STILL-WRONG", answer="I2-ANSWER", cot="I2-COT"),
        ]

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = pipeline.verify_and_refine("TARGET", "I0-SSR", work_dir, cot="I0-COT")

            self.assertEqual(summary["final_round"], 2)
            self.assertEqual(summary["reason"], "max_feedback_rounds_reached_keep_latest")
            self.assertFalse(summary["final_verdict"]["is_correct"])
            self.assertEqual(
                (work_dir / "round_2" / "ssr_code.py").read_text(encoding="utf-8"),
                "I2-STILL-WRONG",
            )
            self.assertNotEqual(summary["final_round"], 0)
            assert_no_old_selection_artifacts(self, work_dir)

        self.assertEqual(pipeline.refiner.refine.call_count, 2)
        self.assertEqual(pipeline._compile_and_render.call_count, 3)

    def test_initial_compile_failure_gets_one_q_repair_in_same_semantic_iteration(self) -> None:
        pipeline = self.make_pipeline()
        compile_calls: list[tuple[str, int]] = []

        def compile_side_effect(candidate):
            compile_calls.append((candidate.ssr_code, candidate.semantic_iteration))
            return failed_compile(candidate) if candidate.ssr_code == "BROKEN-I0" else successful_compile(candidate)

        pipeline._compile_and_render = Mock(side_effect=compile_side_effect)
        pipeline.semantic_verifier.verify.return_value = semantic_output(True)
        pipeline.visual_verifier.verify.return_value = visual_output(True)
        pipeline.refiner.repair_syntax.return_value = generated(
            "REPAIRED-I0", answer="REPAIRED-ANSWER", cot="REPAIRED-COT"
        )

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = pipeline.verify_and_refine(
                "TARGET",
                "BROKEN-I0",
                work_dir,
                cot="ORIGINAL-COT",
            )

            self.assertEqual(compile_calls, [("BROKEN-I0", 0), ("REPAIRED-I0", 0)])
            self.assertEqual(summary["semantic_iteration"], 0)
            self.assertEqual(summary["feedback_iteration_count"], 0)
            self.assertEqual(summary["syntax_repair_attempt_count"], 1)
            self.assertEqual(summary["final_round"], 1)
            self.assertFalse(summary["dropped"])
            metadata = json.loads(
                (work_dir / "round_1" / "candidate_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["semantic_iteration"], 0)
            self.assertEqual(metadata["origin"], "pattern_q_repair")

        pipeline.refiner.repair_syntax.assert_called_once_with(
            "TARGET",
            "BROKEN-I0",
            "CompileError: BROKEN-I0",
            knowledge_path=None,
        )
        pipeline.refiner.refine.assert_not_called()
        pipeline.semantic_verifier.verify.assert_called_once_with(
            "TARGET", "REPAIRED-I0", "REPAIRED-COT"
        )
        pipeline.visual_verifier.verify.assert_called_once()

    def test_feedback_candidate_q_repair_keeps_feedback_iteration_number(self) -> None:
        pipeline = self.make_pipeline()
        compile_calls: list[tuple[str, int]] = []

        def compile_side_effect(candidate):
            compile_calls.append((candidate.ssr_code, candidate.semantic_iteration))
            return failed_compile(candidate) if candidate.ssr_code == "BROKEN-I1" else successful_compile(candidate)

        pipeline._compile_and_render = Mock(side_effect=compile_side_effect)
        pipeline.semantic_verifier.verify.side_effect = [
            semantic_output(False),
            semantic_output(True),
        ]
        pipeline.visual_verifier.verify.side_effect = [
            visual_output(False),
            visual_output(True),
        ]
        pipeline.refiner.refine.return_value = generated(
            "BROKEN-I1", answer="BROKEN-I1-ANSWER", cot="BROKEN-I1-COT"
        )
        pipeline.refiner.repair_syntax.return_value = generated(
            "FIXED-I1", answer="FIXED-I1-ANSWER", cot="FIXED-I1-COT"
        )

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = pipeline.verify_and_refine("TARGET", "I0-SSR", work_dir, cot="I0-COT")

            self.assertEqual(
                compile_calls,
                [("I0-SSR", 0), ("BROKEN-I1", 1), ("FIXED-I1", 1)],
            )
            self.assertEqual(summary["semantic_iteration"], 1)
            self.assertEqual(summary["feedback_iteration_count"], 1)
            self.assertEqual(summary["syntax_repair_attempt_count"], 1)
            self.assertEqual(summary["final_round"], 2)
            self.assertEqual(
                json.loads(
                    (work_dir / "round_2" / "candidate_metadata.json").read_text(encoding="utf-8")
                )["semantic_iteration"],
                1,
            )

        pipeline.refiner.refine.assert_called_once()
        pipeline.refiner.repair_syntax.assert_called_once()
        self.assertEqual(pipeline.semantic_verifier.verify.call_count, 2)
        self.assertEqual(pipeline.visual_verifier.verify.call_count, 2)

    def test_q_repair_failure_drops_without_calling_any_verifier(self) -> None:
        pipeline = self.make_pipeline()
        pipeline._compile_and_render = Mock(side_effect=failed_compile)
        pipeline.refiner.repair_syntax.return_value = generated(
            "STILL-BROKEN", answer="STILL-BROKEN-ANSWER", cot="STILL-BROKEN-COT"
        )

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = pipeline.verify_and_refine("TARGET", "BROKEN-I0", work_dir, cot="I0-COT")

            self.assertTrue(summary["dropped"])
            self.assertEqual(summary["discard_reason"], "pattern_q_repair_failed")
            self.assertEqual(summary["syntax_repair_attempt_count"], 1)
            self.assertEqual(summary["feedback_iteration_count"], 0)
            self.assertEqual(summary["final_round"], 1)
            self.assertFalse(summary["final_verdict"]["is_correct"])
            assert_no_old_selection_artifacts(self, work_dir)

        self.assertEqual(pipeline._compile_and_render.call_count, 2)
        pipeline.refiner.repair_syntax.assert_called_once()
        pipeline.refiner.refine.assert_not_called()
        pipeline.semantic_verifier.verify.assert_not_called()
        pipeline.visual_verifier.verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
