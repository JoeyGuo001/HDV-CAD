"""HDV-CAD generation feedback state machine (report Chapter 3).

Each candidate must compile and render before independent semantic and visual
verification. Pattern Q repairs once per candidate; F_call refines at most twice.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .verifiers import (
    FusionDecision,
    SemanticCodeVerifier,
    SemanticDecision,
    SeekCADVisualVerifier,
    VisualDecision,
    VisualVerifierNoSignalError,
    fuse_decisions,
)
from .api import QwenAPIClient
from .refiner import RefinementOutput, SeekCADRefiner
from .execution import assert_safe_ssr_code, check_code2json
from .rendering import render as render_stepwise, sorted_step_images
from .io import read_json, write_json, write_text
from concurrent.futures import ThreadPoolExecutor
from .schemas import VerifierVerdict


PROGRESS_FILE = "hdv_progress.json"
PROGRESS_SCHEMA_VERSION = 1
ARCHITECTURE_VERSION = "hdv_cad_v1"


@dataclass
class VerificationRun:
    """一次可渲染候选的双判别结果，或一个编译/渲染失败结果。"""

    verdict: VerifierVerdict
    output_dir: Path
    compile_report: dict[str, Any]
    semantic_decision: SemanticDecision | None = None
    visual_decision: VisualDecision | None = None
    fusion_decision: FusionDecision | None = None
    image_paths: list[Path] = field(default_factory=list)


@dataclass
class _Candidate:
    artifact_round: int
    semantic_iteration: int
    ssr_code: str
    cot: str
    answer: str
    output_dir: Path
    origin: str


class HDVCADPipeline:
    """在论文 Seek-CAD SVF 基线上并行增加一个语义代码判别器。"""

    def __init__(
        self,
        config: PipelineConfig,
        qwen_client: QwenAPIClient | None = None,
    ):
        self.config = config
        self.architecture = ARCHITECTURE_VERSION
        self.qwen_client = qwen_client or QwenAPIClient(config.qwen)
        self.semantic_verifier = SemanticCodeVerifier(self.qwen_client, config.qwen)
        self.visual_verifier = SeekCADVisualVerifier(self.qwen_client, config.qwen)
        self.refiner = SeekCADRefiner(
            timeout=config.generation.deepseek_timeout,
            max_tokens=config.generation.deepseek_max_tokens,
            temperature=config.generation.deepseek_temperature,
        )

    def verify(
        self,
        target_description: str,
        ssr_code: str,
        output_dir: Path,
        *,
        cot: str = "",
        deterministic_only: bool = False,
    ) -> VerificationRun:
        """检查并判别一个既有候选；本入口不调用 Q 或 DeepSeek 修正。"""

        candidate = _Candidate(
            artifact_round=_round_index(output_dir),
            semantic_iteration=0,
            ssr_code=ssr_code,
            cot=cot,
            answer=_existing_answer(output_dir, ssr_code),
            output_dir=output_dir,
            origin="existing_candidate",
        )
        return self._evaluate_candidate(
            target_description,
            candidate,
            deterministic_only=deterministic_only,
        )

    def verify_and_refine(
        self,
        target_description: str,
        ssr_code: str,
        work_dir: Path,
        *,
        cot: str = "",
        knowledge_path: Path | None = None,
        max_refinement_rounds: int | None = None,
    ) -> dict[str, Any]:
        """执行论文式链式反馈，并在每个候选边界持久化可恢复状态。"""

        max_rounds = (
            self.config.generation.max_refinement_rounds
            if max_refinement_rounds is None
            else int(max_refinement_rounds)
        )
        if not 0 <= max_rounds <= 2:
            raise ValueError("Seek-CAD feedback refinement rounds must be within [0, 2].")
        soft_threshold = float(self.config.generation.semantic_soft_threshold)
        if not 0.0 <= soft_threshold <= 1.0:
            raise ValueError("generation.semantic_soft_threshold must be within [0, 1].")
        q_attempts = int(self.config.generation.syntax_repair_attempts)
        if q_attempts not in {0, 1}:
            raise ValueError("generation.syntax_repair_attempts must be 0 or 1.")

        work_dir.mkdir(parents=True, exist_ok=True)
        initial_dir = work_dir / "round_0"
        initial_candidate = _Candidate(
            artifact_round=0,
            semantic_iteration=0,
            ssr_code=ssr_code,
            cot=cot,
            answer=_existing_answer(initial_dir, ssr_code),
            output_dir=initial_dir,
            origin="initial",
        )
        progress = self._load_or_initialize_progress(
            work_dir,
            target_description=target_description,
            initial_candidate=initial_candidate,
            knowledge_path=knowledge_path,
            max_rounds=max_rounds,
            soft_threshold=soft_threshold,
            q_attempts=q_attempts,
        )
        if progress.get("status") in {"completed", "discarded"}:
            existing_summary = _safe_read_json(work_dir / "hdv_summary.json")
            if existing_summary is not None:
                return existing_summary
            progress.update({"status": "running", "phase": "candidate_evaluated"})
            self._save_progress(work_dir, progress)

        while True:
            candidate = _candidate_from_reference(work_dir, progress["current_candidate"])
            phase = str(progress.get("phase", "candidate_ready"))

            if phase == "generation_pending":
                pending = _require_mapping(progress.get("pending_generation"), "pending_generation")
                generated_candidate = _recover_complete_generated_candidate(work_dir, pending)
                if generated_candidate is None:
                    generated = self.refiner.refine(
                        target_description,
                        candidate.ssr_code,
                        candidate.answer,
                        str(pending["f_call"]),
                        knowledge_path=knowledge_path,
                    )
                    generated_candidate = self._candidate_from_generation(
                        generated,
                        artifact_round=int(pending["artifact_round"]),
                        semantic_iteration=int(pending["semantic_iteration"]),
                        work_dir=work_dir,
                        origin="feedback_refinement",
                        f_call=str(pending["f_call"]),
                    )
                progress.update(
                    {
                        "current_candidate": _candidate_reference(generated_candidate),
                        "feedback_iterations": int(pending["semantic_iteration"]),
                        "phase": "candidate_ready",
                        "pending_generation": None,
                        "last_evaluation": None,
                    }
                )
                self._save_progress(work_dir, progress)
                continue

            if phase == "syntax_repair_pending":
                pending = _require_mapping(progress.get("pending_syntax_repair"), "pending_syntax_repair")
                repaired = _recover_complete_generated_candidate(work_dir, pending)
                if repaired is None:
                    generated = self.refiner.repair_syntax(
                        target_description,
                        candidate.ssr_code,
                        str(pending["initial_compile_error"]),
                        knowledge_path=knowledge_path,
                    )
                    repaired = self._candidate_from_generation(
                        generated,
                        artifact_round=int(pending["artifact_round"]),
                        semantic_iteration=int(pending["semantic_iteration"]),
                        work_dir=work_dir,
                        origin="pattern_q_repair",
                        f_call="",
                    )
                progress.update(
                    {
                        "current_candidate": _candidate_reference(repaired),
                        "syntax_repairs": int(progress.get("syntax_repairs", 0)) + 1,
                        "active_repair": {
                            "kind": "pattern_q_repair",
                            "from_round": int(pending["from_round"]),
                            "to_round": repaired.artifact_round,
                            "semantic_iteration": repaired.semantic_iteration,
                            "initial_compile_error": str(pending["initial_compile_error"]),
                        },
                        "phase": "candidate_ready",
                        "pending_syntax_repair": None,
                        "last_evaluation": None,
                    }
                )
                self._save_progress(work_dir, progress)
                continue

            if phase == "candidate_ready":
                feedback_iterations = int(progress.get("feedback_iterations", 0))
                run = self._evaluate_candidate(target_description, candidate)
                history = list(progress.get("history", []))
                active_repair = progress.get("active_repair")
                if isinstance(active_repair, dict):
                    repair_record = {
                        **active_repair,
                        "repair_succeeded": bool(run.compile_report.get("ok", False)),
                    }
                    history.append(repair_record)
                    write_json(candidate.output_dir / "pattern_q_repair_report.json", repair_record)
                    progress["active_repair"] = None

                if not run.compile_report.get("ok", False):
                    if isinstance(active_repair, dict) or q_attempts == 0:
                        history.append(_history_record(candidate, run))
                        progress.update(
                            {
                                "history": history,
                                "last_evaluation": _run_checkpoint(run),
                                "phase": "candidate_evaluated",
                            }
                        )
                        self._save_progress(work_dir, progress)
                        return self._finalize_discarded_progress(work_dir, progress, candidate, max_rounds)

                    progress.update(
                        {
                            "phase": "syntax_repair_pending",
                            "pending_syntax_repair": {
                                "artifact_round": candidate.artifact_round + 1,
                                "semantic_iteration": candidate.semantic_iteration,
                                "origin": "pattern_q_repair",
                                "from_round": candidate.artifact_round,
                                "initial_compile_error": str(
                                    run.compile_report.get("error", "compile/render failed")
                                ),
                            },
                        }
                    )
                    self._save_progress(work_dir, progress)
                    continue

                history.append(_history_record(candidate, run))
                progress.update(
                    {
                        "history": history,
                        "last_evaluation": _run_checkpoint(run),
                        "phase": "candidate_evaluated",
                    }
                )
                self._save_progress(work_dir, progress)
                continue

            if phase != "candidate_evaluated":
                raise RuntimeError(f"Unknown HDV-CAD candidate checkpoint phase: {phase}")

            evaluation = _require_mapping(progress.get("last_evaluation"), "last_evaluation")
            if not bool(evaluation.get("compile_render_ok")):
                return self._finalize_discarded_progress(work_dir, progress, candidate, max_rounds)
            fusion_data = _require_mapping(evaluation.get("fusion"), "last_evaluation.fusion")
            fusion = _fusion_from_mapping(fusion_data)
            feedback_iterations = int(progress.get("feedback_iterations", 0))
            if fusion.accept or not fusion.needs_refinement or feedback_iterations >= max_rounds:
                return self._finalize_completed_progress(
                    work_dir,
                    progress,
                    candidate,
                    fusion,
                    max_rounds,
                )

            next_iteration = feedback_iterations + 1
            progress.update(
                {
                    "phase": "generation_pending",
                    "pending_generation": {
                        "artifact_round": candidate.artifact_round + 1,
                        "semantic_iteration": next_iteration,
                        "origin": "feedback_refinement",
                        "f_call": fusion.f_call,
                    },
                }
            )
            self._save_progress(work_dir, progress)


    def _load_or_initialize_progress(
        self,
        work_dir: Path,
        *,
        target_description: str,
        initial_candidate: _Candidate,
        knowledge_path: Path | None,
        max_rounds: int,
        soft_threshold: float,
        q_attempts: int,
    ) -> dict[str, Any]:
        fingerprint = _progress_input_fingerprint(
            work_dir,
            target_description=target_description,
            ssr_code=initial_candidate.ssr_code,
            cot=initial_candidate.cot,
            knowledge_path=knowledge_path,
            config=self.config,
            max_rounds=max_rounds,
            soft_threshold=soft_threshold,
            q_attempts=q_attempts,
            architecture=self.architecture,
        )
        path = work_dir / PROGRESS_FILE
        existing = _safe_read_json(path)
        if existing is not None:
            if existing.get("schema_version") != PROGRESS_SCHEMA_VERSION:
                raise RuntimeError(
                    "Existing HDV-CAD candidate checkpoint uses an incompatible schema; "
                    "archive it or choose a new work directory."
                )
            if existing.get("architecture") != self.architecture:
                raise RuntimeError("Existing HDV-CAD candidate checkpoint belongs to another architecture.")
            if existing.get("input_fingerprint") != fingerprint:
                raise RuntimeError(
                    "Existing HDV-CAD candidate checkpoint belongs to different inputs/config; "
                    "choose a new work directory."
                )
            _candidate_from_reference(work_dir, existing["current_candidate"])
            return existing

        initial_candidate.output_dir.mkdir(parents=True, exist_ok=True)
        write_text(initial_candidate.output_dir / "ssr_code.py", initial_candidate.ssr_code)
        write_text(initial_candidate.output_dir / "deepseek_cot.txt", initial_candidate.cot)
        _write_candidate_metadata(initial_candidate)
        progress: dict[str, Any] = {
            "schema_version": PROGRESS_SCHEMA_VERSION,
            "architecture": self.architecture,
            "input_fingerprint": fingerprint,
            "status": "running",
            "phase": "candidate_ready",
            "feedback_iterations": 0,
            "syntax_repairs": 0,
            "history": [],
            "current_candidate": _candidate_reference(initial_candidate),
            "last_evaluation": None,
            "pending_generation": None,
            "pending_syntax_repair": None,
            "active_repair": None,
        }
        self._save_progress(work_dir, progress)
        return progress

    @staticmethod
    def _save_progress(work_dir: Path, progress: dict[str, Any]) -> None:
        """Atomically commit one candidate boundary or one pending API action."""

        path = work_dir / PROGRESS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def _finalize_completed_progress(
        self,
        work_dir: Path,
        progress: dict[str, Any],
        candidate: _Candidate,
        fusion: FusionDecision,
        max_rounds: int,
    ) -> dict[str, Any]:
        feedback_iterations = int(progress.get("feedback_iterations", 0))
        if fusion.accept:
            reason = fusion.reason
        elif feedback_iterations >= max_rounds:
            reason = "max_feedback_rounds_reached_keep_latest"
        else:
            reason = "verification_complete"
        evaluation = _require_mapping(progress.get("last_evaluation"), "last_evaluation")
        summary = {
            "architecture": self.architecture,
            "final_round": candidate.artifact_round,
            "semantic_iteration": candidate.semantic_iteration,
            "feedback_iteration_count": feedback_iterations,
            "refinement_attempted": feedback_iterations > 0,
            "refinement_attempt_count": feedback_iterations,
            "max_refinement_rounds": max_rounds,
            "syntax_repair_attempt_count": int(progress.get("syntax_repairs", 0)),
            "dropped": False,
            "reason": reason,
            "round_history": list(progress.get("history", [])),
            "final_ssr_code": str(candidate.output_dir / "ssr_code.py"),
            "final_candidate_dir": str(candidate.output_dir),
            "final_verdict": _require_mapping(evaluation.get("verdict"), "last_evaluation.verdict"),
        }
        write_json(work_dir / "hdv_summary.json", summary)
        progress.update({"status": "completed", "phase": "candidate_evaluated"})
        self._save_progress(work_dir, progress)
        return summary



    def _finalize_discarded_progress(
        self,
        work_dir: Path,
        progress: dict[str, Any],
        candidate: _Candidate,
        max_rounds: int,
    ) -> dict[str, Any]:
        evaluation = _require_mapping(progress.get("last_evaluation"), "last_evaluation")
        feedback_iterations = int(progress.get("feedback_iterations", 0))
        syntax_repairs = int(progress.get("syntax_repairs", 0))
        summary = {
            "architecture": self.architecture,
            "final_round": candidate.artifact_round,
            "semantic_iteration": candidate.semantic_iteration,
            "feedback_iteration_count": feedback_iterations,
            "refinement_attempted": feedback_iterations > 0,
            "refinement_attempt_count": feedback_iterations,
            "max_refinement_rounds": max_rounds,
            "syntax_repair_attempt_count": syntax_repairs,
            "dropped": True,
            "discard_reason": (
                "pattern_q_repair_failed"
                if syntax_repairs > 0
                else "compile_render_failed_without_q_repair"
            ),
            "reason": "discarded_after_compile_render_failure",
            "round_history": list(progress.get("history", [])),
            "final_ssr_code": str(candidate.output_dir / "ssr_code.py"),
            "final_candidate_dir": str(candidate.output_dir),
            "final_verdict": _require_mapping(evaluation.get("verdict"), "last_evaluation.verdict"),
        }
        write_json(work_dir / "hdv_summary.json", summary)
        progress.update({"status": "discarded", "phase": "candidate_evaluated"})
        self._save_progress(work_dir, progress)
        return summary


    def _evaluate_candidate(
        self,
        target_description: str,
        candidate: _Candidate,
        *,
        deterministic_only: bool = False,
    ) -> VerificationRun:
        output_dir = candidate.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        reuse_allowed = _candidate_metadata_matches(candidate)
        write_text(output_dir / "target_description.txt", target_description.strip() + "\n")
        write_text(output_dir / "ssr_code.py", candidate.ssr_code)
        write_text(output_dir / "deepseek_cot.txt", candidate.cot)
        if not reuse_allowed:
            _write_candidate_metadata(candidate)

        loaded_compile = (
            _load_compile_checkpoint(candidate, self.config.render_prefix)
            if reuse_allowed
            else None
        )
        if loaded_compile is None:
            compile_report, image_paths = self._compile_and_render(candidate)
            if compile_report.get("ok", False):
                compile_report = {**compile_report, "images": [str(path) for path in image_paths]}
            write_json(output_dir / "syntax_report.json", compile_report)
        else:
            compile_report, image_paths = loaded_compile
        if not compile_report.get("ok", False):
            verdict = VerifierVerdict(
                is_correct=False,
                error_type="syntax_or_reference_error",
                severity="fatal",
                evidence=[str(compile_report.get("error", "compile/render failed"))],
                confidence=1.0,
                correction_prompt="Repair the SSR with Pattern Template Q.",
                source="compile_render_gate",
                metadata={"stage": "compile_render", "discardable": True},
            )
            write_json(output_dir / "hdv_verdict.json", verdict.to_dict())
            return VerificationRun(verdict, output_dir, compile_report)

        if deterministic_only:
            verdict = VerifierVerdict(
                is_correct=True,
                severity="none",
                confidence=1.0,
                source="compile_render_only",
                metadata={"stage": "compile_render"},
            )
            write_json(output_dir / "hdv_verdict.json", verdict.to_dict())
            return VerificationRun(verdict, output_dir, compile_report, image_paths=image_paths)

        # Neither branch receives the other branch's input/output. Persist each
        # successful branch independently, including when its peer raises an error.
        semantic = _load_semantic_checkpoint(output_dir) if reuse_allowed else None
        visual = _load_visual_checkpoint(output_dir) if reuse_allowed else None

        def judge_semantic():
            output = self.semantic_verifier.verify(
                target_description, candidate.ssr_code, candidate.cot
            )
            self._write_semantic_output(output_dir, output)
            return output.decision

        def judge_visual():
            try:
                output = self.visual_verifier.verify(
                    target_description, candidate.cot, image_paths
                )
            except VisualVerifierNoSignalError as exc:
                self._write_visual_no_signal_failure(output_dir, exc)
                raise
            self._write_visual_output(output_dir, output)
            return output.decision

        with ThreadPoolExecutor(max_workers=2) as executor:
            semantic_task = executor.submit(judge_semantic) if semantic is None else None
            visual_task = executor.submit(judge_visual) if visual is None else None
            if semantic_task is not None:
                semantic = semantic_task.result()
            if visual_task is not None:
                visual = visual_task.result()
        fusion = fuse_decisions(
            semantic,
            visual,
            soft_threshold=float(self.config.generation.semantic_soft_threshold),
        )
        write_json(output_dir / "fusion_decision.json", fusion.to_dict())
        if fusion.f_call:
            write_text(output_dir / "f_call.txt", fusion.f_call + "\n")

        verdict = _verdict_from_fusion(
            semantic,
            visual,
            fusion,
            architecture=self.architecture,
        )
        write_json(output_dir / "hdv_verdict.json", verdict.to_dict())
        return VerificationRun(
            verdict,
            output_dir,
            compile_report,
            semantic_decision=semantic,
            visual_decision=visual,
            fusion_decision=fusion,
            image_paths=image_paths,
        )

    def _compile_and_render(self, candidate: _Candidate) -> tuple[dict[str, Any], list[Path]]:
        output_dir = candidate.output_dir
        candidate_json = output_dir / "candidate.json"
        image_dir = output_dir / "images"
        try:
            # code2json 使用 exec；allow-list 只是一条执行安全边界，不参与 CAD 语义判断。
            assert_safe_ssr_code(candidate.ssr_code)
            data = check_code2json(candidate.ssr_code)
            write_json(candidate_json, data)
            render_report = render_stepwise(
                candidate_json,
                image_dir,
                self.config.render_prefix,
                self.config.export_step,
            )
            step_images = sorted_step_images(image_dir, self.config.render_prefix)
            final_image = image_dir / f"{self.config.render_prefix}_final_MU.png"
            if not step_images:
                raise RuntimeError("Seek-CAD renderer produced no MI image.")
            if not final_image.is_file() or final_image.stat().st_size <= 0:
                raise RuntimeError("Seek-CAD renderer produced no MU image.")
            missing = [path for path in step_images if not path.is_file() or path.stat().st_size <= 0]
            if missing:
                raise RuntimeError(f"Seek-CAD renderer produced missing/empty MI files: {missing}")
            image_paths = [*step_images, final_image]
            report = {
                "ok": True,
                "stage": "compile_render",
                "candidate_json": str(candidate_json),
                "images": [str(path) for path in image_paths],
                "render": render_report,
            }
            write_json(output_dir / "visualize_report.json", {"ok": True, **render_report})
        except Exception as exc:
            report = {
                "ok": False,
                "stage": "compile_render",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            image_paths = []
            write_json(output_dir / "visualize_report.json", report)
        write_json(output_dir / "syntax_report.json", report)
        return report, image_paths

    def _candidate_from_generation(
        self,
        generated: RefinementOutput,
        *,
        artifact_round: int,
        semantic_iteration: int,
        work_dir: Path,
        origin: str,
        f_call: str,
    ) -> _Candidate:
        output_dir = work_dir / f"round_{artifact_round}"
        output_dir.mkdir(parents=True, exist_ok=True)
        write_text(output_dir / "deepseek_prompt_sent.txt", generated.prompt)
        write_json(output_dir / "deepseek_raw.json", generated.raw_response)
        write_text(output_dir / "deepseek_answer.txt", generated.answer)
        write_text(output_dir / "deepseek_cot.txt", generated.cot)
        write_text(output_dir / "ssr_code.py", generated.ssr_code)
        if origin == "feedback_refinement":
            write_text(output_dir / "f_call_received.txt", f_call + "\n")
        candidate = _Candidate(
            artifact_round=artifact_round,
            semantic_iteration=semantic_iteration,
            ssr_code=generated.ssr_code,
            cot=generated.cot,
            answer=generated.answer,
            output_dir=output_dir,
            origin=origin,
        )
        # Metadata is written last and acts as the commit marker for recovery after
        # a process dies between the DeepSeek response and the progress-file update.
        _write_candidate_metadata(candidate)
        return candidate

    @staticmethod
    def _write_semantic_output(output_dir: Path, output: Any) -> None:
        write_text(output_dir / "qwen_semantic_prompt.txt", output.prompt)
        write_text(output_dir / "qwen_semantic_raw_text.txt", output.raw_text)
        write_json(output_dir / "qwen_semantic_raw.json", output.raw_response)
        write_json(output_dir / "semantic_parse_audit.json", output.parse_audit)
        if output.format_repair_raw_response is not None:
            write_text(
                output_dir / "qwen_semantic_format_repair_prompt.txt",
                output.format_repair_prompt,
            )
            write_text(
                output_dir / "qwen_semantic_format_repair_raw_text.txt",
                output.format_repair_raw_text,
            )
            write_json(
                output_dir / "qwen_semantic_format_repair_raw.json",
                output.format_repair_raw_response,
            )
        write_json(output_dir / "semantic_verdict.json", output.decision.to_dict())

    @staticmethod
    def _write_visual_output(output_dir: Path, output: Any) -> None:
        write_text(output_dir / "qwen_vlm_prompt.txt", output.prompt)
        for attempt in output.no_signal_attempts:
            attempt_number = int(attempt["request_attempt"])
            stem = f"qwen_vlm_no_signal_attempt_{attempt_number:02d}"
            write_text(output_dir / f"{stem}_raw_text.txt", str(attempt["raw_text"]))
            write_json(output_dir / f"{stem}_raw.json", attempt["raw_response"])
        write_text(output_dir / "qwen_vlm_raw_text.txt", output.raw_text)
        write_json(output_dir / "qwen_vlm_raw.json", output.raw_response)
        write_json(output_dir / "visual_parse_audit.json", output.parse_audit)
        if output.format_repair_raw_response is not None:
            write_text(
                output_dir / "qwen_vlm_format_repair_prompt.txt",
                output.format_repair_prompt,
            )
            write_text(
                output_dir / "qwen_vlm_format_repair_raw_text.txt",
                output.format_repair_raw_text,
            )
            write_json(
                output_dir / "qwen_vlm_format_repair_raw.json",
                output.format_repair_raw_response,
            )
        write_json(output_dir / "qwen_vlm_verdict.json", output.decision.to_dict())

    @staticmethod
    def _write_visual_no_signal_failure(
        output_dir: Path,
        error: VisualVerifierNoSignalError,
    ) -> None:
        write_text(output_dir / "qwen_vlm_prompt.txt", error.prompt)
        audit_attempts: list[dict[str, Any]] = []
        for attempt in error.attempts:
            attempt_number = int(attempt["request_attempt"])
            stem = f"qwen_vlm_no_signal_attempt_{attempt_number:02d}"
            write_text(output_dir / f"{stem}_raw_text.txt", str(attempt["raw_text"]))
            write_json(output_dir / f"{stem}_raw.json", attempt["raw_response"])
            audit_attempts.append(
                {
                    "request_attempt": attempt_number,
                    "error": str(attempt["error"]),
                    "raw_text_bytes": len(str(attempt["raw_text"]).encode("utf-8")),
                }
            )
        write_json(
            output_dir / "visual_no_signal_failure.json",
            {
                "ok": False,
                "error": str(error),
                "vlm_request_attempts": len(error.attempts),
                "retry_budget_exhausted": True,
                "attempts": audit_attempts,
            },
        )



def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"HDV-CAD checkpoint is missing a valid {name} mapping.")
    return value


def _progress_input_fingerprint(
    work_dir: Path,
    *,
    target_description: str,
    ssr_code: str,
    cot: str,
    knowledge_path: Path | None,
    config: PipelineConfig,
    max_rounds: int,
    soft_threshold: float,
    q_attempts: int,
    architecture: str,
) -> str:
    knowledge = ""
    if knowledge_path is not None and knowledge_path.is_file():
        knowledge = knowledge_path.read_text(encoding="utf-8", errors="replace")
    contract = {
        "architecture": architecture,
        "target_sha256": _sha256_text(target_description),
        "initial_ssr_sha256": _sha256_text(ssr_code),
        "initial_cot_sha256": _sha256_text(cot),
        "knowledge_sha256": _sha256_text(knowledge) if knowledge else None,
        "config": config.to_dict(),
        "max_rounds": max_rounds,
        "soft_threshold": soft_threshold,
        "q_attempts": q_attempts,
    }
    encoded = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(encoded)


def _candidate_reference(candidate: _Candidate) -> dict[str, Any]:
    return {
        "artifact_round": candidate.artifact_round,
        "semantic_iteration": candidate.semantic_iteration,
        "origin": candidate.origin,
        "ssr_sha256": _sha256_text(candidate.ssr_code),
        "cot_sha256": _sha256_text(candidate.cot),
        "answer_sha256": _sha256_text(candidate.answer),
    }


def _candidate_from_reference(work_dir: Path, reference: Any) -> _Candidate:
    data = _require_mapping(reference, "current_candidate")
    try:
        artifact_round = int(data["artifact_round"])
        semantic_iteration = int(data["semantic_iteration"])
        origin = str(data["origin"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("HDV-CAD checkpoint contains an invalid candidate reference.") from exc
    output_dir = work_dir / f"round_{artifact_round}"
    ssr_path = output_dir / "ssr_code.py"
    cot_path = output_dir / "deepseek_cot.txt"
    if not ssr_path.is_file() or not cot_path.is_file():
        raise RuntimeError(f"Checkpointed candidate files are incomplete: {output_dir}")
    ssr_code = ssr_path.read_text(encoding="utf-8", errors="replace")
    cot = cot_path.read_text(encoding="utf-8", errors="replace")
    answer = _existing_answer(output_dir, ssr_code)
    expected = {
        "ssr_sha256": _sha256_text(ssr_code),
        "cot_sha256": _sha256_text(cot),
        "answer_sha256": _sha256_text(answer),
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Checkpointed candidate content changed after commit: {output_dir}")
    return _Candidate(
        artifact_round=artifact_round,
        semantic_iteration=semantic_iteration,
        ssr_code=ssr_code,
        cot=cot,
        answer=answer,
        output_dir=output_dir,
        origin=origin,
    )


def _candidate_metadata(candidate: _Candidate) -> dict[str, Any]:
    return {
        "artifact_round": candidate.artifact_round,
        "semantic_iteration": candidate.semantic_iteration,
        "origin": candidate.origin,
        "ssr_sha256": _sha256_text(candidate.ssr_code),
        "cot_sha256": _sha256_text(candidate.cot),
        "answer_sha256": _sha256_text(candidate.answer),
    }


def _candidate_metadata_matches(candidate: _Candidate) -> bool:
    existing = _safe_read_json(candidate.output_dir / "candidate_metadata.json")
    return existing == _candidate_metadata(candidate)


def _write_candidate_metadata(candidate: _Candidate) -> None:
    write_json(candidate.output_dir / "candidate_metadata.json", _candidate_metadata(candidate))


def _recover_complete_generated_candidate(
    work_dir: Path,
    pending: dict[str, Any],
) -> _Candidate | None:
    try:
        artifact_round = int(pending["artifact_round"])
        semantic_iteration = int(pending["semantic_iteration"])
        origin = str(pending["origin"])
    except (KeyError, TypeError, ValueError):
        return None
    output_dir = work_dir / f"round_{artifact_round}"
    required = (
        output_dir / "ssr_code.py",
        output_dir / "deepseek_cot.txt",
        output_dir / "deepseek_answer.txt",
        output_dir / "deepseek_raw.json",
        output_dir / "candidate_metadata.json",
    )
    if not all(path.is_file() for path in required) or _safe_read_json(required[3]) is None:
        return None
    ssr_code = required[0].read_text(encoding="utf-8", errors="replace")
    cot = required[1].read_text(encoding="utf-8", errors="replace")
    answer = required[2].read_text(encoding="utf-8", errors="replace")
    candidate = _Candidate(
        artifact_round=artifact_round,
        semantic_iteration=semantic_iteration,
        ssr_code=ssr_code,
        cot=cot,
        answer=answer,
        output_dir=output_dir,
        origin=origin,
    )
    return candidate if _candidate_metadata_matches(candidate) else None


def _load_compile_checkpoint(
    candidate: _Candidate,
    render_prefix: str,
) -> tuple[dict[str, Any], list[Path]] | None:
    report = _safe_read_json(candidate.output_dir / "syntax_report.json")
    if report is None or not isinstance(report.get("ok"), bool):
        return None
    if report["ok"] is False:
        return (report, []) if isinstance(report.get("error"), str) else None

    image_values = report.get("images")
    if isinstance(image_values, list) and image_values:
        image_paths = [Path(value) for value in image_values if isinstance(value, str)]
    else:
        image_dir = candidate.output_dir / "images"
        step_images = sorted_step_images(image_dir, render_prefix)
        final_image = image_dir / f"{render_prefix}_final_MU.png"
        image_paths = [*step_images, final_image] if step_images else []
    if not image_paths or not all(path.is_file() and path.stat().st_size > 0 for path in image_paths):
        return None
    return report, image_paths


def _load_semantic_checkpoint(output_dir: Path) -> SemanticDecision | None:
    data = _safe_read_json(output_dir / "semantic_verdict.json")
    if data is None:
        return None
    is_correct = data.get("is_correct")
    confidence = data.get("confidence")
    feedback = data.get("feedback")
    if (
        not isinstance(is_correct, bool)
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
        or not isinstance(feedback, str)
    ):
        return None
    return SemanticDecision(is_correct, float(confidence), feedback)


def _load_visual_checkpoint(output_dir: Path) -> VisualDecision | None:
    data = _safe_read_json(output_dir / "qwen_vlm_verdict.json")
    if data is None:
        return None
    is_correct = data.get("is_correct")
    feedback = data.get("feedback")
    if not isinstance(is_correct, bool) or not isinstance(feedback, str):
        return None
    return VisualDecision(is_correct, feedback)


def _run_checkpoint(run: VerificationRun) -> dict[str, Any]:
    return {
        "artifact_round": _round_index(run.output_dir),
        "compile_render_ok": bool(run.compile_report.get("ok", False)),
        "verdict": run.verdict.to_dict(),
        "semantic": run.semantic_decision.to_dict() if run.semantic_decision else None,
        "visual": run.visual_decision.to_dict() if run.visual_decision else None,
        "fusion": run.fusion_decision.to_dict() if run.fusion_decision else None,
    }


def _fusion_from_mapping(data: dict[str, Any]) -> FusionDecision:
    accept = data.get("accept")
    needs_refinement = data.get("needs_refinement")
    if not isinstance(accept, bool) or not isinstance(needs_refinement, bool):
        raise RuntimeError("Checkpointed fusion decision has invalid boolean fields.")
    reason = data.get("reason")
    f_call = data.get("f_call")
    if not isinstance(reason, str) or not isinstance(f_call, str):
        raise RuntimeError("Checkpointed fusion decision has invalid text fields.")
    return FusionDecision(accept, needs_refinement, reason, f_call)


def _existing_answer(output_dir: Path, ssr_code: str) -> str:
    path = output_dir / "deepseek_answer.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    return f"```python\n{ssr_code.strip()}\n```"


def _round_index(output_dir: Path) -> int:
    try:
        return int(output_dir.name.removeprefix("round_"))
    except (TypeError, ValueError):
        return 0


def _history_record(candidate: _Candidate, run: VerificationRun) -> dict[str, Any]:
    return {
        "kind": candidate.origin,
        "artifact_round": candidate.artifact_round,
        "semantic_iteration": candidate.semantic_iteration,
        "compile_render_ok": bool(run.compile_report.get("ok", False)),
        "semantic": run.semantic_decision.to_dict() if run.semantic_decision else None,
        "visual": run.visual_decision.to_dict() if run.visual_decision else None,
        "fusion": run.fusion_decision.to_dict() if run.fusion_decision else None,
    }


def _verdict_from_fusion(
    semantic: SemanticDecision,
    visual: VisualDecision,
    fusion: FusionDecision,
    *,
    architecture: str = ARCHITECTURE_VERSION,
) -> VerifierVerdict:
    evidence: list[str] = []
    if semantic.feedback:
        evidence.append(f"Semantic verifier: {semantic.feedback}")
    if visual.feedback:
        evidence.append(f"Visual verifier: {visual.feedback}")
    return VerifierVerdict(
        is_correct=fusion.accept,
        severity="none" if fusion.accept else "major",
        evidence=evidence,
        confidence=semantic.confidence,
        correction_prompt=fusion.f_call if fusion.needs_refinement else "",
        source="hdv_cad",
        metadata={
            "architecture": architecture,
            "fusion_reason": fusion.reason,
            "semantic": semantic.to_dict(),
            "visual": visual.to_dict(),
        },
    )

