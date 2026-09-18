#!/usr/bin/env python3
"""Generate one parametric CAD model using the complete HDV-CAD workflow."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from hdv_cad.config import DATA_DIR, ROOT, PipelineConfig
from hdv_cad.generator import generate
from hdv_cad.io import write_json
from hdv_cad.pipeline import HDVCADPipeline
from hdv_cad.preflight import check_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--description", help="Natural-language CAD requirement.")
    group.add_argument("--description-file", type=Path, help="UTF-8 file containing the requirement.")
    parser.add_argument("--config", type=Path, help="JSON settings; defaults to the Chapter 3 architecture.")
    parser.add_argument("--work-dir", type=Path, help="Output/checkpoint directory; reuse to resume the same sample.")
    args = parser.parse_args()
    try:
        config = PipelineConfig.from_json(args.config)
        description = (args.description if args.description is not None else args.description_file.read_text(encoding="utf-8")).strip()
        if not description:
            raise ValueError("Description must not be empty.")
        check_environment(config, require_keys=True)
        work_dir = (args.work_dir or ROOT/"outputs"/time.strftime("%Y%m%d_%H%M%S")).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        code, cot = generate(description, work_dir, config)
        write_json(work_dir/"pipeline_config.json", config.to_dict())
        print("[3/3] Compiling, rendering, running both verifiers and refining (up to two rounds)...", flush=True)
        summary = HDVCADPipeline(config).verify_and_refine(
            description, code, work_dir, cot=cot, knowledge_path=DATA_DIR/"Knowledge_Cons.txt"
        )
        if summary["dropped"]:
            status, exit_code = "dropped", 2
        elif summary["final_verdict"]["is_correct"]:
            status, exit_code = "accepted", 0
        else:
            status, exit_code = "retained_unaccepted", 0
        summary["status"] = status
        write_json(work_dir/"hdv_summary.json", summary)
        print(f"Status: {status}")
        print(f"Feedback rounds: {summary['feedback_iteration_count']}")
        print(f"Summary: {work_dir/'hdv_summary.json'}")
        print(f"SSR: {summary['final_ssr_code']}")
        if not summary["dropped"]:
            candidate = Path(summary["final_candidate_dir"])
            print(f"Final image: {candidate/'images'/f'{config.render_prefix}_final_MU.png'}")
            if config.export_step:
                print(f"STEP: {candidate/'images'/f'{config.render_prefix}.step'}")
        return exit_code
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        print(f"HDV-CAD: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
