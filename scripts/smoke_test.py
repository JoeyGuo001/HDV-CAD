#!/usr/bin/env python3
"""Local installation check: real retrieval, SSR compilation, MI/MU and STEP export.

This uses the hand-written example SSR and does not call or simulate model APIs.
"""
from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdv_cad.config import DATA_DIR, ROOT, PipelineConfig
from hdv_cad.io import write_json
from hdv_cad.pipeline import HDVCADPipeline
from hdv_cad.preflight import check_environment
from hdv_cad.retrieval import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT/"outputs"/"smoke")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--render-only", action="store_true", help="Check only the CAD kernel and renderer.")
    args = parser.parse_args()
    config = PipelineConfig.from_json(args.config)
    if not args.render_only:
        check_environment(config, require_keys=False)
    work_dir = args.work_dir.resolve()
    if work_dir.exists() and any(work_dir.iterdir()):
        raise SystemExit("Smoke output directory must be empty; choose a new --work-dir.")
    target = (ROOT/"examples/cylinder.txt").read_text().strip()
    examples = [] if args.render_only else retrieve(target, database=DATA_DIR/"rag_database.jsonl",
                        embeddings=DATA_DIR/"rag_embeddings_bge_m3.npy",
                        manifest=DATA_DIR/"index_manifest.json", model=config.retrieval.model,
                        revision=config.retrieval.revision, device=config.retrieval.device)
    write_json(work_dir/"retrieved_examples.json", examples)
    run = HDVCADPipeline(config).verify(target, (ROOT/"examples/cylinder.py").read_text(),
                                       work_dir/"round_0", deterministic_only=True)
    if not run.compile_report["ok"]:
        raise SystemExit(run.compile_report.get("error", "Compile/render failed"))
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Extend.DataExchange import read_step_file
    shape = read_step_file(str(work_dir/"round_0/images/candidate.step"))
    props = GProp_GProps()
    brepgprop.VolumeProperties(shape, props)
    volume = props.Mass()
    if not math.isclose(volume, math.pi * 5**2 * 10, rel_tol=1e-6):
        raise SystemExit(f"Example STEP round-trip volume mismatch: {volume}")
    from PIL import Image, ImageStat
    for path in run.image_paths:
        with Image.open(path) as image:
            if image.width < 100 or image.height < 100 or max(ImageStat.Stat(image.convert("RGB")).stddev) < 1:
                raise SystemExit(f"Empty or invalid render: {path}")
    write_json(work_dir/"smoke_summary.json", {
        "status": "passed", "retrieval_tested": not args.render_only,
        "scope": "example compilation, MI/MU and STEP round-trip" if args.render_only else "real local retrieval, example compilation, MI/MU and STEP round-trip",
        "online_models_tested": False, "retrieved_rag_ids": [r["rag_id"] for r in examples],
        "images": [str(p) for p in run.image_paths], "volume": volume,
    })
    print(f"Local smoke test passed. Online model calls were not tested.\nOutput: {work_dir}")

if __name__ == "__main__":
    main()
