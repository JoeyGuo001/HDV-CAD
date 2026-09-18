#!/usr/bin/env python3
"""Rebuild the full BGE-M3 index in database row order; no dataset sampling."""
from __future__ import annotations
import argparse
import json
import sys
import time
import gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdv_cad.config import DATA_DIR, ROOT, PipelineConfig
from hdv_cad.io import write_json
from hdv_cad.retrieval import encode, get_encoder, load_records, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", help="Override the configured inference device (cpu, mps, cuda:0).")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    import numpy as np
    import torch
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    config = PipelineConfig.from_json(args.config)
    if args.device:
        config.retrieval.device = args.device
    database = args.data_dir / "rag_database.jsonl"
    records = load_records(database)
    database_hash = sha256_file(database)
    import hashlib
    cache_key = hashlib.sha256((database_hash + config.retrieval.model + config.retrieval.revision).encode()).hexdigest()
    chunks_dir = ROOT / "outputs" / "index_build" / cache_key
    chunks_dir.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder(config.retrieval.model, config.retrieval.revision, config.retrieval.device)
    matrices = []
    started = time.monotonic()
    for offset in range(0, len(records), 256):
        chunk = records[offset:offset + 256]
        chunk_file = chunks_dir / f"{offset:05d}.npy"
        if chunk_file.exists():
            encoded = np.load(chunk_file, allow_pickle=False)
        else:
            batch_size = args.batch_size
            while True:
                try:
                    encoded = encode(encoder, [r["description"] for r in chunk], batch_size)
                    break
                except RuntimeError as exc:
                    if config.retrieval.device != "mps" or "out of memory" not in str(exc).lower() or batch_size == 1:
                        raise
                    gc.collect()
                    torch.mps.empty_cache()
                    batch_size = max(1, batch_size // 2)
                    print(f"Reducing MPS batch size to {batch_size}", flush=True)
            temporary_chunk = chunk_file.with_suffix(".tmp.npy")
            np.save(temporary_chunk, encoded, allow_pickle=False)
            temporary_chunk.replace(chunk_file)
        if encoded.shape != (len(chunk), 1024) or not np.isfinite(encoded).all():
            raise ValueError(f"Invalid partial index: {chunk_file}")
        matrices.append(encoded)
        if config.retrieval.device == "mps":
            torch.mps.synchronize()
            gc.collect()
            torch.mps.empty_cache()
        print(f"Encoded {min(offset + 256, len(records))}/{len(records)} descriptions ({time.monotonic()-started:.0f}s)", flush=True)
    matrix = np.concatenate(matrices)
    target = args.data_dir / "rag_embeddings_bge_m3.npy"
    temporary = target.with_suffix(".tmp.npy")
    np.save(temporary, matrix, allow_pickle=False)
    temporary.replace(target)
    write_json(args.data_dir / "index_manifest.json", {
        "schema_version": 1, "model": config.retrieval.model,
        "revision": config.retrieval.revision, "rows": len(records),
        "dimensions": 1024, "dtype": "float32", "normalized": True,
        "database_sha256": database_hash, "embeddings_sha256": sha256_file(target),
        "row_order": "Same as rag_database.jsonl; each vector encodes that row's description",
        "encoding": {"use_fp16": False, "max_length": 8192},
    })
    print(f"Saved {target}")

if __name__ == "__main__":
    main()
