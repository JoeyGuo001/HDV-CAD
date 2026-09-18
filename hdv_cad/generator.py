"""Knowledge-constrained generation with local hybrid retrieval and I0 recovery."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from .api import DEFAULT_DEEPSEEK_MODEL, call_deepseek, deepseek_message
from .config import DATA_DIR, PipelineConfig
from .io import extract_ssr_code, read_json, write_json, write_text
from .prompts import build_augmented_input, build_final_prompt
from .retrieval import retrieve, sha256_file


def generate(description: str, work_dir: Path, config: PipelineConfig) -> tuple[str, str]:
    database = DATA_DIR / "rag_database.jsonl"
    embedding_path = DATA_DIR / "rag_embeddings_bge_m3.npy"
    manifest_path = DATA_DIR / "index_manifest.json"
    knowledge_path = DATA_DIR / "Knowledge_Cons.txt"
    contract = {
        "description": description, "config": config.to_dict(),
        "database_sha256": sha256_file(database),
        "index_manifest_sha256": sha256_file(manifest_path),
        "knowledge_sha256": sha256_file(knowledge_path),
        "deepseek_model": os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL),
        "deepseek_base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    }
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    state_path = work_dir / "initial_generation.json"
    previous = read_json(state_path) if state_path.exists() else None
    if previous is not None and previous.get("fingerprint") != fingerprint:
        raise ValueError("This output directory belongs to different inputs/config. Choose a new --work-dir.")
    if previous is None and any(work_dir.iterdir()):
        raise ValueError("Output directory is not empty and has no generation checkpoint. Choose a new --work-dir.")
    out = work_dir / "round_0"
    if previous is not None and previous.get("status") == "completed":
        for name, expected in previous["artifacts"].items():
            if not (out/name).is_file() or sha256_file(out/name) != expected:
                raise ValueError(f"Initial candidate was modified: {name}. Choose a new --work-dir.")
        return (out/"ssr_code.py").read_text(), (out/"deepseek_cot.txt").read_text()
    write_json(state_path, {"fingerprint": fingerprint, "status": "running", "inputs": contract})
    write_text(work_dir / "input_description.txt", description + "\n")
    retrieval_path = work_dir / "retrieved_examples.json"
    if retrieval_path.exists():
        examples = read_json(retrieval_path)
    else:
        print("[1/3] Retrieving Top-3 examples from the local CAD corpus...", flush=True)
        examples = retrieve(description, database=database, embeddings=embedding_path,
                            manifest=manifest_path, model=config.retrieval.model,
                            revision=config.retrieval.revision, device=config.retrieval.device)
        write_json(retrieval_path, examples)
    augmented = build_augmented_input(description, examples)
    prompt = build_final_prompt(knowledge_path.read_text(encoding="utf-8"), augmented)
    messages = [{"role": "user", "content": prompt.strip() + "\n\n"
                 "Return the complete CAD command summary as executable SSR code. "
                 "End the program with `# End of code`."}]
    write_text(work_dir / "rag_augmented_input.txt", augmented)
    write_text(work_dir / "source_prompt.txt", prompt)
    write_json(out / "deepseek_messages.json", messages)
    raw_path = out / "deepseek_raw.json"
    print("[2/3] Generating initial SSR and complete CoT...", flush=True)
    if raw_path.exists():
        raw = read_json(raw_path)
    else:
        raw = call_deepseek(messages, api_key=os.environ["DEEPSEEK_API_KEY"],
                            model=contract["deepseek_model"],
                            timeout=config.generation.deepseek_timeout,
                            max_tokens=config.generation.deepseek_max_tokens,
                            temperature=config.generation.deepseek_temperature)
        write_json(raw_path, raw)
    try:
        message = deepseek_message(raw)
        answer, cot = message.get("content"), message.get("reasoning_content")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("DeepSeek returned no complete answer.")
        if not isinstance(cot, str) or not cot.strip():
            raise ValueError("DeepSeek must return reasoning_content (complete CoT). Select a reasoning-capable model.")
        code = extract_ssr_code(answer)
    except (ValueError, RuntimeError):
        # Retain malformed responses for inspection, but let the next invocation
        # request this unfinished stage again instead of replaying it forever.
        rejected = out / "invalid_initial_responses"
        rejected.mkdir(exist_ok=True)
        raw_path.replace(rejected / f"attempt_{len(list(rejected.glob('attempt_*.json'))) + 1}.json")
        raise
    write_text(out / "deepseek_answer.txt", answer)
    write_text(out / "deepseek_cot.txt", cot)
    write_text(out / "ssr_code.py", code)
    artifacts = {name: sha256_file(out/name) for name in
                 ("ssr_code.py", "deepseek_cot.txt", "deepseek_answer.txt", "deepseek_raw.json")}
    write_json(state_path, {"fingerprint": fingerprint, "status": "completed", "inputs": contract, "artifacts": artifacts})
    return code, cot
