"""BGE-M3 cosine similarity plus inverted-index full-text retrieval."""
from __future__ import annotations
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())



def build_idf(documents: Sequence[str]) -> dict[str, float]:
    doc_freq: Counter[str] = Counter()
    for text in documents:
        doc_freq.update(set(tokenize(text)))

    total = len(documents)
    return {token: math.log((1 + total) / (1 + freq)) + 1.0 for token, freq in doc_freq.items()}



def build_inverted_index(documents: Sequence[str]) -> dict[str, dict[int, float]]:
    """Build inverted index: {token: {doc_idx: term_frequency}}."""
    index: dict[str, dict[int, float]] = defaultdict(dict)
    for doc_idx, text in enumerate(documents):
        tokens = tokenize(text)
        total = len(tokens) or 1
        counts = Counter(tokens)
        for token, count in counts.items():
            index[token][doc_idx] = count / total
    return dict(index)



def search_fulltext(query: str, index: dict[str, dict[int, float]], idf: dict[str, float], num_docs: int) -> list[float]:
    """Score all documents via inverted-index lookup."""
    scores = [0.0] * num_docs
    query_tokens = tokenize(query)
    if not query_tokens:
        return scores
    for token in set(query_tokens):
        if token not in index:
            continue
        token_idf = idf.get(token, 0.0)
        for doc_idx, tf in index[token].items():
            scores[doc_idx] += tf * token_idf
    return scores



def _dense_embedding_matrix(embeddings, *, expected_rows: int | None = None):
    """Convert FlagEmbedding outputs or cached values into a dense 2D ndarray."""
    import numpy as np

    if isinstance(embeddings, dict):
        if "dense_vecs" not in embeddings:
            raise ValueError("bge-m3 output dict does not contain 'dense_vecs'")
        embeddings = embeddings["dense_vecs"]
    elif isinstance(embeddings, np.ndarray) and embeddings.dtype == object:
        if embeddings.shape == ():
            return _dense_embedding_matrix(embeddings.item(), expected_rows=expected_rows)
        if embeddings.size == 1:
            return _dense_embedding_matrix(embeddings.reshape(-1)[0], expected_rows=expected_rows)

    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D dense embedding matrix, got shape {matrix.shape}")
    if expected_rows is not None and matrix.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} embeddings, got {matrix.shape[0]}")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, np.maximum(norms, 1e-12), out=matrix, where=norms > 0)



def _minmax_normalise(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]



def sha256_file(path: Path) -> str:
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_records(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) < 3 or any(not r.get("description") or not r.get("code") for r in records):
        raise ValueError("The corpus must contain at least three non-empty description/code pairs.")
    return records


def get_encoder(model: str, revision: str, device: str = "cpu"):
    from huggingface_hub import snapshot_download
    from FlagEmbedding import BGEM3FlagModel
    # Prefer an existing local snapshot, avoiding a network request on every run.
    try:
        snapshot = snapshot_download(model, revision=revision, local_files_only=True)
    except FileNotFoundError:
        snapshot = snapshot_download(model, revision=revision)
    return BGEM3FlagModel(snapshot, use_fp16=False, devices=device)


def encode(encoder, texts: Sequence[str], batch_size: int = 16):
    return _dense_embedding_matrix(
        encoder.encode(list(texts), batch_size=batch_size, max_length=8192,
                       return_dense=True, return_sparse=False, return_colbert_vecs=False),
        expected_rows=len(texts),
    )


def validate_index(database: Path, embeddings: Path, manifest: Path, *, model: str, revision: str):
    import numpy as np
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("database_sha256") != sha256_file(database):
        raise ValueError("Corpus differs from the vector index. Run scripts/build_index.py.")
    if metadata.get("embeddings_sha256") != sha256_file(embeddings):
        raise ValueError("Vector cache checksum mismatch. Restore it or rebuild the index.")
    if metadata.get("model") != model or metadata.get("revision") != revision:
        raise ValueError("Embedding model/revision differs from the index manifest.")
    records = load_records(database)
    matrix = np.load(embeddings, allow_pickle=False)
    if matrix.shape != (len(records), 1024) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite float32 embeddings with shape (corpus rows, 1024).")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
        raise ValueError("Cached embeddings must be L2-normalized.")
    return records, matrix


def retrieve(query: str, *, database: Path, embeddings: Path, manifest: Path,
             model: str, revision: str, device: str = "cpu") -> list[dict]:
    records, matrix = validate_index(database, embeddings, manifest, model=model, revision=revision)
    encoder = get_encoder(model, revision, device)
    query_vector = encode(encoder, [query])
    documents = [record["description"] for record in records]
    vector_scores = _minmax_normalise((query_vector @ matrix.T).ravel().tolist())
    text_scores = _minmax_normalise(search_fulltext(
        query, build_inverted_index(documents), build_idf(documents + [query]), len(records)
    ))
    scores = [0.3 * v + 0.7 * t for v, t in zip(vector_scores, text_scores)]
    indices = sorted(range(len(records)), key=lambda i: scores[i], reverse=True)[:3]
    return [{**records[i], "score": scores[i], "g_final": scores[i],
             "g_vec": vector_scores[i], "g_full": text_scores[i]} for i in indices]
