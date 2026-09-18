"""Check runtime and index availability before any paid model request."""
from __future__ import annotations
import importlib.util
import os
import sys
from .config import DATA_DIR, PipelineConfig
from .retrieval import validate_index


def check_environment(config: PipelineConfig, *, require_keys: bool) -> None:
    if require_keys:
        missing = []
        if not os.getenv("DEEPSEEK_API_KEY"):
            missing.append("DEEPSEEK_API_KEY")
        if not config.qwen.api_key:
            missing.append("DASHSCOPE_API_KEY (or QWEN_API_KEY)")
        if missing:
            raise RuntimeError("Set environment variables: " + ", ".join(missing))
    for module in ("numpy", "OCC", "FlagEmbedding", "torch", "PIL"):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f"Missing {module}. Install the environment described in README.md.")
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Display.OCCViewer import Viewer3d
    if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        raise RuntimeError("No X display. On headless Linux, run the command with xvfb-run -a.")
    if sys.platform == "darwin" and importlib.util.find_spec("PySide6") is None:
        raise RuntimeError("macOS offscreen rendering requires PySide6; install requirements.txt.")
    validate_index(DATA_DIR/"rag_database.jsonl", DATA_DIR/"rag_embeddings_bge_m3.npy",
                   DATA_DIR/"index_manifest.json", model=config.retrieval.model,
                   revision=config.retrieval.revision)
    if not (DATA_DIR/"Knowledge_Cons.txt").is_file():
        raise FileNotFoundError("Missing data/Knowledge_Cons.txt")
    from .rendering import _new_display
    _new_display()
