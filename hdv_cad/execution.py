"""SSR execution boundary; these checks do not score CAD semantics."""
from __future__ import annotations
import ast

ALLOWED_CALLS = {"Sketch", "Profile", "Loop", "Extrude", "Revolve"}



ALLOWED_METHODS = {
    "moveTo",
    "lineTo",
    "threePointArc",
    "circle",
    "splineTo",
    "pointTag",
    "curveTag",
    "close",
    "closeTo",
    "addLoop",
    "addProfile",
    "union",
    "cut",
    "intersect",
    "Chamfer",
    "Fillet",
    "Shell",
}



FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.With,
    ast.AsyncWith,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.Try,
    ast.Raise,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)



def assert_safe_ssr_code(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Forbidden Python syntax in SSR: {node.__class__.__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Dunder names are forbidden in SSR.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Dunder attributes are forbidden in SSR.")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in ALLOWED_CALLS:
                    raise ValueError(f"Unsupported function call: {func.id}")
            elif isinstance(func, ast.Attribute):
                if func.attr not in ALLOWED_METHODS:
                    raise ValueError(f"Unsupported method call: {func.attr}")
            else:
                raise ValueError("Dynamic function calls are forbidden in SSR.")

def check_code2json(code: str) -> dict:
    """Try converting SSR code to JSON. Returns the parsed JSON dict."""
    from hdv_cad.cad.codify.code2json import code2json

    data = code2json(code)
    if "features" not in data or "sequence" not in data:
        raise ValueError("Converted JSON is missing `features` or `sequence`.")
    return data

