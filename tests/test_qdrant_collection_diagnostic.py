"""Static safety checks for the shipped offline benchmark verifier."""

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = PROJECT_ROOT / "scripts" / "verify_benchmark_corpus.py"


def _verifier_tree():
    return ast.parse(VERIFIER_PATH.read_text(encoding="utf-8"))


def test_offline_benchmark_verifier_is_shipped_and_guarded():
    assert VERIFIER_PATH.is_file()
    tree = _verifier_tree()
    functions = {
        node.name for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"verify_manifest", "main"}.issubset(functions)

    main_guard_calls_main = any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
        and any(
            isinstance(value, ast.Constant) and value.value == "__main__"
            for value in node.test.comparators
        )
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "main"
            for call in ast.walk(node)
        )
        for node in tree.body
    )
    assert main_guard_calls_main


def test_offline_benchmark_verifier_has_no_provider_qdrant_or_write_operations():
    tree = _verifier_tree()
    forbidden_import_roots = {
        "qdrant_client", "google", "langchain", "openai", "requests",
        "httpx", "urllib", "sentence_transformers",
    }
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(forbidden_import_roots)

    forbidden_calls = {
        "QdrantClient", "Client", "urlopen", "request", "post", "put",
        "delete", "unlink", "write_text", "write_bytes", "mkdir", "replace",
        "rename", "rmtree", "create_collection", "upsert",
    }
    called_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)
    assert called_names.isdisjoint(forbidden_calls)

    open_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "open"
    ]
    assert open_calls
    assert all(
        call.args and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "rb"
        for call in open_calls
    )
