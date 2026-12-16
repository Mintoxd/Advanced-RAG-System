import ast
import configparser
import fnmatch
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import qdrant_client

from configs.application_config import APPLICATION_CONFIG
from configs.qdrant_config import QDRANT_CONFIG
from scripts.isolated_qdrant_test_storage import (
    IsolatedQdrantTestStorage,
    PROTECTED_COLLECTION_NAMES,
)
from src.evaluation.benchmark_validation import BENCHMARK_COLLECTION_NAME


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APPROVED_MANUAL_SCRIPTS = (
    "test_evaluation_dataset.py",
    "test_ingestion.py",
    "test_ingestion_scale.py",
)
PROTECTED_COLLECTIONS = {"advanced_rag_documents", "advanced_rag_benchmark"}


def _temp_factory_at(path, events=None):
    def create_temp_directory(prefix, dir):
        assert Path(dir).resolve() == Path(__import__("tempfile").gettempdir()).resolve()
        path.mkdir(parents=True, exist_ok=False)
        if events is not None:
            events.append(("temp_created", path.resolve()))
        return str(path)

    return create_temp_directory


class FakeQdrantClient:
    def __init__(self, events, path):
        self.events = events
        self.path = Path(path).resolve()
        self.points = {}

    def create_collection(self, collection_name, vectors_config):
        self.events.append(("create_collection", collection_name))

    def upsert(self, collection_name, points, wait):
        self.events.append(("upsert", collection_name))
        self.points.update({point.id: point for point in points})

    def delete(self, collection_name, points_selector, wait):
        ids = list(points_selector.points)
        self.events.append(("delete", collection_name, ids))
        for point_id in ids:
            self.points.pop(point_id, None)

    def close(self):
        self.events.append(("client_closed", self.path))


def test_qdrant_manual_session_uses_isolated_storage_and_only_owned_ids(
    monkeypatch, tmp_path
):
    events = []
    protected_storage = tmp_path / "real_qdrant_storage"
    protected_storage.mkdir()
    protected_sentinel = protected_storage / "keep.txt"
    protected_sentinel.write_text("protected", encoding="utf-8")
    disposable_storage = tmp_path / "isolated_qdrant_storage"
    clients = []

    def client_factory(path):
        client = FakeQdrantClient(events, path)
        clients.append(client)
        return client

    original_rmtree = shutil.rmtree

    def remove_temp(path):
        events.append(("temp_removed", Path(path).resolve()))
        original_rmtree(path)

    monkeypatch.setattr(
        "scripts.isolated_qdrant_test_storage.shutil.rmtree", remove_temp
    )
    with IsolatedQdrantTestStorage(
        vector_size=3,
        client_factory=client_factory,
        temp_directory_factory=_temp_factory_at(disposable_storage, events),
        protected_storage_path=protected_storage,
    ) as storage:
        point_id = storage.new_point_id()
        other_issued_id = storage.new_point_id()
        storage.upsert_owned([SimpleNamespace(id=point_id)])

        assert storage.collection_name not in PROTECTED_COLLECTION_NAMES
        assert storage.storage_path == disposable_storage.resolve()
        assert storage.storage_path != protected_storage.resolve()
        assert other_issued_id != point_id

    assert clients[0].points == {}
    assert events[-2][0] == "client_closed"
    assert events[-1] == ("temp_removed", disposable_storage.resolve())
    assert not disposable_storage.exists()
    assert protected_sentinel.read_text(encoding="utf-8") == "protected"
    delete_events = [event for event in events if event[0] == "delete"]
    assert delete_events == [("delete", storage.collection_name, [point_id])]


@pytest.mark.parametrize(
    "collection_name",
    ["advanced_rag_documents", "advanced_rag_benchmark"],
)
def test_qdrant_session_rejects_protected_collections_before_storage_or_client(
    collection_name, tmp_path
):
    factories_called = []

    def should_not_create_temp(**kwargs):
        factories_called.append("temp")
        raise AssertionError("temporary storage must not be allocated")

    def should_not_create_client(**kwargs):
        factories_called.append("client")
        raise AssertionError("Qdrant client must not be opened")

    session = IsolatedQdrantTestStorage(
        collection_name=collection_name,
        temp_directory_factory=should_not_create_temp,
        client_factory=should_not_create_client,
        protected_storage_path=tmp_path / "real_qdrant",
    )
    with pytest.raises(ValueError, match="protected Qdrant collection"):
        session.__enter__()

    assert factories_called == []


def test_qdrant_path_overlap_fails_before_client_creation(tmp_path):
    protected_storage = tmp_path / "real_qdrant_storage"
    protected_storage.mkdir()
    unsafe_temp_path = protected_storage / "would_be_test_storage"
    clients = []

    def should_not_create_client(**kwargs):
        clients.append(kwargs)
        raise AssertionError("Qdrant client must not be opened")

    session = IsolatedQdrantTestStorage(
        vector_size=3,
        client_factory=should_not_create_client,
        temp_directory_factory=_temp_factory_at(unsafe_temp_path),
        protected_storage_path=protected_storage,
    )
    with pytest.raises(RuntimeError, match="overlaps"):
        session.__enter__()

    assert clients == []
    assert unsafe_temp_path.exists()


def test_system_temp_inside_protected_storage_fails_before_allocation_or_client(
    monkeypatch, tmp_path
):
    protected_storage = tmp_path / "real_qdrant_storage"
    protected_storage.mkdir()
    factories_called = []

    def should_not_create_temp(**kwargs):
        factories_called.append("temp")
        raise AssertionError("temporary storage must not be allocated")

    def should_not_create_client(**kwargs):
        factories_called.append("client")
        raise AssertionError("Qdrant client must not be opened")

    monkeypatch.setattr(
        "scripts.isolated_qdrant_test_storage.tempfile.gettempdir",
        lambda: str(protected_storage),
    )
    session = IsolatedQdrantTestStorage(
        temp_directory_factory=should_not_create_temp,
        client_factory=should_not_create_client,
        protected_storage_path=protected_storage,
    )

    with pytest.raises(RuntimeError, match="System temporary storage is inside"):
        session.__enter__()

    assert factories_called == []
    assert list(protected_storage.iterdir()) == []


def test_unissued_qdrant_point_id_is_rejected_before_upsert(tmp_path):
    events = []
    protected_storage = tmp_path / "real_qdrant_storage"
    protected_storage.mkdir()
    storage_path = tmp_path / "isolated_qdrant_storage"
    storage = IsolatedQdrantTestStorage(
        vector_size=3,
        client_factory=lambda path: FakeQdrantClient(events, path),
        temp_directory_factory=_temp_factory_at(storage_path),
        protected_storage_path=protected_storage,
    )
    with storage:
        with pytest.raises(ValueError, match="issued by this test"):
            storage.upsert_owned([SimpleNamespace(id="foreign-point")])
        assert not any(event[0] == "upsert" for event in events)


def test_ingestion_scale_script_only_uses_and_cleans_its_temp_directory(tmp_path):
    scale_script = importlib.import_module("scripts.test_ingestion_scale")
    external_directory = tmp_path / "user_data"
    external_directory.mkdir()
    sentinel = external_directory / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    owned_temp_directory = tmp_path / "owned_scale_test"
    seen_paths = []

    class TemporaryDirectory:
        def __init__(self, prefix):
            assert prefix == "advanced_rag_ingestion_scale_"
            owned_temp_directory.mkdir()

        def __enter__(self):
            return str(owned_temp_directory)

        def __exit__(self, *args):
            shutil.rmtree(owned_temp_directory)
            return False

    class Pipeline:
        def process_directory(self, path):
            path = Path(path)
            seen_paths.append(path.resolve())
            assert len(list(path.glob("document_*.txt"))) == 100
            assert (path / "duplicate_document.txt").exists()
            assert (path / "corrupted_document.docx").exists()
            return {
                "successful_files": 100,
                "duplicate_files": 1,
                "empty_files": 0,
                "failed_files": 1,
                "processed_documents": list(range(100)),
                "errors": [{"filename": "corrupted_document.docx"}],
            }

    scale_script.run_scale_test(
        temporary_directory_factory=TemporaryDirectory,
        pipeline_factory=Pipeline,
    )

    assert seen_paths == [owned_temp_directory.resolve()]
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not owned_temp_directory.exists()


def test_manual_scripts_are_present_guarded_and_not_collected_by_default():
    config = configparser.ConfigParser()
    config.read(PROJECT_ROOT / "pytest.ini", encoding="utf-8")
    assert config.get("pytest", "testpaths").split() == ["tests"]

    actual_manual_scripts = sorted(
        path.name for path in (PROJECT_ROOT / "scripts").glob("test_*.py")
    )
    assert actual_manual_scripts == list(APPROVED_MANUAL_SCRIPTS)

    excluded_rules = [
        line.strip()[1:]
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("/scripts/test_")
        and line.strip().endswith(".py")
    ]
    assert len(excluded_rules) == 45
    assert len(set(excluded_rules)) == 45
    assert all(
        not (PROJECT_ROOT / "scripts" / Path(rule).name).exists()
        for rule in excluded_rules
    )

    for script_name in APPROVED_MANUAL_SCRIPTS:
        tree = ast.parse(
            (PROJECT_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        )
        has_main_guard = any(
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and any(
                isinstance(comparator, ast.Constant)
                and comparator.value == "__main__"
                for comparator in node.test.comparators
            )
            for node in ast.walk(tree)
        )
        assert has_main_guard, f"{script_name} has no __main__ guard"


def test_every_script_import_is_side_effect_free_and_provider_isolated(tmp_path):
    script_names = sorted(
        path.stem for path in (PROJECT_ROOT / "scripts").glob("*.py")
    )
    import_code = f'''\
import contextlib
import importlib
import io
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, {str(PROJECT_ROOT)!r})

def reject_init(self, *args, **kwargs):
    raise AssertionError("A provider or Qdrant client was initialized during import")

import qdrant_client
class RejectQdrantClient(qdrant_client.QdrantClient):
    __init__ = reject_init
qdrant_client.QdrantClient = RejectQdrantClient
from google import genai
class RejectGenAIClient(genai.Client):
    __init__ = reject_init
genai.Client = RejectGenAIClient
import langchain_google_genai
class RejectGoogleEmbeddings(langchain_google_genai.GoogleGenerativeAIEmbeddings):
    __init__ = reject_init
class RejectGoogleChat(langchain_google_genai.ChatGoogleGenerativeAI):
    __init__ = reject_init
langchain_google_genai.GoogleGenerativeAIEmbeddings = RejectGoogleEmbeddings
langchain_google_genai.ChatGoogleGenerativeAI = RejectGoogleChat
import sentence_transformers
class RejectCrossEncoder(sentence_transformers.CrossEncoder):
    __init__ = reject_init
sentence_transformers.CrossEncoder = RejectCrossEncoder

names = {script_names!r}
stdout = io.StringIO()
stderr = io.StringIO()
with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    for name in names:
        importlib.import_module(f"scripts.{{name}}")

assert stdout.getvalue() == "", stdout.getvalue()
assert stderr.getvalue() == "", stderr.getvalue()
assert list(Path.cwd().iterdir()) == [], list(Path.cwd().iterdir())
'''
    environment = {
        "PYTHON_DOTENV_DISABLED": "true",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(PROJECT_ROOT),
    }
    for name in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
        value = os.environ.get(name)
        if value:
            environment[name] = value

    result = subprocess.run(
        [sys.executable, "-c", import_code],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout == ""
    assert result.stderr == ""
    assert list(tmp_path.iterdir()) == []


def test_approved_ingestion_helper_is_importable():
    module = importlib.import_module("scripts.test_ingestion")
    assert callable(module.create_sample_documents)
    assert callable(module.main)


def test_evaluation_report_ignore_patterns_without_git_metadata():
    ignore_patterns = [
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    def matches_ignore_rule(path):
        normalized_path = path.replace("\\", "/")
        return any(
            fnmatch.fnmatchcase(normalized_path, pattern.lstrip("/"))
            for pattern in ignore_patterns
        )

    generated_paths = (
        "reports/evaluation/rag_evaluation_full_20261213_123456.json",
        "reports/evaluation/rag_evaluation_full_20261213_123456.csv",
        "reports/evaluation/retrieval_ab_comparison_20261213T123456_123456Z.json",
        "reports/evaluation/retrieval_ab_comparison_20261213T123456_123456Z.csv",
    )
    for path in generated_paths:
        assert matches_ignore_rule(path), f"{path} has no matching ignore rule"

    for path in (
        "reports/evaluation/retrieval_evaluation.csv",
        "reports/evaluation/reranking_evaluation.csv",
    ):
        assert matches_ignore_rule(path), f"Legacy report has no release exclusion: {path}"


def test_application_and_benchmark_collection_names_are_unchanged():
    assert APPLICATION_CONFIG["collection_name"] == "advanced_rag_documents"
    assert QDRANT_CONFIG["collection_name"] == "advanced_rag_documents"
    assert BENCHMARK_COLLECTION_NAME == "advanced_rag_benchmark"
