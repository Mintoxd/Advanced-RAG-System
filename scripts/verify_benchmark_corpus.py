import hashlib
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
from configs.benchmark_sources import BENCHMARK_SOURCES


MANIFEST_PATH = PROJECT_ROOT / "data" / "evaluation" / "benchmark_corpus_manifest.json"


def verify_manifest(manifest_path=MANIFEST_PATH, project_root=PROJECT_ROOT):
    """Validate the fixed benchmark manifest and hash files incrementally."""
    manifest_path = Path(manifest_path)
    project_root = Path(project_root).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Benchmark manifest is missing or invalid JSON.") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError("Benchmark manifest must contain a files list.")

    expected_directory = (project_root / "data" / "raw" / "benchmark_corpus").resolve()
    relative_directory = manifest.get("corpus_directory")
    if not isinstance(relative_directory, str) or Path(relative_directory).is_absolute():
        raise ValueError("Manifest corpus_directory must be a safe relative path.")
    corpus_directory = (project_root / relative_directory).resolve()
    if corpus_directory != expected_directory:
        raise ValueError("Manifest corpus_directory does not match the configured benchmark input directory.")

    entries = manifest["files"]
    names = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Benchmark manifest entries must be objects.")
        filename, expected_hash = entry.get("filename"), entry.get("sha256")
        if (
            not isinstance(filename, str) or Path(filename).name != filename
            or "\\" in filename or Path(filename).suffix.lower() != ".pdf"
        ):
            raise ValueError("Benchmark manifest contains an unsafe PDF filename.")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected_hash):
            raise ValueError(f"Benchmark manifest has an invalid SHA-256 for {filename}.")
        names.append(filename)
    if len(names) != len(set(names)) or set(names) != set(BENCHMARK_SOURCES):
        raise ValueError("Benchmark manifest filenames do not match the configured source inventory.")

    verified = []
    for entry in entries:
        pdf_path = corpus_directory / entry["filename"]
        if pdf_path.resolve().parent != corpus_directory or not pdf_path.is_file():
            raise FileNotFoundError(f"Benchmark PDF is missing: {entry['filename']}")
        digest = hashlib.sha256()
        with pdf_path.open("rb") as pdf_file:
            for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest().lower() != entry["sha256"].lower():
            raise ValueError(f"Benchmark PDF checksum mismatch: {entry['filename']}")
        verified.append(pdf_path)
    return verified


def main():
    verified = verify_manifest()
    for path in verified:
        print(f"OK: {path.name}")
    print(f"Verified {len(verified)} benchmark PDFs.")


if __name__ == "__main__":
    main()
