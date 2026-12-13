import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "evaluation" / "benchmark_corpus_manifest.json"


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    corpus_directory = PROJECT_ROOT / manifest["corpus_directory"]
    failures = []

    for entry in manifest["files"]:
        pdf_path = corpus_directory / entry["filename"]
        if not pdf_path.is_file():
            failures.append(f"MISSING: {entry['filename']}")
            continue

        actual_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        if actual_hash != entry["sha256"]:
            failures.append(
                f"CHECKSUM MISMATCH: {entry['filename']} "
                f"expected {entry['sha256']}, got {actual_hash}"
            )
        else:
            print(f"OK: {entry['filename']}")

    if failures:
        raise SystemExit("\n".join(failures))

    print(f"Verified {len(manifest['files'])} benchmark PDFs.")


if __name__ == "__main__":
    main()
