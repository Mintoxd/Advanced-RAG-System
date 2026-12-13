import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient
from configs.qdrant_config import QDRANT_CONFIG
from configs.benchmark_sources import BENCHMARK_SOURCES


COLLECTION_NAME = "advanced_rag_benchmark"

MAPPING_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "source_chunk_mapping.json"
)

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_ground_truth.json"
)


def load_json(file_path):

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    print("\n" + "=" * 60)
    print("BENCHMARK STORAGE VALIDATION")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Load generated mapping files
    # --------------------------------------------------

    print("\n[1/5] Checking evaluation mapping files...")

    source_mapping = load_json(MAPPING_PATH)
    ground_truth = load_json(GROUND_TRUTH_PATH)

    expected_sources = set(BENCHMARK_SOURCES)
    expected_source_ids = set(BENCHMARK_SOURCES.values())
    assert source_mapping["total_sources"] == len(expected_sources)
    assert ground_truth["total_questions"] == 20

    print("Source mapping: VALID")
    print("Retrieval ground truth: VALID")

    # --------------------------------------------------
    # 2. Connect to Qdrant
    # --------------------------------------------------

    print("\n[2/5] Connecting to benchmark collection...")

    client = QdrantClient(
        path=QDRANT_CONFIG["storage_path"]
    )

    try:

        assert client.collection_exists(COLLECTION_NAME), (
            "Benchmark collection does not exist."
        )

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        stored_count = collection_info.points_count

        print(f"Collection: {COLLECTION_NAME}")
        print(f"Stored vectors: {stored_count}")

        assert stored_count and stored_count > 0, (
            "Benchmark collection contains no vectors."
        )

        # --------------------------------------------------
        # 3. Validate source distribution
        # --------------------------------------------------

        print("\n[3/5] Validating source distribution...")

        all_source_ids = set()
        mapping_source_counts = {}

        for source_id, details in source_mapping["sources"].items():

            assert details["filename"] == next(
                (name for name, mapped_id in BENCHMARK_SOURCES.items()
                 if mapped_id == source_id),
                None
            ), f"Unexpected source mapping: {source_id}"
            assert details["chunk_count"] > 0

            assert len(details["chunk_ids"]) == (
                details["chunk_count"]
            )

            all_source_ids.add(source_id)
            mapping_source_counts[details["filename"]] = details["chunk_count"]

            print(
                f"{source_id}: "
                f"{details['chunk_count']} chunks"
            )

        assert all_source_ids == expected_source_ids, (
            f"Unexpected source IDs: {sorted(all_source_ids)}"
        )
        assert set(mapping_source_counts) == expected_sources
        assert source_mapping["total_chunks"] == sum(mapping_source_counts.values())

        # --------------------------------------------------
        # 4. Inspect stored Qdrant records
        # --------------------------------------------------

        print("\n[4/5] Inspecting stored records...")

        records = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            records.extend(batch)
            if offset is None:
                break

        assert len(records) > 0, "No records found."
        assert len(records) == stored_count, (
            f"Scroll returned {len(records)} records but collection reports "
            f"{stored_count} points."
        )

        stored_source_counts = {}
        stored_chunk_ids = set()

        for record in records:

            payload = record.payload

            assert "content" in payload
            assert "metadata" in payload

            metadata = payload["metadata"]

            assert "source_id" in metadata
            assert "source_filename" in metadata
            assert "chunk_id" in metadata

            filename = metadata["source_filename"]
            source_id = metadata["source_id"]
            assert filename in expected_sources, (
                f"Unexpected source filename in Qdrant: {filename}"
            )
            assert BENCHMARK_SOURCES[filename] == source_id, (
                f"Source ID mismatch for {filename}: {source_id}"
            )
            stored_source_counts[filename] = (
                stored_source_counts.get(filename, 0) + 1
            )
            stored_chunk_ids.add(metadata["chunk_id"])

        assert set(stored_source_counts) == expected_sources, (
            f"Stored source filenames differ from expected sources. "
            f"Missing: {sorted(expected_sources - set(stored_source_counts))}; "
            f"unexpected: {sorted(set(stored_source_counts) - expected_sources)}"
        )
        assert stored_source_counts == mapping_source_counts, (
            "Stored per-source document counts do not match the source mapping."
        )
        assert stored_chunk_ids == {
            chunk_id
            for details in source_mapping["sources"].values()
            for chunk_id in details["chunk_ids"]
        }, "Stored chunk IDs do not match the source mapping."

        # --------------------------------------------------
        # 5. Validate retrieval ground truth
        # --------------------------------------------------

        print("\n[5/5] Validating retrieval ground truth...")

        questions = ground_truth["questions"]

        assert len(questions) == 20

        answerable_count = sum(
            question["answerable"]
            for question in questions
        )

        unanswerable_count = (
            len(questions) - answerable_count
        )

        for question in questions:

            for source_id in question["relevant_sources"]:

                assert source_id in all_source_ids, (
                    f"Unknown source ID: {source_id}"
                )

        assert answerable_count == 17
        assert unanswerable_count == 3

        print(f"Total questions: {len(questions)}")
        print(f"Answerable: {answerable_count}")
        print(f"Unanswerable: {unanswerable_count}")

        # --------------------------------------------------
        # Final result
        # --------------------------------------------------

        print("\n" + "=" * 60)
        print("BENCHMARK STORAGE VALIDATION PASSED")
        print("=" * 60)

        print(f"Verified vectors: {stored_count}")
        print(f"Verified sources: {len(all_source_ids)}")
        print(f"Verified questions: {len(questions)}")

    finally:

        client.close()


if __name__ == "__main__":
    main()
