import sys
import json
from pathlib import Path
from collections import Counter

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.evaluation_config import EVALUATION_CONFIG
from configs.runtime_validation import validate_evaluation_config


def test_evaluation_dataset():

    validate_evaluation_config(EVALUATION_CONFIG)

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "rag_evaluation_dataset.json"
    )

    # 1. Check whether the dataset exists
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # 2. Load JSON
    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset.get("questions", [])

    print("\n========== DATASET VALIDATION ==========")

    # 3. Validate minimum dataset size
    minimum_size = EVALUATION_CONFIG["minimum_dataset_size"]

    if len(questions) < minimum_size:
        raise AssertionError(
            f"Expected at least {minimum_size} questions, "
            f"found {len(questions)}"
        )

    print(f"Total questions: {len(questions)}")

    # 4. Validate question IDs
    question_ids = [
        question.get("id")
        for question in questions
    ]

    if len(question_ids) != len(set(question_ids)):
        raise AssertionError("Duplicate question IDs found.")

    if any(not question_id for question_id in question_ids):
        raise AssertionError("One or more questions have missing IDs.")

    print("Unique question IDs: PASSED")

    # 5. Validate required fields
    required_fields = [
        "id",
        "question",
        "reference",
        "relevant_sources",
        "category",
        "difficulty",
        "answerable"
    ]

    for question in questions:

        for field in required_fields:

            if field not in question:
                raise AssertionError(
                    f"{question.get('id', 'UNKNOWN')}: "
                    f"Missing field '{field}'"
                )

            if question[field] is None:
                raise AssertionError(
                    f"{question['id']}: "
                    f"Field '{field}' cannot be null."
                )

    print("Required fields: PASSED")

    # 6. Validate source references
    source_files = {
        "rag_foundational.pdf",
        "dense_passage_retrieval.pdf",
        "ragas_evaluation.pdf",
        "ragchecker_evaluation.pdf",
        "hyde_retrieval.pdf",
        "self_rag.pdf",
        "rag_survey.pdf",
        "qdrant_hybrid_search.pdf",
        "qdrant_reranking.pdf",
        "qdrant_text_search.pdf"
    }

    for question in questions:

        relevant_sources = question["relevant_sources"]

        if not isinstance(relevant_sources, list):
            raise AssertionError(
                f"{question['id']}: relevant_sources must be a list."
            )

        unknown_sources = set(relevant_sources) - source_files

        if unknown_sources:
            raise AssertionError(
                f"{question['id']}: Unknown sources: {unknown_sources}"
            )

        if question["answerable"] and not relevant_sources:
            raise AssertionError(
                f"{question['id']}: Answerable question "
                "must have at least one relevant source."
            )

        if not question["answerable"] and relevant_sources:
            raise AssertionError(
                f"{question['id']}: Unanswerable question "
                "must have an empty relevant_sources list."
            )

    print("Source references: PASSED")

    # 7. Validate categories
    expected_categories = {
        "basic_factual",
        "technical_explanation",
        "comparative",
        "multi_document_reasoning",
        "unanswerable"
    }

    categories = {
        question["category"]
        for question in questions
    }

    if categories != expected_categories:
        raise AssertionError(
            f"Category mismatch. Found: {categories}"
        )

    category_counts = Counter(
        question["category"]
        for question in questions
    )

    print("\nCategory distribution:")

    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count}")

    # 8. Validate difficulty
    valid_difficulties = {
        "easy",
        "medium",
        "hard"
    }

    for question in questions:

        if question["difficulty"] not in valid_difficulties:
            raise AssertionError(
                f"{question['id']}: Invalid difficulty "
                f"'{question['difficulty']}'"
            )

    print("\nDifficulty labels: PASSED")

    # 9. Validate answerability
    answerable_count = sum(
        question["answerable"]
        for question in questions
    )

    unanswerable_count = len(questions) - answerable_count

    if unanswerable_count != 3:
        raise AssertionError(
            f"Expected 3 unanswerable questions, "
            f"found {unanswerable_count}"
        )

    print(f"\nAnswerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    # 10. Final result
    print("\n========================================")
    print("EVALUATION DATASET VALIDATION PASSED!")
    print("========================================")


if __name__ == "__main__":
    test_evaluation_dataset()
