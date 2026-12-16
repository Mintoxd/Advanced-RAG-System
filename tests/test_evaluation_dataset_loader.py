import json

import pytest

from configs.evaluation_config import EVALUATION_CONFIG
from src.evaluation.dataset_loader import EvaluationDatasetLoader


def write_dataset(path, questions):
    path.write_text(
        json.dumps({"questions": questions}),
        encoding="utf-8",
    )


def questions(count):
    return [{"id": f"Q{index}"} for index in range(count)]


def test_dataset_at_configured_minimum_loads(tmp_path, monkeypatch):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", 2)
    dataset_path = tmp_path / "dataset.json"
    write_dataset(dataset_path, questions(2))

    loader = EvaluationDatasetLoader(dataset_path)

    assert len(loader.get_all_questions()) == 2


def test_dataset_below_configured_minimum_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", 2)
    dataset_path = tmp_path / "dataset.json"
    write_dataset(dataset_path, questions(1))

    with pytest.raises(ValueError, match="at least 2 questions; found 1"):
        EvaluationDatasetLoader(dataset_path)


def test_empty_dataset_keeps_specific_validation_error(tmp_path, monkeypatch):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", 2)
    dataset_path = tmp_path / "dataset.json"
    write_dataset(dataset_path, [])

    with pytest.raises(ValueError, match="contains no questions"):
        EvaluationDatasetLoader(dataset_path)


@pytest.mark.parametrize("minimum", [0, -1, 1.5, True, "2", None])
def test_invalid_minimum_dataset_size_is_rejected(tmp_path, monkeypatch, minimum):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", minimum)
    dataset_path = tmp_path / "dataset.json"
    write_dataset(dataset_path, questions(2))

    with pytest.raises(ValueError, match="minimum dataset size must be a positive integer"):
        EvaluationDatasetLoader(dataset_path)


def test_existing_missing_file_validation_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", 1)

    with pytest.raises(FileNotFoundError, match="Evaluation dataset not found"):
        EvaluationDatasetLoader(tmp_path / "missing.json")


def test_non_list_questions_validation_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setitem(EVALUATION_CONFIG, "minimum_dataset_size", 1)
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps({"questions": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="questions must be a list"):
        EvaluationDatasetLoader(dataset_path)
