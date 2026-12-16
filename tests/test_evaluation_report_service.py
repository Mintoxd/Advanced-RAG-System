import csv
import json
from pathlib import Path

import pytest

from frontend.services.evaluation_report_service import (
    EvaluationReportService,
    ReportNotFoundError,
    ReportValidationError,
)


NORMAL_STEM = "rag_evaluation_Q01_20261212_091814"
AB_STEM = "retrieval_ab_comparison_20261213T120000_123456Z"


def normal_record(question_id="Q01"):
    return {
        "question_id": question_id,
        "question": "What is RAG?",
        "category": "fundamentals",
        "difficulty": "easy",
        "answerable": True,
        "reference": "RAG retrieves context before generation.",
        "generated_answer": "RAG retrieves context [Source: rag.pdf].",
        "relevant_sources": ["rag.pdf"],
        "retrieved_sources": ["rag.pdf"],
        "retrieved_chunks": 1,
        "retrieved_chunks_details": [{"id": "chunk-1", "score": 0.5}],
        "retrieved_contexts": ["RAG context"],
        "latency_seconds": 1.25,
        "model": "gemini-test",
        "token_usage": {"input_tokens": 10, "output_tokens": 4},
        "precision@5": 1.0,
        "recall@5": 1.0,
        "mrr": 1.0,
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 0.7,
        "context_recall": 0.6,
    }


def ab_report():
    result = {
        "question_id": "Q01",
        "question": "What is RAG?",
        "answerable": True,
        "relevant_sources": ["rag.pdf"],
        "retrieved_sources": ["rag.pdf"],
        "retrieved_chunks": [],
        "metrics": {"precision@5": 1.0, "recall@5": 1.0, "mrr": 1.0},
        "latency_seconds": 0.25,
    }
    return {
        "created_at": "2026-12-13T12:00:00+00:00",
        "collection_name": "advanced_rag_benchmark",
        "total_questions": 1,
        "summary": {
            "without_reranking": {"precision@5": 1.0},
            "with_reranking": {"precision@5": 1.0},
            "question_classifications": {"improved": [], "worsened": [], "unchanged": ["Q01"]},
        },
        "per_question": [{
            "without_reranking": result,
            "with_reranking": {**result, "latency_seconds": 0.5},
            "comparison": {
                "classification": "unchanged",
                "metric_delta_sum": 0.0,
                "relevant_sources_removed": [],
            },
        }],
    }


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def normal_csv_row():
    record = normal_record()
    json_fields = {
        "relevant_sources", "retrieved_sources", "retrieved_chunks_details",
        "retrieved_contexts", "token_usage",
    }
    return {
        key: json.dumps(value) if key in json_fields else value
        for key, value in record.items()
    }


def ab_csv_row():
    return {
        "question_id": "Q01",
        "question": "What is RAG?",
        "answerable": True,
        "relevant_sources": json.dumps(["rag.pdf"]),
        "a_retrieved_sources": json.dumps(["rag.pdf"]),
        "a_precision@5": 1.0,
        "a_recall@5": 1.0,
        "a_mrr": 1.0,
        "a_latency_seconds": 0.25,
        "b_retrieved_sources": json.dumps(["rag.pdf"]),
        "b_precision@5": 1.0,
        "b_recall@5": 1.0,
        "b_mrr": 1.0,
        "b_latency_seconds": 0.5,
        "classification": "unchanged",
        "metric_delta_sum": 0.0,
        "relevant_sources_removed": "[]",
    }


def test_load_normal_json_report(tmp_path):
    (tmp_path / f"{NORMAL_STEM}.json").write_text(
        json.dumps([normal_record()]), encoding="utf-8"
    )

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)

    assert loaded["format"] == "json"
    assert loaded["results"][0]["question_id"] == "Q01"
    assert loaded["results"][0]["token_usage"]["input_tokens"] == 10
    assert loaded["evaluation_status"] == "LEGACY_UNKNOWN"


def test_load_status_envelope_preserves_question_fields_and_diagnostics(tmp_path):
    payload = {
        "evaluation_status": "PARTIAL",
        "metric_summary": {"faithfulness": {"status": "failure", "failure_count": 1}},
        "metric_failure_summaries": [{
            "metric": "faithfulness", "question_id": "Q01",
            "error": {"type": "RuntimeError", "message": "temporary failure"},
        }],
        "successful_metric_count": 3,
        "failed_metric_count": 1,
        "disabled_metric_count": 2,
        "unsupported_metric_count": 1,
        "unavailable_metric_count": 3,
        "results": [{**normal_record(), "metric_statuses": {
            "faithfulness": {"status": "failure", "value": None},
        }}],
    }
    (tmp_path / f"{NORMAL_STEM}.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)

    assert loaded["evaluation_status"] == "PARTIAL"
    assert loaded["metric_failure_summaries"][0]["metric"] == "faithfulness"
    assert loaded["disabled_metric_count"] == 2
    assert loaded["unsupported_metric_count"] == 1
    assert loaded["unavailable_metric_count"] == 3
    assert loaded["results"][0]["faithfulness"] == normal_record()["faithfulness"]


def test_status_columns_in_csv_are_optional_and_compatible(tmp_path):
    row = normal_csv_row()
    row["evaluation_status"] = "PARTIAL"
    row["metric_statuses"] = json.dumps({
        "faithfulness": {"status": "failure", "value": None}
    })
    row["metric_failure_summary"] = json.dumps([{
        "metric": "faithfulness", "error": {"message": "temporary failure"}
    }])
    write_csv(tmp_path / f"{NORMAL_STEM}.csv", list(row), [row])

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM, "csv")

    assert loaded["evaluation_status"] == "PARTIAL"
    assert loaded["results"][0]["metric_statuses"]["faithfulness"]["status"] == "failure"
    assert loaded["metric_failure_summaries"][0]["metric"] == "faithfulness"


def test_load_normal_csv_report_and_parse_nested_fields(tmp_path):
    row = normal_csv_row()
    write_csv(tmp_path / f"{NORMAL_STEM}.csv", list(row), [row])

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)

    assert loaded["format"] == "csv"
    assert loaded["results"][0]["answerable"] is True
    assert loaded["results"][0]["relevant_sources"] == ["rag.pdf"]
    assert loaded["results"][0]["latency_seconds"] == 1.25


def test_load_historical_normal_csv_python_literal_cells(tmp_path):
    row = normal_csv_row()
    row["relevant_sources"] = "['rag.pdf']"
    row["retrieved_sources"] = "['rag.pdf']"
    row["retrieved_chunks_details"] = "[]"
    row["retrieved_contexts"] = "['RAG context']"
    write_csv(tmp_path / f"{NORMAL_STEM}.csv", list(row), [row])

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)

    assert loaded["results"][0]["retrieved_sources"] == ["rag.pdf"]


def test_pair_normal_json_and_csv_by_filename_stem(tmp_path):
    (tmp_path / f"{NORMAL_STEM}.json").write_text(
        json.dumps([normal_record()]), encoding="utf-8"
    )
    row = normal_csv_row()
    write_csv(tmp_path / f"{NORMAL_STEM}.csv", list(row), [row])

    reports = EvaluationReportService(tmp_path).list_reports()

    assert len(reports) == 1
    assert reports[0]["report_id"] == NORMAL_STEM
    assert reports[0]["files"] == {"json": f"{NORMAL_STEM}.json", "csv": f"{NORMAL_STEM}.csv"}
    assert reports[0]["status"] == "available"


@pytest.mark.parametrize(
    ("invalid_format", "valid_format"),
    [("csv", "json"), ("json", "csv")],
)
def test_paired_report_lists_valid_and_invalid_formats_as_partial(
    tmp_path, invalid_format, valid_format
):
    if valid_format == "json":
        (tmp_path / f"{NORMAL_STEM}.json").write_text(
            json.dumps([normal_record()]), encoding="utf-8"
        )
    else:
        row = normal_csv_row()
        write_csv(tmp_path / f"{NORMAL_STEM}.csv", list(row), [row])

    invalid_path = tmp_path / f"{NORMAL_STEM}.{invalid_format}"
    if invalid_format == "json":
        invalid_path.write_text("{malformed", encoding="utf-8")
    else:
        invalid_path.write_text("not,a,valid,normal,evaluation,report\n", encoding="utf-8")

    report = EvaluationReportService(tmp_path).list_reports()[0]

    assert report["report_id"] == NORMAL_STEM
    assert report["status"] == "partial"
    assert set(report["files"]) == {"json", "csv"}
    assert [error["format"] for error in report["errors"]] == [invalid_format]

    loaded = EvaluationReportService(tmp_path).load_normal_evaluation(
        NORMAL_STEM, valid_format
    )
    assert loaded["format"] == valid_format
    assert loaded["results"][0]["question_id"] == "Q01"


def test_load_ab_json_keeps_configuration_results_separate(tmp_path):
    payload = ab_report()
    (tmp_path / f"{AB_STEM}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    loaded = EvaluationReportService(tmp_path).load_ab_comparison(AB_STEM)

    assert "without_reranking" in loaded["summary"]
    assert "with_reranking" in loaded["summary"]
    assert loaded["per_question"][0]["without_reranking"]["latency_seconds"] == 0.25
    assert loaded["per_question"][0]["with_reranking"]["latency_seconds"] == 0.5


def test_load_ab_csv_report(tmp_path):
    row = ab_csv_row()
    write_csv(tmp_path / f"{AB_STEM}.csv", list(row), [row])

    loaded = EvaluationReportService(tmp_path).load_ab_comparison(AB_STEM)

    assert loaded["results"][0]["answerable"] is True
    assert loaded["results"][0]["a_retrieved_sources"] == ["rag.pdf"]
    assert loaded["results"][0]["b_latency_seconds"] == 0.5


def test_load_legacy_retrieval_csv(tmp_path):
    write_csv(tmp_path / "retrieval_evaluation.csv", [
        "Query", "Method", "Precision@5", "Recall@5", "MRR", "Retrieved Documents"
    ], [{
        "Query": "Question?", "Method": "Hybrid", "Precision@5": 0.4,
        "Recall@5": 1.0, "MRR": 1.0,
        "Retrieved Documents": "rag.pdf, other.pdf",
    }])

    loaded = EvaluationReportService(tmp_path).load_legacy_retrieval()

    assert loaded["results"] == [{
        "query": "Question?", "method": "Hybrid", "precision@5": 0.4,
        "recall@5": 1.0, "mrr": 1.0,
        "retrieved_documents": ["rag.pdf", "other.pdf"],
    }]


def test_load_legacy_reranking_csv(tmp_path):
    write_csv(tmp_path / "reranking_evaluation.csv", [
        "query", "method", "precision_at_5", "recall_at_5", "mrr", "latency_ms"
    ], [{
        "query": "Question?", "method": "Hybrid + Reranking",
        "precision_at_5": 0.2, "recall_at_5": 1.0, "mrr": 1.0,
        "latency_ms": 899.86,
    }])

    loaded = EvaluationReportService(tmp_path).load_legacy_reranking()

    assert loaded["results"][0]["precision@5"] == 0.2
    assert loaded["results"][0]["latency_ms"] == 899.86


def test_missing_and_empty_directories_list_no_reports(tmp_path):
    missing = EvaluationReportService(tmp_path / "missing")
    assert missing.list_reports() == []
    empty = EvaluationReportService(tmp_path)
    assert empty.list_reports() == []


def test_malformed_json_is_reported_without_crashing_listing(tmp_path):
    (tmp_path / f"{NORMAL_STEM}.json").write_text("{broken", encoding="utf-8")
    service = EvaluationReportService(tmp_path)

    report = service.list_reports()[0]
    assert report["status"] == "invalid"
    with pytest.raises(ReportValidationError, match="Could not read JSON"):
        service.load_normal_evaluation(NORMAL_STEM)


def test_malformed_csv_is_reported(tmp_path):
    path = tmp_path / "retrieval_evaluation.csv"
    path.write_text('Query,Method,Precision@5,Recall@5,MRR,Retrieved Documents\n"broken,Hybrid,0.2,1,1,x', encoding="utf-8")

    with pytest.raises(ReportValidationError, match="Could not read CSV"):
        EvaluationReportService(tmp_path).load_legacy_retrieval()


def test_missing_required_fields_are_rejected(tmp_path):
    record = normal_record()
    del record["question_id"]
    (tmp_path / f"{NORMAL_STEM}.json").write_text(
        json.dumps([record]), encoding="utf-8"
    )

    with pytest.raises(ReportValidationError, match="question_id"):
        EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)


@pytest.mark.parametrize("payload", [
    {"unexpected": "object"},
    "not a report",
])
def test_unsupported_normal_json_structures_are_rejected(tmp_path, payload):
    (tmp_path / f"{NORMAL_STEM}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    with pytest.raises(ReportValidationError, match="Normal evaluation JSON"):
        EvaluationReportService(tmp_path).load_normal_evaluation(NORMAL_STEM)


def test_unsupported_ab_json_structure_is_rejected(tmp_path):
    (tmp_path / f"{AB_STEM}.json").write_text(
        json.dumps({"created_at": "now", "per_question": []}), encoding="utf-8"
    )

    with pytest.raises(ReportValidationError, match="missing required fields"):
        EvaluationReportService(tmp_path).load_ab_comparison(AB_STEM)


def test_path_traversal_and_wrong_report_type_are_rejected(tmp_path):
    service = EvaluationReportService(tmp_path)
    with pytest.raises(ReportNotFoundError):
        service.load_normal_evaluation("../secret")
    with pytest.raises(ReportNotFoundError):
        service.load_normal_evaluation(str(Path("..") / "secret"))


def test_loading_reports_never_imports_evaluator_or_qdrant(monkeypatch, tmp_path):
    from frontend.services import evaluation_report_service as report_module

    (tmp_path / f"{NORMAL_STEM}.json").write_text(
        json.dumps([normal_record()]), encoding="utf-8"
    )
    original_import = __import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith(("qdrant_client", "src.generation", "src.embeddings", "scripts.run_rag_evaluation")):
            raise AssertionError(f"Forbidden import attempted: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)
    service = report_module.EvaluationReportService(tmp_path)
    assert service.load_normal_evaluation(NORMAL_STEM)["results"][0]["question_id"] == "Q01"


def test_question_level_results_and_metadata_are_available(tmp_path):
    payload = ab_report()
    (tmp_path / f"{AB_STEM}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    service = EvaluationReportService(tmp_path)

    assert service.get_report_metadata(AB_STEM)["report_type"] == "retrieval_ab_comparison"
    results = service.get_question_results(AB_STEM, "Q01")
    assert len(results) == 1
    assert "without_reranking" in results[0]
