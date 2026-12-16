import asyncio
from types import SimpleNamespace

import pytest

from src.evaluation.automated_evaluator import AutomatedRAGEvaluator
from src.evaluation.evaluation_status import (
    COMPLETED, FAILED, PARTIAL, build_evaluation_summary, sanitize_error,
)
from scripts.run_rag_evaluation import build_report_payload


class FakeMetric:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error

    async def ascore(self, **kwargs):
        if self.error:
            raise self.error
        return SimpleNamespace(value=self.value)


def evaluator(metric_values):
    instance = AutomatedRAGEvaluator.__new__(AutomatedRAGEvaluator)
    instance.ragas_engine = SimpleNamespace(
        get_metric=lambda name: metric_values[name]
    )
    instance.last_metric_statuses = {}
    return instance


def run_ragas(metric_values):
    instance = evaluator(metric_values)
    scores = asyncio.run(instance.evaluate_ragas(
        question="question", answer="answer", contexts=["context"],
        reference="reference", answerable=True,
    ))
    return scores, instance.last_metric_statuses


def all_metrics(value=0.5):
    return {name: FakeMetric(value) for name in (
        "faithfulness", "answer_relevancy", "context_precision", "context_recall"
    )}


def result_with(statuses):
    return {"question_id": "Q1", "metric_statuses": statuses}


def test_all_metrics_succeed_and_legitimate_none_is_success():
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(None)
    scores, statuses = run_ragas(metrics)
    assert scores["faithfulness"] is None
    assert statuses["faithfulness"]["status"] == "success"
    assert statuses["faithfulness"]["unavailable_reason"]
    summary = build_evaluation_summary([result_with(statuses)])
    assert summary["evaluation_status"] == COMPLETED


@pytest.mark.parametrize("failed_names", [
    ("faithfulness",),
    ("faithfulness", "answer_relevancy"),
])
def test_one_or_multiple_metric_failures_are_preserved(failed_names):
    metrics = all_metrics()
    for name in failed_names:
        metrics[name] = FakeMetric(error=RuntimeError(f"{name} failed"))
    scores, statuses = run_ragas(metrics)
    assert all(scores[name] is None for name in failed_names)
    assert all(statuses[name]["status"] == "failure" for name in failed_names)
    assert statuses["context_recall"]["status"] == "success"
    summary = build_evaluation_summary([result_with(statuses)])
    assert summary["evaluation_status"] == PARTIAL
    assert summary["failed_metric_count"] == len(failed_names)


def test_all_ragas_metric_failures_produce_failed_overall_status():
    metrics = {
        name: FakeMetric(error=RuntimeError("metric failed"))
        for name in all_metrics()
    }
    _, ragas_statuses = run_ragas(metrics)
    statuses = {
        "precision@5": {"status": "success", "value": 1.0},
        "recall@5": {"status": "success", "value": 0.5},
        "mrr": {"status": "success", "value": 1.0},
        **ragas_statuses,
    }
    summary = build_evaluation_summary([result_with(statuses)])
    assert summary["evaluation_status"] == FAILED
    assert summary["metric_summary"]["precision@5"]["success_count"] == 1


def test_retrieval_metrics_survive_partial_ragas_failures():
    metrics = all_metrics()
    metrics["context_precision"] = FakeMetric(error=RuntimeError("temporary metric error"))
    scores, ragas_statuses = run_ragas(metrics)
    statuses = {
        "precision@5": {"status": "success", "value": 0.8},
        **ragas_statuses,
    }
    summary = build_evaluation_summary([result_with(statuses)])
    assert scores["faithfulness"] == 0.5
    assert summary["evaluation_status"] == PARTIAL
    assert summary["metric_summary"]["precision@5"]["status"] == "success"


def test_sanitized_error_redacts_keys_tokens_and_env_assignments():
    error = RuntimeError(
        "GOOGLE_API_KEY=secret-value sk-abcdefghijklmnop AIza12345678901234567890"
    )
    sanitized = sanitize_error(error)
    assert sanitized["type"] == "RuntimeError"
    assert "secret-value" not in sanitized["message"]
    assert "abcdefghijklmnop" not in sanitized["message"]
    assert "AIza" not in sanitized["message"]


def test_json_report_envelope_preserves_existing_result_fields():
    rows = [{"question_id": "Q1", "faithfulness": None}]
    summary = {
        "evaluation_status": PARTIAL,
        "metric_summary": {"faithfulness": {"status": "failure"}},
        "metric_failure_summaries": [],
        "successful_metric_count": 2,
        "failed_metric_count": 1,
    }
    report = build_report_payload(rows, summary)
    assert report["results"] == rows
    assert report["evaluation_status"] == PARTIAL
    assert report["results"][0]["faithfulness"] is None


def test_disabled_unsupported_and_unavailable_states_are_not_successes():
    summary = build_evaluation_summary([result_with({
        "precision@5": {
            "status": "disabled", "value": None, "attempted": False,
        },
        "future_metric": {
            "status": "unsupported", "value": None, "attempted": False,
        },
        "latency_seconds": {
            "status": "unavailable", "value": None, "attempted": False,
        },
    })])

    assert summary["evaluation_status"] == PARTIAL
    assert summary["metric_summary"]["precision@5"]["status"] == "disabled"
    assert summary["metric_summary"]["precision@5"]["success_count"] == 0
    assert summary["metric_summary"]["future_metric"]["status"] == "unsupported"
    assert summary["metric_summary"]["latency_seconds"]["status"] == "unavailable"
    assert summary["disabled_metric_count"] == 1
    assert summary["unsupported_metric_count"] == 1
    assert summary["unavailable_metric_count"] == 1


def test_unsupported_cost_tracking_does_not_fail_valid_evaluation():
    summary = build_evaluation_summary([result_with({
        "precision@5": {"status": "success", "value": 1.0, "attempted": True},
        "cost": {
            "status": "unsupported", "value": None, "attempted": False,
        },
    })])

    assert summary["evaluation_status"] == COMPLETED
    assert summary["metric_summary"]["cost"]["status"] == "unsupported"
    assert summary["metric_summary"]["cost"]["success_count"] == 0
