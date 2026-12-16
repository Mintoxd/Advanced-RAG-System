import asyncio
from types import SimpleNamespace

import pytest

import src.evaluation.automated_evaluator as evaluator_module
from src.evaluation.automated_evaluator import AutomatedRAGEvaluator
from src.evaluation.evaluation_status import build_evaluation_summary


def evaluation_record(answerable=True):
    return {
        "question_id": "Q1",
        "question": "Question?",
        "reference": "Reference",
        "relevant_sources": ["source.pdf"],
        "answerable": answerable,
        "category": "test",
        "difficulty": "easy",
    }


class FakePipeline:
    def __init__(self, answer="answer", usage=None):
        self.answer = answer
        self.usage = usage or {}
        self.questions = []

    def ask(self, *, question, **kwargs):
        self.questions.append(question)
        return {
            "answer": self.answer,
            "retrieved_contexts": ["context"],
            "retrieved_sources": [{"filename": "source.pdf"}],
            "retrieved_chunks": 1,
            "usage": self.usage,
        }


class FakeMetric:
    def __init__(self, value=0.5, error=None):
        self.value = value
        self.error = error
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(value=self.value)


class FakeRagasEngine:
    def __init__(self, metrics):
        self.metrics = metrics
        self.requested = []

    def get_metric(self, name):
        self.requested.append(name)
        return self.metrics[name]


def evaluator(config, pipeline=None):
    return AutomatedRAGEvaluator(pipeline or FakePipeline(), config=config)


def test_ragas_disabled_skips_engine_creation_and_metric_execution(monkeypatch):
    instance = evaluator({
        "enable_ragas": False,
        "ragas_metrics": ["faithfulness", "answer_relevancy"],
    })
    monkeypatch.setattr(
        instance,
        "_get_ragas_engine",
        lambda: pytest.fail("Disabled RAGAS must not initialize its engine"),
    )

    scores = asyncio.run(instance.evaluate_ragas(
        "question", "answer", ["context"], "reference", True
    ))

    assert scores["faithfulness"] is None
    assert instance.last_metric_statuses["faithfulness"]["status"] == "disabled"
    assert instance.last_metric_statuses["answer_relevancy"]["status"] == "disabled"
    assert instance.last_metric_statuses["context_precision"]["status"] == "disabled"
    assert instance.ragas_engine is None


def test_ragas_enabled_computes_only_configured_metric():
    instance = evaluator({
        "enable_ragas": True,
        "ragas_metrics": ["faithfulness"],
    })
    metric = FakeMetric()
    engine = FakeRagasEngine({"faithfulness": metric})
    instance.ragas_engine = engine

    scores = asyncio.run(instance.evaluate_ragas(
        "question", "answer", ["context"], "reference", True
    ))

    assert scores["faithfulness"] == 0.5
    assert engine.requested == ["faithfulness"]
    assert len(metric.calls) == 1
    assert instance.last_metric_statuses["answer_relevancy"]["status"] == "disabled"


def test_unknown_ragas_metric_is_unsupported_and_not_requested():
    instance = evaluator({
        "enable_ragas": True,
        "ragas_metrics": ["future_metric"],
    })
    instance._get_ragas_engine = lambda: pytest.fail(
        "Unknown-only metric selection must not initialize RAGAS"
    )

    scores = asyncio.run(instance.evaluate_ragas(
        "question", "answer", ["context"], "reference", True
    ))

    assert scores["future_metric"] is None
    assert instance.last_metric_statuses["future_metric"]["status"] == "unsupported"


def test_retrieval_disabled_does_not_calculate_retrieval_metrics(monkeypatch):
    instance = evaluator({
        "enable_ragas": False,
        "enable_retrieval_evaluation": False,
        "enable_latency_tracking": False,
        "retrieval_metrics": ["precision@5", "recall@5", "mrr"],
        "ragas_metrics": [],
    })
    monkeypatch.setattr(
        evaluator_module,
        "precision_at_k",
        lambda *args: pytest.fail("Retrieval metrics were calculated while disabled"),
    )
    monkeypatch.setattr(
        evaluator_module,
        "recall_at_k",
        lambda *args: pytest.fail("Retrieval metrics were calculated while disabled"),
    )
    monkeypatch.setattr(
        evaluator_module,
        "reciprocal_rank",
        lambda *args: pytest.fail("Retrieval metrics were calculated while disabled"),
    )

    result = asyncio.run(instance.evaluate_question(evaluation_record()))

    assert result["precision@5"] is None
    assert result["recall@5"] is None
    assert result["mrr"] is None
    assert result["metric_statuses"]["precision@5"]["status"] == "disabled"


def test_retrieval_enabled_calculates_only_configured_supported_metric():
    instance = evaluator({
        "enable_ragas": False,
        "enable_retrieval_evaluation": True,
        "enable_latency_tracking": False,
        "retrieval_metrics": ["mrr"],
        "ragas_metrics": [],
    })

    result = asyncio.run(instance.evaluate_question(evaluation_record()))

    assert result["mrr"] == 1.0
    assert result["precision@5"] is None
    assert result["recall@5"] is None
    assert result["metric_statuses"]["mrr"]["status"] == "success"
    assert result["metric_statuses"]["precision@5"]["status"] == "disabled"


def test_latency_disabled_is_none_and_cost_is_explicitly_unsupported(monkeypatch):
    pipeline = FakePipeline(usage={"input_tokens": 12, "output_tokens": 4})
    instance = evaluator({
        "enable_ragas": False,
        "enable_retrieval_evaluation": False,
        "enable_latency_tracking": False,
        "ragas_metrics": [],
        "retrieval_metrics": [],
    }, pipeline)
    monkeypatch.setattr(
        evaluator_module.time,
        "perf_counter",
        lambda: pytest.fail("Disabled latency tracking must not read the clock"),
    )

    result = asyncio.run(instance.evaluate_question(evaluation_record()))

    assert result["latency_seconds"] is None
    assert result["metric_statuses"]["latency_seconds"]["status"] == "disabled"
    assert result["metric_statuses"]["cost"]["status"] == "unsupported"
    assert result["token_usage"] == {"input_tokens": 12, "output_tokens": 4}
    assert "cost" not in result


def test_removed_cost_tracking_option_is_rejected():
    with pytest.raises(ValueError, match="Cost tracking is unsupported"):
        AutomatedRAGEvaluator(FakePipeline(), config={
            "enable_cost_tracking": True,
        })


def test_latency_enabled_records_elapsed_seconds(monkeypatch):
    instance = evaluator({
        "enable_ragas": False,
        "enable_retrieval_evaluation": False,
        "enable_latency_tracking": True,
        "ragas_metrics": [],
        "retrieval_metrics": [],
    })
    readings = iter((10.0, 10.375))
    monkeypatch.setattr(evaluator_module.time, "perf_counter", lambda: next(readings))

    result = asyncio.run(instance.evaluate_question(evaluation_record()))

    assert result["latency_seconds"] == 0.375
    assert result["metric_statuses"]["latency_seconds"]["status"] == "success"


def test_evaluation_is_sequential_and_batch_size_is_not_configured():
    pipeline = FakePipeline()
    instance = evaluator({
        "enable_ragas": False,
        "enable_retrieval_evaluation": False,
        "enable_latency_tracking": False,
        "ragas_metrics": [],
        "retrieval_metrics": [],
    }, pipeline)

    results = asyncio.run(instance.run([
        evaluation_record(),
        {**evaluation_record(), "question_id": "Q2", "question": "Second?"},
    ]))

    assert len(results) == 2
    assert pipeline.questions == ["Question?", "Second?"]
    assert "batch_size" not in instance.evaluation_config


def test_failed_metric_is_not_reported_as_success():
    instance = evaluator({
        "enable_ragas": True,
        "enable_retrieval_evaluation": False,
        "enable_latency_tracking": False,
        "ragas_metrics": ["faithfulness"],
        "retrieval_metrics": [],
    })
    instance.ragas_engine = FakeRagasEngine({
        "faithfulness": FakeMetric(error=RuntimeError("metric failed"))
    })

    result = asyncio.run(instance.evaluate_question(evaluation_record()))
    summary = build_evaluation_summary([result])

    assert result["faithfulness"] is None
    assert result["metric_statuses"]["faithfulness"]["status"] == "failure"
    assert summary["evaluation_status"] == "FAILED"
    assert summary["metric_summary"]["faithfulness"]["status"] == "failure"


def test_ragas_engine_initialization_failure_is_reported_for_selected_metrics():
    instance = evaluator({
        "enable_ragas": True,
        "ragas_metrics": ["faithfulness"],
    })
    instance._get_ragas_engine = lambda: (_ for _ in ()).throw(
        RuntimeError("provider unavailable")
    )

    scores = asyncio.run(instance.evaluate_ragas(
        "question", "answer", ["context"], "reference", True
    ))

    assert scores["faithfulness"] is None
    assert instance.last_metric_statuses["faithfulness"]["status"] == "failure"
    assert instance.last_metric_statuses["faithfulness"]["error"]["type"] == "RuntimeError"


def test_ragas_metric_selection_handles_unanswerable_context_metrics():
    instance = evaluator({
        "enable_ragas": True,
        "ragas_metrics": ["context_precision", "context_recall"],
    })
    instance._get_ragas_engine = lambda: pytest.fail(
        "Unanswerable questions must not initialize RAGAS for context metrics"
    )

    asyncio.run(instance.evaluate_ragas(
        "question", "answer", ["context"], "reference", False
    ))

    assert instance.last_metric_statuses["context_precision"]["status"] == "unavailable"
    assert instance.last_metric_statuses["context_recall"]["status"] == "unavailable"
