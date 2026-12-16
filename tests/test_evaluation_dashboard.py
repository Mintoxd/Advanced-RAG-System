import builtins
import csv
import json
import math
from types import SimpleNamespace

import frontend.app as app_module
import pytest
from frontend.components import evaluation_dashboard as dashboard
from frontend.services.evaluation_report_service import EvaluationReportService


class FakeColumn:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def metric(self, label, value, **kwargs):
        self.events.append(("metric", label, value))

    def caption(self, text):
        self.events.append(("caption", text))


class FakeExpander:
    def __init__(self, label, events):
        self.label = label
        self.events = events

    def __enter__(self):
        self.events.append(("expander", self.label))
        return self

    def __exit__(self, *args):
        return False


class FakeReportService:
    def __init__(self, reports, loaded=None, metadata=None, error=None):
        self.reports = reports
        self.loaded = loaded or {}
        self.metadata = metadata or {}
        self.error = error
        self.load_calls = []

    def list_reports(self):
        return self.reports

    def get_report_metadata(self, report_id):
        return self.metadata.get(report_id, {
            "created_at": None,
            "question_count": None,
        })

    def load_normal_evaluation(self, report_id, file_format):
        self.load_calls.append(("normal", report_id, file_format))
        if self.error:
            raise self.error
        return self.loaded[report_id]

    def load_ab_comparison(self, report_id, file_format):
        self.load_calls.append(("ab", report_id, file_format))
        if self.error:
            raise self.error
        return self.loaded[report_id]

    def load_legacy_retrieval(self):
        self.load_calls.append(("legacy_retrieval",))
        return self.loaded["legacy_retrieval"]

    def load_legacy_reranking(self):
        self.load_calls.append(("legacy_reranking",))
        return self.loaded["legacy_reranking"]


def patch_streamlit(monkeypatch, *, selected_report=None, selected_format="json",
                    selected_question=0, button_clicks=None):
    events = []
    st = dashboard.st
    for name in ("title", "caption", "markdown", "info", "warning", "error", "text", "json"):
        monkeypatch.setattr(
            st, name, lambda *args, _name=name, **kwargs: events.append((_name, args))
        )
    monkeypatch.setattr(
        st,
        "columns",
        lambda count: [FakeColumn(events) for _ in range(count)],
    )
    monkeypatch.setattr(
        st,
        "metric",
        lambda label, value, **kwargs: events.append(("metric", label, value)),
    )
    monkeypatch.setattr(
        st,
        "dataframe",
        lambda data, **kwargs: events.append(("dataframe", data)),
    )
    monkeypatch.setattr(
        st,
        "expander",
        lambda label, **kwargs: FakeExpander(label, events),
    )

    def choose(label, options, **kwargs):
        options = list(options)
        key = kwargs.get("key", "")
        if label == "Historical report" and selected_report is not None:
            return selected_report
        if label == "Report format":
            return selected_format if selected_format in options else options[0]
        if "question" in label.lower() and isinstance(selected_question, int):
            return selected_question if selected_question in options else options[0]
        return options[0]

    monkeypatch.setattr(st, "selectbox", choose)
    clicks = set(button_clicks or ())
    monkeypatch.setattr(
        st,
        "button",
        lambda label, **kwargs: (
            not kwargs.get("disabled", False)
            and kwargs.get("key") in clicks
        ),
    )
    monkeypatch.setattr(st, "success", lambda message: events.append(("success", message)))
    monkeypatch.setattr(st, "spinner", lambda message: NullContext())
    monkeypatch.setattr(st, "session_state", {})
    return events


def patch_stateful_selectboxes(monkeypatch, widget_state, requested=None, observations=None):
    requested = requested or {}
    observations = observations if observations is not None else []

    def choose(label, options, **kwargs):
        options = list(options)
        key = kwargs["key"]
        current = requested.get(key, widget_state.get(key))
        selected = current if current in options else options[0]
        widget_state[key] = selected
        observations.append((label, key, options, selected))
        return selected

    monkeypatch.setattr(dashboard.st, "selectbox", choose)
    return observations


class NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def normal_report():
    first = {
        "question_id": "Q01",
        "question": "What is RAG?",
        "category": "fundamentals",
        "difficulty": "easy",
        "answerable": True,
        "generated_answer": "RAG retrieves context.",
        "reference": "RAG retrieves information before generation.",
        "retrieved_sources": ["rag.pdf"],
        "retrieved_contexts": ["Retrieved passage"],
        "latency_seconds": 1.2,
        "token_usage": {"input_tokens": 10},
        "precision@5": 1.0,
        "recall@5": 0.5,
        "mrr": 1.0,
        "faithfulness": 0.8,
        "answer_relevancy": 0.7,
        "context_precision": None,
        "context_recall": 0.6,
    }
    second = {
        "question_id": "Q02",
        "question": "What is BM25?",
        "category": "retrieval",
        "difficulty": "medium",
        "answerable": False,
        "generated_answer": "No sufficient information.",
        "reference": "Unanswerable.",
        "retrieved_sources": [],
        "retrieved_contexts": [],
        "latency_seconds": 2.0,
        "token_usage": {},
        "precision@5": None,
        "recall@5": None,
        "mrr": None,
        "faithfulness": None,
        "answer_relevancy": 0.9,
        "context_precision": None,
        "context_recall": None,
    }
    return [first, second]


def one_report(report_id="normal-run", report_type="normal_rag_evaluation", files=None, status="available"):
    return {
        "report_id": report_id,
        "report_type": report_type,
        "files": files or {"json": f"{report_id}.json"},
        "status": status,
        "question_count": 2,
        "created_at": "2026-12-12T09:18:14",
        "errors": [],
    }


def test_dashboard_renders_normal_evaluation_and_aggregates_available_metrics(monkeypatch):
    events = patch_streamlit(monkeypatch)
    report_id = "normal-run"
    service = FakeReportService(
        [one_report(report_id)],
        loaded={report_id: {"results": normal_report()}},
        metadata={report_id: {"created_at": "2026-12-12T09:18:14"}},
    )

    dashboard.render_evaluation_dashboard(service)

    assert ("metric", "Faithfulness", "0.800") in events
    assert ("metric", "Answer Relevancy", "0.800") in events
    assert ("metric", "Context Precision", "N/A") in events
    assert ("metric", "Precision@5", "1.000") in events
    assert any("Valid observations: 1" in str(event) for event in events)
    assert any("Evaluation Overview" in str(event) for event in events)
    assert service.load_calls == [("normal", report_id, "json")]


def test_dashboard_displays_partial_metrics_and_sanitized_failures(monkeypatch):
    events = patch_streamlit(monkeypatch)
    dashboard._render_normal_status({
        "evaluation_status": "PARTIAL",
        "metric_summary": {
            "faithfulness": {
                "status": "failure", "success_count": 0, "failure_count": 1,
                "unavailable_count": 1, "failures": [{
                    "question_id": "Q1",
                    "error": {"type": "RuntimeError", "message": "GOOGLE_API_KEY=secret-token"},
                }],
            },
            "precision@5": {
                "status": "success", "success_count": 1,
                "failure_count": 0, "unavailable_count": 0,
            },
        },
    })
    rendered = str(events)
    assert "PARTIAL" in rendered
    assert "1 successful, 1 failed" in rendered
    assert "secret-token" not in rendered
    assert "[REDACTED]" in rendered


def test_dashboard_displays_failed_status_and_legacy_unknown(monkeypatch):
    events = patch_streamlit(monkeypatch)
    dashboard._render_normal_status({"evaluation_status": "FAILED"})
    dashboard._render_normal_status({"results": []})
    rendered = str(events)
    assert "FAILED" in rendered
    assert "LEGACY / UNKNOWN" in rendered


def test_dashboard_reports_disabled_unsupported_and_unavailable_metrics(monkeypatch):
    events = patch_streamlit(monkeypatch)

    dashboard._render_normal_status({
        "evaluation_status": "PARTIAL",
        "metric_summary": {
            "precision@5": {
                "status": "disabled", "success_count": 0, "failure_count": 0,
                "disabled_count": 1, "unsupported_count": 0,
                "unavailable_count": 0, "failures": [],
            },
            "future_metric": {
                "status": "unsupported", "success_count": 0, "failure_count": 0,
                "disabled_count": 0, "unsupported_count": 1,
                "unavailable_count": 0, "failures": [],
            },
            "latency_seconds": {
                "status": "unavailable", "success_count": 0, "failure_count": 0,
                "disabled_count": 0, "unsupported_count": 0,
                "unavailable_count": 1, "failures": [],
            },
        },
    })

    rendered = str(events)
    assert "precision@5: disabled" in rendered
    assert "future_metric: unsupported" in rendered
    assert "latency_seconds: unavailable" in rendered
    assert "0 successful, 0 failed, 1 disabled, 1 unsupported, 1 unavailable" in rendered


def test_missing_and_all_unavailable_metrics_render_as_na(monkeypatch):
    events = patch_streamlit(monkeypatch)
    report_id = "empty-metrics"
    records = [{
        "question_id": "Q01",
        "question": "Example?",
        "answerable": True,
        "generated_answer": "Answer",
        "reference": "Reference",
        "retrieved_sources": [],
        "retrieved_contexts": [],
    }]
    service = FakeReportService(
        [one_report(report_id)],
        loaded={report_id: {"results": records}},
    )

    dashboard.render_evaluation_dashboard(service)

    assert ("metric", "Faithfulness", "N/A") in events
    assert ("metric", "Precision@5", "N/A") in events
    assert any("Valid observations: 0" in str(event) for event in events)


def test_empty_normal_results_show_empty_state_and_keep_report_metadata(monkeypatch):
    events = patch_streamlit(monkeypatch)
    report_id = "empty-normal"
    created_at = "2026-12-14T10:30:00Z"
    service = FakeReportService(
        [one_report(report_id)],
        loaded={report_id: {"results": [], "evaluation_status": "COMPLETED"}},
        metadata={report_id: {"created_at": created_at}},
    )

    dashboard.render_evaluation_dashboard(service)

    rendered = str(events)
    assert "This evaluation report contains no question results." in rendered
    assert ("metric", "Evaluation timestamp", created_at) in events
    assert ("metric", "Evaluated questions", "0") in events
    assert ("metric", "Faithfulness", "N/A") in events
    assert any("Valid observations: 0" in str(event) for event in events)
    assert not any(event[0] == "error" for event in events)
    assert service.load_calls == [("normal", report_id, "json")]


def test_empty_ab_results_show_empty_state_and_keep_summary_and_metadata(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="empty-ab")
    report_id = "empty-ab"
    created_at = "2026-12-14T11:45:00Z"
    payload = {
        "created_at": created_at,
        "summary": {
            "without_reranking": {
                "precision@5": 0.75,
                "recall@5": 0.5,
                "mrr": 0.25,
                "average_latency_seconds": 0.2,
            },
            "with_reranking": {
                "precision@5": 0.8,
                "recall@5": 0.6,
                "mrr": 0.4,
                "average_latency_seconds": 0.3,
            },
        },
        "per_question": [],
    }
    service = FakeReportService(
        [one_report(report_id, "retrieval_ab_comparison")],
        loaded={report_id: payload},
        metadata={report_id: {"created_at": created_at}},
    )

    dashboard.render_evaluation_dashboard(service)

    rendered = str(events)
    assert "This A/B report contains no question-level results." in rendered
    assert ("metric", "Evaluation timestamp", created_at) in events
    assert ("metric", "Evaluated questions", "0") in events
    comparison_table = next(
        event[1] for event in events
        if event[0] == "dataframe" and event[1]
        and event[1][0].get("Metric") == "Precision@5"
    )
    precision = next(row for row in comparison_table if row["Metric"] == "Precision@5")
    assert precision["Without reranking"] == "0.750"
    assert precision["With reranking"] == "0.800"
    assert precision["Valid observations"] == "Stored summary"
    assert not any(event[0] == "error" for event in events)
    assert service.load_calls == [("ab", report_id, "json")]


def test_metric_aggregation_ignores_invalid_and_non_finite_values(monkeypatch):
    events = patch_streamlit(monkeypatch)
    records = [
        {"score": 1},
        {"score": 0.5},
        {"score": True},
        {"score": False},
        {"score": "0.85"},
        {"score": "invalid"},
        {"score": math.nan},
        {"score": math.inf},
        {"score": -math.inf},
        {"score": None},
    ]

    dashboard._render_metric_cards(records, (("Score", "score"),), "test")

    assert ("metric", "Score", "0.750") in events
    assert ("caption", ("Valid observations: 2",)) in events


def test_metric_aggregation_shows_na_when_all_values_are_invalid(monkeypatch):
    events = patch_streamlit(monkeypatch)
    records = [
        {"score": True},
        {"score": False},
        {"score": "0.85"},
        {"score": "invalid"},
        {"score": math.nan},
        {"score": math.inf},
        {"score": -math.inf},
        {"score": None},
    ]

    dashboard._render_metric_cards(records, (("Score", "score"),), "test")

    assert ("metric", "Score", "N/A") in events
    assert ("caption", ("Valid observations: 0",)) in events


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1.0),
        (0.85, 0.85),
        (True, None),
        (False, None),
        ("0.85", None),
        ("invalid", None),
        (math.nan, None),
        (math.inf, None),
        (-math.inf, None),
        (None, None),
    ],
)
def test_number_or_none_accepts_only_finite_non_boolean_numbers(value, expected):
    assert dashboard._number_or_none(value) == expected


@pytest.mark.parametrize(
    "invalid_summary_value",
    [True, False, "0.95", "invalid", math.nan, math.inf, -math.inf, None],
)
def test_ab_aggregation_recomputes_when_stored_summary_is_invalid(invalid_summary_value):
    report = {
        "summary": {
            "without_reranking": {"precision@5": invalid_summary_value},
        },
        "per_question": [
            {
                "without_reranking": {
                    "answerable": True,
                    "metrics": {"precision@5": 0.6},
                    "latency_seconds": 0.2,
                },
            },
            {
                "without_reranking": {
                    "answerable": True,
                    "metrics": {"precision@5": 0.8},
                    "latency_seconds": 0.4,
                },
            },
        ],
    }

    assert dashboard._ab_aggregate(report, "without_reranking")["precision@5"] == (0.7, 2)


def test_ab_aggregation_preserves_valid_stored_summary_value():
    report = {
        "summary": {"without_reranking": {"precision@5": 0.95}},
        "per_question": [{
            "without_reranking": {
                "answerable": True,
                "metrics": {"precision@5": 0.6},
                "latency_seconds": 0.2,
            },
        }],
    }

    assert dashboard._ab_aggregate(report, "without_reranking")["precision@5"] == (0.95, None)


def test_dashboard_handles_missing_question_fields_and_inspection(monkeypatch):
    events = patch_streamlit(monkeypatch)
    report_id = "sparse-run"
    records = [{
        "question_id": "Q01",
        "question": "Sparse question?",
        "answerable": True,
        "generated_answer": "Generated answer text",
        "reference": "Reference text",
        "retrieved_sources": ["source.pdf"],
        "retrieved_contexts": ["Context passage"],
        "latency_seconds": 0.5,
        "token_usage": {"input_tokens": 3},
    }]
    service = FakeReportService(
        [one_report(report_id)],
        loaded={report_id: {"results": records}},
    )

    dashboard.render_evaluation_dashboard(service)

    assert any("Generated answer text" in str(event) for event in events)
    assert any("Reference text" in str(event) for event in events)
    assert any("Context passage" in str(event) for event in events)
    assert any("source.pdf" in str(event) for event in events)
    assert any("Category" in str(event) and "N/A" in str(event) for event in events)
    assert any("Question details: Q01" in str(event) for event in events)


def test_ab_json_report_renders_configurations_and_keeps_latency_separate(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="ab-run")
    pair = {
        "without_reranking": {
            "question_id": "Q01", "question": "Question?", "answerable": True,
            "retrieved_sources": ["a.pdf"], "retrieved_chunks": [],
            "metrics": {"precision@5": 0.4, "recall@5": 0.8, "mrr": 1.0},
            "latency_seconds": 0.2,
        },
        "with_reranking": {
            "question_id": "Q01", "question": "Question?", "answerable": True,
            "retrieved_sources": ["a.pdf"], "retrieved_chunks": [],
            "metrics": {"precision@5": 0.6, "recall@5": 0.8, "mrr": 1.0},
            "latency_seconds": 0.5,
        },
        "comparison": {"classification": "improved"},
    }
    payload = {
        "created_at": "2026-12-13T12:00:00Z",
        "collection_name": "advanced_rag_benchmark",
        "total_questions": 1,
        "summary": {
            "without_reranking": {
                "precision@5": 0.4, "recall@5": 0.8, "mrr": 1.0,
                "average_latency_seconds": 0.2,
            },
            "with_reranking": {
                "precision@5": 0.6, "recall@5": 0.8, "mrr": 1.0,
                "average_latency_seconds": 0.5,
            },
            "question_classifications": {"improved": ["Q01"]},
        },
        "per_question": [pair],
    }
    service = FakeReportService(
        [one_report("ab-run", "retrieval_ab_comparison")],
        loaded={"ab-run": payload},
        metadata={"ab-run": {"created_at": payload["created_at"]}},
    )

    dashboard.render_evaluation_dashboard(service)

    assert any("Without reranking" in str(event) for event in events)
    assert any("With reranking" in str(event) for event in events)
    assert any("0.400" in str(event) and "0.600" in str(event) for event in events)
    assert any("not comparable to full RAG" in str(event) for event in events)
    assert service.load_calls == [("ab", "ab-run", "json")]


def test_ab_csv_report_aggregates_answerable_metrics_and_all_latencies(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="ab-csv", selected_format="csv")
    service = FakeReportService(
        [one_report("ab-csv", "retrieval_ab_comparison", files={"csv": "ab-csv.csv"})],
        loaded={"ab-csv": {"results": [
            {
                "question_id": "Q01", "question": "Answerable?", "answerable": True,
                "a_precision@5": 0.4, "a_recall@5": 1.0, "a_mrr": 1.0,
                "a_latency_seconds": 0.2, "b_precision@5": 0.6,
                "b_recall@5": 1.0, "b_mrr": 1.0, "b_latency_seconds": 0.4,
            },
            {
                "question_id": "Q02", "question": "Unanswerable?", "answerable": False,
                "a_precision@5": None, "a_recall@5": None, "a_mrr": None,
                "a_latency_seconds": 0.3, "b_precision@5": None,
                "b_recall@5": None, "b_mrr": None, "b_latency_seconds": 0.5,
            },
        ]}},
    )

    dashboard.render_evaluation_dashboard(service)

    assert any(
        "Average retrieval latency" in str(event)
        and "0.250" in str(event)
        and "0.450" in str(event)
        for event in events
    )
    assert any("Valid observations" in str(event) and "1/1" in str(event) for event in events)
    assert service.load_calls == [("ab", "ab-csv", "csv")]


def test_ab_dashboard_prefers_stored_summary_and_separately_recomputes_metrics_and_latency(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="ab-mixed")

    def result(question_id, answerable, precision, latency):
        return {
            "question_id": question_id,
            "question": f"Question {question_id}?",
            "answerable": answerable,
            "retrieved_sources": [],
            "metrics": {"precision@5": precision, "recall@5": precision},
            "latency_seconds": latency,
        }

    rows = [
        (True, 0.4, 0.1),
        (True, "0.8", 0.3),
        (True, 0.8, 0.5),
        (False, 1.0, 0.7),
        (True, None, None),
        (True, None, "invalid"),
        (True, None, True),
        (True, None, math.nan),
        (True, None, math.inf),
        (True, None, -math.inf),
    ]
    pairs = []
    for index, (answerable, a_precision, a_latency) in enumerate(rows, start=1):
        a = result(f"Q{index:02}", answerable, a_precision, a_latency)
        b = result(
            f"Q{index:02}", answerable,
            [0.2, True, 0.6, 1.0][index - 1] if index <= 4 else None,
            [0.2, 0.4, 0.6, 0.8][index - 1] if index <= 4 else None,
        )
        pairs.append({
            "without_reranking": a,
            "with_reranking": b,
            "comparison": {"classification": "unchanged"},
        })

    report_id = "ab-mixed"
    payload = {
        "summary": {
            "without_reranking": {"precision@5": 0.95},
            "with_reranking": {},
        },
        "per_question": pairs,
    }
    service = FakeReportService(
        [one_report(report_id, "retrieval_ab_comparison")],
        loaded={report_id: payload},
    )

    dashboard.render_evaluation_dashboard(service)

    comparison_table = next(
        event[1] for event in events
        if event[0] == "dataframe" and event[1]
        and event[1][0].get("Metric") == "Precision@5"
    )
    precision = next(row for row in comparison_table if row["Metric"] == "Precision@5")
    recall = next(row for row in comparison_table if row["Metric"] == "Recall@5")
    latency = next(
        row for row in comparison_table
        if row["Metric"] == "Average retrieval latency (seconds)"
    )
    assert precision["Without reranking"] == "0.950"
    assert precision["With reranking"] == "0.400"
    assert precision["Valid observations"] == "Stored summary"
    assert recall["Without reranking"] == "0.600"
    assert recall["With reranking"] == "0.400"
    assert recall["Valid observations"] == "2/2"
    assert latency["Without reranking"] == "0.400"
    assert latency["With reranking"] == "0.500"
    assert latency["Valid observations"] == "4/4"
    assert service.load_calls == [("ab", report_id, "json")]


def test_ab_dashboard_with_zero_answerable_questions_shows_na_and_zero_counts(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="ab-unanswerable")
    pairs = []
    for index, latency in enumerate((0.2, 0.4), start=1):
        result = {
            "question_id": f"Q{index:02}",
            "question": "Unanswerable?",
            "answerable": False,
            "retrieved_sources": [],
            "metrics": {"precision@5": 1.0, "recall@5": 0.8, "mrr": 0.5},
            "latency_seconds": latency,
        }
        pairs.append({
            "without_reranking": result,
            "with_reranking": {**result, "latency_seconds": latency + 0.1},
            "comparison": {"classification": "unchanged"},
        })
    report_id = "ab-unanswerable"
    service = FakeReportService(
        [one_report(report_id, "retrieval_ab_comparison")],
        loaded={report_id: {"summary": {}, "per_question": pairs}},
    )

    dashboard.render_evaluation_dashboard(service)

    comparison_table = next(
        event[1] for event in events
        if event[0] == "dataframe" and event[1]
        and event[1][0].get("Metric") == "Precision@5"
    )
    precision = next(row for row in comparison_table if row["Metric"] == "Precision@5")
    latency = next(
        row for row in comparison_table
        if row["Metric"] == "Average retrieval latency (seconds)"
    )
    assert precision["Without reranking"] == "N/A"
    assert precision["With reranking"] == "N/A"
    assert precision["Valid observations"] == "0/0"
    assert latency["Without reranking"] == "0.300"
    assert latency["With reranking"] == "0.400"
    assert latency["Valid observations"] == "2/2"
    assert not any(event[0] == "error" for event in events)


def test_empty_report_directory_shows_empty_state(monkeypatch):
    events = patch_streamlit(monkeypatch)
    service = FakeReportService([])

    dashboard.render_evaluation_dashboard(service)

    assert any("No historical evaluation reports" in str(event) for event in events)


def test_dashboard_renders_valid_format_from_partial_report(tmp_path, monkeypatch):
    report_id = "rag_evaluation_Q01_20261212_091814"
    record = {
        "question_id": "Q01",
        "question": "What is RAG?",
        "answerable": True,
        "reference": "RAG retrieves context.",
        "generated_answer": "RAG retrieves context before generation.",
        "relevant_sources": ["rag.pdf"],
        "retrieved_sources": ["rag.pdf"],
        "latency_seconds": 1.25,
    }

    def write_valid_report(file_format):
        path = tmp_path / f"{report_id}.{file_format}"
        if file_format == "json":
            path.write_text(json.dumps([record]), encoding="utf-8")
        else:
            with path.open("w", encoding="utf-8", newline="") as report_file:
                writer = csv.DictWriter(report_file, fieldnames=list(record))
                writer.writeheader()
                writer.writerow(record)

    for valid_format, malformed_format in (("json", "csv"), ("csv", "json")):
        for path in tmp_path.iterdir():
            path.unlink()
        write_valid_report(valid_format)
        malformed = tmp_path / f"{report_id}.{malformed_format}"
        malformed.write_text(
            "{malformed" if malformed_format == "json" else "invalid,csv,columns\n",
            encoding="utf-8",
        )
        report = EvaluationReportService(tmp_path).list_reports()[0]
        assert report["status"] == "partial"
        assert set(report["files"]) == {"json", "csv"}
        assert [error["format"] for error in report["errors"]] == [malformed_format]

        events = patch_streamlit(monkeypatch, selected_report=report_id, selected_format=valid_format)
        dashboard.render_evaluation_dashboard(EvaluationReportService(tmp_path))

        assert any("One report format is unavailable or malformed" in str(event) for event in events)
        assert any("Evaluation Overview" in str(event) for event in events)
        assert any("Question details: Q01" in str(event) for event in events)
        assert any("What is RAG?" in str(event) for event in events)


def test_refresh_reloads_report_list_and_handles_removed_selection_without_running_benchmarks(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"refresh_evaluation_reports"}
    )
    widget_state = {}
    observations = patch_stateful_selectboxes(
        monkeypatch, widget_state,
        requested={"evaluation_report_selection": "old-report"},
    )
    old_report = one_report("old-report")
    new_report = one_report("new-report")

    class RefreshingService(FakeReportService):
        def __init__(self):
            super().__init__(
                [old_report],
                loaded={
                    "old-report": {"results": normal_report()},
                    "new-report": {"results": normal_report()},
                },
            )
            self.list_calls = 0

        def list_reports(self):
            self.list_calls += 1
            return self.reports

    service = RefreshingService()
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda *_: pytest.fail("refresh must not run RAG evaluations"),
    )
    monkeypatch.setattr(
        dashboard, "_execute_retrieval_comparison",
        lambda *_: pytest.fail("refresh must not run benchmark comparisons"),
    )

    dashboard.render_evaluation_dashboard(service)
    service.reports = [new_report]
    dashboard.render_evaluation_dashboard(service)

    assert service.list_calls == 2
    refreshed_report_selection = next(
        observation for observation in reversed(observations)
        if observation[1] == "evaluation_report_selection"
    )
    assert refreshed_report_selection == (
        "Historical report", "evaluation_report_selection", ["new-report"], "new-report"
    )
    assert service.load_calls[-1] == ("normal", "new-report", "json")
    assert all("old-report" not in observation[2] for observation in observations[1:])

    service.reports = []
    dashboard.render_evaluation_dashboard(service)
    assert any(
        "No historical evaluation reports are available yet." in str(event)
        for event in events
    )
    assert service.list_calls == 3


def test_report_and_format_selection_persist_across_reruns_and_switch_correctly(monkeypatch):
    events = patch_streamlit(monkeypatch)
    widget_state = {}
    observations = patch_stateful_selectboxes(
        monkeypatch,
        widget_state,
        requested={
            "evaluation_report_selection": "report-a",
            "evaluation_format_report-a": "csv",
        },
    )
    reports = [
        one_report("report-a", files={"json": "report-a.json", "csv": "report-a.csv"}),
        one_report("report-b", files={"json": "report-b.json", "csv": "report-b.csv"}),
    ]
    service = FakeReportService(
        reports,
        loaded={
            "report-a": {"results": normal_report()},
            "report-b": {"results": normal_report()},
        },
    )

    dashboard.render_evaluation_dashboard(service)
    dashboard.render_evaluation_dashboard(service)
    # Change the report selection while retaining widget state for the next rerun.
    observations.clear()
    patch_stateful_selectboxes(
        monkeypatch,
        widget_state,
        requested={"evaluation_report_selection": "report-b"},
        observations=observations,
    )
    dashboard.render_evaluation_dashboard(service)

    assert service.load_calls == [
        ("normal", "report-a", "csv"),
        ("normal", "report-a", "csv"),
        ("normal", "report-b", "json"),
    ]
    assert observations[0] == (
        "Historical report", "evaluation_report_selection", ["report-a", "report-b"], "report-b"
    )
    assert observations[1] == (
        "Report format", "evaluation_format_report-b", ["json", "csv"], "json"
    )
    assert any("Evaluation Overview" in str(event) for event in events)


def test_legacy_retrieval_and_reranking_reports_render_separately(monkeypatch):
    for report_type, report_id, expected_heading, key in (
        ("legacy_retrieval", "legacy_retrieval", "Legacy Retrieval Results", "legacy_retrieval"),
        ("legacy_reranking", "legacy_reranking", "Legacy Reranking Results", "legacy_reranking"),
    ):
        events = patch_streamlit(monkeypatch, selected_report=report_id)
        service = FakeReportService(
            [one_report(report_id, report_type, files={"csv": f"{report_id}.csv"})],
            loaded={key: {"results": [{"query": "Question?", "method": "Hybrid", "precision@5": 0.4}]}},
        )
        dashboard.render_evaluation_dashboard(service)
        assert any(expected_heading in str(event) for event in events)
        assert service.load_calls == [(key,)]


def test_malformed_report_shows_safe_error(monkeypatch):
    events = patch_streamlit(monkeypatch)
    service = FakeReportService([
        one_report("bad-run", status="invalid")
    ])

    dashboard.render_evaluation_dashboard(service)

    assert any("malformed or uses an unsupported schema" in str(event) for event in events)


def test_malformed_selected_report_shows_safe_load_error(monkeypatch):
    events = patch_streamlit(monkeypatch)
    service = FakeReportService(
        [one_report("bad-run")],
        error=ValueError("secret key and raw parsing details"),
    )

    dashboard.render_evaluation_dashboard(service)

    rendered = str(events)
    assert "could not be displayed" in rendered
    assert "secret key" not in rendered


def test_dashboard_never_imports_evaluator_or_qdrant(monkeypatch):
    events = patch_streamlit(monkeypatch)
    service = FakeReportService([])
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith(("qdrant_client", "src.generation", "src.embeddings", "scripts.run_rag_evaluation")):
            raise AssertionError(f"Forbidden import attempted: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    dashboard.render_evaluation_dashboard(service)
    assert any("No historical evaluation reports" in str(event) for event in events)


class FakeApplicationService:
    degraded = False

    def __init__(self):
        self.benchmark_contexts = []

    def benchmark_execution(self):
        context = _RecordedContext(self)
        self.benchmark_contexts.append(context)
        return context


def test_dashboard_render_and_report_selection_never_execute_benchmarks(monkeypatch):
    events = patch_streamlit(monkeypatch, selected_report="normal-run")
    report_id = "normal-run"
    report_service = FakeReportService(
        [one_report(report_id)],
        loaded={report_id: {"results": normal_report()}},
    )
    application_service = FakeApplicationService()
    executions = []
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda service: executions.append("rag"),
    )
    monkeypatch.setattr(
        dashboard, "_execute_retrieval_comparison",
        lambda service: executions.append("ab"),
    )

    dashboard.render_evaluation_dashboard(
        report_service,
        application_service=application_service,
        application_service_ready=True,
    )

    assert executions == []
    assert application_service.benchmark_contexts == []
    assert report_service.load_calls == [("normal", report_id, "json")]


def test_run_button_requires_separate_confirmation(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"start_rag_benchmark"}
    )
    application_service = FakeApplicationService()
    executions = []
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda service: executions.append("rag"),
    )

    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )

    assert dashboard.st.session_state["evaluation_pending_action"] == "rag"
    assert executions == []
    assert any("Confirm that you want to start" in str(event) for event in events)


def test_successful_rag_evaluation_uses_exclusive_lifecycle_and_refreshes_reports(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"confirm_rag_benchmark"}
    )
    dashboard.st.session_state["evaluation_pending_action"] = "rag"
    application_service = FakeApplicationService()
    report = one_report("rag_evaluation_full_20261213_120000")

    class RefreshingReportService(FakeReportService):
        def __init__(self):
            super().__init__(
                [report], loaded={report["report_id"]: {"results": normal_report()}}
            )
            self.list_calls = 0

        def list_reports(self):
            self.list_calls += 1
            return [report]

    report_service = RefreshingReportService()
    calls = []
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda service: calls.append("rag") or {
            "report_paths": ["reports/evaluation/rag_evaluation_full.json"]
        },
    )
    monkeypatch.setattr(dashboard.st, "selectbox", lambda label, options, **kwargs: list(options)[0])

    dashboard.render_evaluation_dashboard(
        report_service, application_service, True
    )

    assert calls == ["rag"]
    assert report_service.list_calls == 1
    assert dashboard.st.session_state["evaluation_execution_result"]["success"] is True
    assert any("completed successfully" in str(event) for event in events)
    assert any("reports/evaluation/rag_evaluation_full.json" in str(event) for event in events)


class _RecordedContext(NullContext):
    def __init__(self, service):
        self.service = service

    def __enter__(self):
        self.service.lifecycle_entered = True
        return self

    def __exit__(self, *args):
        self.service.lifecycle_exited = True
        return False


def test_successful_ab_comparison_runs_independently(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"confirm_ab_benchmark"}
    )
    dashboard.st.session_state["evaluation_pending_action"] = "ab"
    application_service = FakeApplicationService()
    calls = []
    monkeypatch.setattr(
        dashboard, "_execute_retrieval_comparison",
        lambda service: calls.append("ab") or {
            "report_paths": ["reports/evaluation/retrieval_ab_comparison.json"]
        },
    )

    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )

    assert calls == ["ab"]
    assert dashboard.st.session_state["evaluation_execution_result"]["action"] == "ab"
    assert any("A/B comparison completed successfully" in str(event) for event in events)
    assert any("retrieval_ab_comparison.json" in str(event) for event in events)


def test_execution_wrappers_use_application_service_lifecycle(monkeypatch):
    import scripts.compare_retrieval_configurations as comparison_runner
    import scripts.run_rag_evaluation as rag_runner

    application_service = FakeApplicationService()
    rag_calls = []
    ab_calls = []

    async def fake_rag_evaluation():
        rag_calls.append("rag")
        return {"report_paths": ["rag.json"]}

    monkeypatch.setattr(rag_runner, "run_evaluation", fake_rag_evaluation)
    monkeypatch.setattr(
        comparison_runner,
        "run_comparison",
        lambda: ab_calls.append("ab") or {"report_paths": ["ab.json"]},
    )

    rag_result = dashboard._execute_rag_evaluation(application_service)
    ab_result = dashboard._execute_retrieval_comparison(application_service)

    assert rag_calls == ["rag"]
    assert ab_calls == ["ab"]
    assert rag_result["report_paths"] == ["rag.json"]
    assert ab_result["report_paths"] == ["ab.json"]
    assert len(application_service.benchmark_contexts) == 2
    assert application_service.lifecycle_entered is True
    assert application_service.lifecycle_exited is True


def test_failed_benchmark_is_reported_without_automatic_retry(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"confirm_rag_benchmark"}
    )
    dashboard.st.session_state["evaluation_pending_action"] = "rag"
    application_service = FakeApplicationService()
    calls = []

    def fail(service):
        calls.append("rag")
        raise ValueError("secret credential must not appear")

    monkeypatch.setattr(dashboard, "_execute_rag_evaluation", fail)

    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )

    assert calls == ["rag"]
    assert dashboard.st.session_state["evaluation_execution_result"]["success"] is False
    rendered = str(events)
    assert "ValueError" in rendered
    assert "secret credential" not in rendered
    assert "No automatic retry" in rendered


def test_duplicate_confirmation_does_not_repeat_completed_run(monkeypatch):
    application_service = FakeApplicationService()
    calls = []
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda service: calls.append("rag") or {"report_paths": []},
    )
    events = patch_streamlit(
        monkeypatch, button_clicks={"confirm_rag_benchmark"}
    )
    dashboard.st.session_state["evaluation_pending_action"] = "rag"

    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )
    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )

    assert calls == ["rag"]
    assert "evaluation_pending_action" not in dashboard.st.session_state


def test_degraded_application_service_disables_benchmark_execution(monkeypatch):
    events = patch_streamlit(
        monkeypatch, button_clicks={"start_rag_benchmark"}
    )
    application_service = FakeApplicationService()
    application_service.degraded = True
    calls = []
    monkeypatch.setattr(
        dashboard, "_execute_rag_evaluation",
        lambda service: calls.append("rag"),
    )

    dashboard.render_evaluation_dashboard(
        FakeReportService([]), application_service, True
    )

    assert calls == []
    assert dashboard.st.session_state.get("evaluation_pending_action") is None
    assert any("service is not ready" in str(event) for event in events)


def test_app_evaluation_route_passes_cached_application_service(monkeypatch):
    monkeypatch.setattr(app_module.st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(app_module.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module.st, "title", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module, "render_navigation", lambda: "Evaluation")
    application_service = SimpleNamespace(degraded=False)
    monkeypatch.setattr(
        app_module, "get_application_service",
        lambda initialize=True: (application_service, True),
    )
    calls = []
    monkeypatch.setattr(
        app_module,
        "render_evaluation_dashboard",
        lambda **kwargs: calls.append(kwargs),
    )

    app_module.main()

    assert calls == [{
        "application_service": application_service,
        "application_service_ready": True,
    }]
