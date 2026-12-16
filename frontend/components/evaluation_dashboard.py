"""Historical evaluation reports and explicitly confirmed benchmark runs."""

import asyncio
import math
from numbers import Real

import streamlit as st

from frontend.services.evaluation_report_service import (
    EvaluationReportError,
    EvaluationReportService,
)
from src.evaluation.evaluation_status import LEGACY_UNKNOWN, sanitize_error


RAGAS_METRICS = (
    ("Faithfulness", "faithfulness"),
    ("Answer Relevancy", "answer_relevancy"),
    ("Context Precision", "context_precision"),
    ("Context Recall", "context_recall"),
)
RETRIEVAL_METRICS = (
    ("Precision@5", "precision@5"),
    ("Recall@5", "recall@5"),
    ("MRR", "mrr"),
)
REPORT_TYPE_LABELS = {
    "normal_rag_evaluation": "RAG evaluation",
    "retrieval_ab_comparison": "Retrieval A/B comparison",
    "legacy_retrieval": "Legacy retrieval evaluation",
    "legacy_reranking": "Legacy reranking evaluation",
}


def _valid_numbers(records, field):
    values = []
    for record in records:
        value = record.get(field)
        if isinstance(value, Real) and not isinstance(value, bool):
            numeric_value = float(value)
            if math.isfinite(numeric_value):
                values.append(numeric_value)
    return values


def _mean_and_count(records, field):
    values = _valid_numbers(records, field)
    if not values:
        return None, 0
    return sum(values) / len(values), len(values)


def _metric_text(value):
    return "N/A" if value is None else f"{value:.3f}"


def _render_metric_cards(records, metrics, key_prefix):
    for start in range(0, len(metrics), 4):
        group = metrics[start:start + 4]
        columns = st.columns(len(group))
        for column, (label, field) in zip(columns, group):
            mean, count = _mean_and_count(records, field)
            with column:
                st.metric(label, _metric_text(mean))
                st.caption(f"Valid observations: {count}")


def _question_table_row(record, index):
    return {
        "Question ID": record.get("question_id") or "N/A",
        "Question": record.get("question") or "N/A",
        "Category": record.get("category") or "N/A",
        "Difficulty": record.get("difficulty") or "N/A",
        "Answerable": record.get("answerable") if isinstance(record.get("answerable"), bool) else "N/A",
        "Precision@5": _metric_text(_number_or_none(record.get("precision@5"))),
        "Recall@5": _metric_text(_number_or_none(record.get("recall@5"))),
        "MRR": _metric_text(_number_or_none(record.get("mrr"))),
        "Faithfulness": _metric_text(_number_or_none(record.get("faithfulness"))),
        "Answer Relevancy": _metric_text(_number_or_none(record.get("answer_relevancy"))),
        "Context Precision": _metric_text(_number_or_none(record.get("context_precision"))),
        "Context Recall": _metric_text(_number_or_none(record.get("context_recall"))),
        "_index": index,
    }


def _number_or_none(value):
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _render_overview(report_name, metadata, records, report_type, question_count=None):
    st.markdown("### Evaluation Overview")
    valid_answerability = [
        record["answerable"] for record in records
        if isinstance(record.get("answerable"), bool)
    ]
    answerable_count = sum(valid_answerability) if valid_answerability else None
    unanswerable_count = (
        len(valid_answerability) - answerable_count
        if valid_answerability else None
    )
    question_count = len(records) if question_count is None else question_count
    timestamp = metadata.get("created_at") or "Unavailable"
    overview = [
        ("Selected report", report_name),
        ("Evaluation timestamp", timestamp),
        ("Evaluated questions", f"{question_count:,}"),
        ("Answerable", "N/A" if answerable_count is None else str(answerable_count)),
        ("Unanswerable", "N/A" if unanswerable_count is None else str(unanswerable_count)),
        ("Report type", REPORT_TYPE_LABELS.get(report_type, report_type)),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(overview):
        with columns[index % len(columns)]:
            st.metric(label, value)


def _render_normal_metrics(records):
    st.markdown("### RAGAS Metrics")
    _render_metric_cards(records, RAGAS_METRICS, "ragas")
    st.markdown("### Retrieval Metrics")
    _render_metric_cards(records, RETRIEVAL_METRICS, "retrieval")


def _render_normal_status(report):
    status = report.get("evaluation_status", LEGACY_UNKNOWN)
    raw_summary = report.get("metric_summary")
    if not isinstance(raw_summary, dict):
        raw_summary = {}
    summary = {
        name: metric for name, metric in raw_summary.items()
        if isinstance(metric, dict)
    }
    if not summary:
        for record in report.get("results", []):
            for name, detail in (record.get("metric_statuses") or {}).items():
                if not isinstance(detail, dict):
                    continue
                metric = summary.setdefault(name, {
                    "status": "success", "success_count": 0,
                    "failure_count": 0, "disabled_count": 0,
                    "unsupported_count": 0, "unavailable_count": 0,
                    "failures": [],
                })
                detail_status = detail.get("status", "success")
                if detail_status == "failure":
                    metric["failure_count"] += 1
                    metric["failures"].append({
                        "question_id": record.get("question_id"),
                        "error": detail.get("error"),
                    })
                elif detail_status == "disabled":
                    metric["disabled_count"] += 1
                elif detail_status == "unsupported":
                    metric["unsupported_count"] += 1
                elif detail_status == "unavailable":
                    metric["unavailable_count"] += 1
                else:
                    metric["success_count"] += 1
                    if detail.get("value") is None:
                        metric["unavailable_count"] += 1

        for metric in summary.values():
            if metric.get("failure_count"):
                metric["status"] = "failure"
            elif metric.get("unsupported_count"):
                metric["status"] = "unsupported"
            elif metric.get("success_count"):
                metric["status"] = "success"
            elif metric.get("unavailable_count"):
                metric["status"] = "unavailable"
            elif metric.get("disabled_count"):
                metric["status"] = "disabled"

    if status == "COMPLETED":
        st.success("Evaluation status: COMPLETED")
    elif status == "PARTIAL":
        st.warning("Evaluation status: PARTIAL — one or more metrics failed.")
    elif status == "FAILED":
        st.error("Evaluation status: FAILED — no usable complete RAGAS evaluation was produced.")
    else:
        st.info("Evaluation status: LEGACY / UNKNOWN (this report predates metric status tracking).")

    successful = sum(item.get("status") == "success" for item in summary.values())
    failed = sum(item.get("status") == "failure" for item in summary.values())
    disabled = sum(item.get("status") == "disabled" for item in summary.values())
    unsupported = sum(item.get("status") == "unsupported" for item in summary.values())
    unavailable = sum(item.get("status") == "unavailable" for item in summary.values())
    st.caption(
        f"Metrics: {successful} successful, {failed} failed, {disabled} disabled, "
        f"{unsupported} unsupported, {unavailable} unavailable."
    )
    for name, metric in summary.items():
        state_label = metric.get("status", "success")
        st.markdown(
            f"- {name}: {state_label}; "
            f"{metric.get('unavailable_count', 0)} unavailable value(s), "
            f"{metric.get('disabled_count', 0)} disabled, "
            f"{metric.get('unsupported_count', 0)} unsupported."
        )
        for failure in metric.get("failures", []):
            if not isinstance(failure, dict):
                continue
            error = failure.get("error") or {}
            if not isinstance(error, dict):
                error = {"message": str(error)}
            safe = sanitize_error(RuntimeError(str(error.get("message", "Metric execution failed."))))
            question = failure.get("question_id")
            prefix = f"{question}: " if question else ""
            st.caption(
                f"{prefix}{name} failed ({error.get('type', safe['type'])}): "
                f"{safe['message']}"
            )


def _display_value(label, value):
    st.markdown(f"**{label}**")
    if value is None or value == "":
        st.caption("Unavailable")
    elif isinstance(value, (dict, list)):
        st.json(value)
    else:
        st.text(str(value))


def _render_normal_question_details(record):
    _display_value("Question", record.get("question"))
    _display_value("Generated answer", record.get("generated_answer"))
    _display_value("Reference answer", record.get("reference"))
    _display_value("Retrieved sources", record.get("retrieved_sources"))
    _display_value("Retrieved contexts", record.get("retrieved_contexts"))

    st.markdown("**Available metrics**")
    metric_rows = []
    for label, field in (*RETRIEVAL_METRICS, *RAGAS_METRICS):
        value = _number_or_none(record.get(field))
        metric_rows.append({"Metric": label, "Value": _metric_text(value)})
    st.dataframe(metric_rows, use_container_width=True, hide_index=True)

    latency = _number_or_none(record.get("latency_seconds"))
    _display_value(
        "Latency",
        f"{latency:.4f} seconds" if latency is not None else None,
    )
    if record.get("token_usage"):
        _display_value("Token usage", record["token_usage"])


def _render_normal_questions(records, report_id):
    st.markdown("### Question-Level Results")
    if not records:
        st.info("This evaluation report contains no question results.")
        return

    table_rows = [
        {key: value for key, value in _question_table_row(record, index).items() if key != "_index"}
        for index, record in enumerate(records)
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    labels = []
    for index, record in enumerate(records):
        question_id = record.get("question_id")
        labels.append(str(question_id) if question_id else f"Question {index + 1}")
    selected_index = st.selectbox(
        "Inspect a question",
        options=list(range(len(records))),
        format_func=lambda index: labels[index],
        key=f"evaluation_question_{report_id}",
    )
    with st.expander(f"Question details: {labels[selected_index]}", expanded=False):
        _render_normal_question_details(records[selected_index])


def _ab_configuration_rows(report, configuration):
    if "per_question" in report:
        rows = []
        for pair in report["per_question"]:
            result = pair.get(configuration) or {}
            metric_values = result.get("metrics") or {}
            rows.append({
                "answerable": result.get("answerable"),
                **metric_values,
                "latency_seconds": result.get("latency_seconds"),
            })
        return rows

    prefix = "a_" if configuration == "without_reranking" else "b_"
    return [{
        "answerable": row.get("answerable"),
        "precision@5": row.get(f"{prefix}precision@5"),
        "recall@5": row.get(f"{prefix}recall@5"),
        "mrr": row.get(f"{prefix}mrr"),
        "latency_seconds": row.get(f"{prefix}latency_seconds"),
    } for row in report.get("results", [])]


def _ab_aggregate(report, configuration):
    summary = report.get("summary") or {}
    stored = summary.get(configuration) or {}
    rows = _ab_configuration_rows(report, configuration)
    aggregated = {}
    for _, field in RETRIEVAL_METRICS:
        stored_value = _number_or_none(stored.get(field))
        metrics_rows = [row for row in rows if row.get("answerable") is True]
        mean, count = _mean_and_count(metrics_rows, field)
        aggregated[field] = (stored_value, None) if stored_value is not None else (mean, count)
    stored_latency = _number_or_none(stored.get("average_latency_seconds"))
    mean_latency, latency_count = _mean_and_count(rows, "latency_seconds")
    aggregated["average_latency_seconds"] = (
        (stored_latency, None) if stored_latency is not None
        else (mean_latency, latency_count)
    )
    return aggregated


def _comparison_table(report):
    config_a = _ab_aggregate(report, "without_reranking")
    config_b = _ab_aggregate(report, "with_reranking")
    rows = []
    for label, field in (*RETRIEVAL_METRICS, ("Average retrieval latency (seconds)", "average_latency_seconds")):
        value_a, count_a = config_a[field]
        value_b, count_b = config_b[field]
        delta = value_b - value_a if value_a is not None and value_b is not None else None
        rows.append({
            "Metric": label,
            "Without reranking": _metric_text(value_a),
            "With reranking": _metric_text(value_b),
            "Change (B − A)": _metric_text(delta),
            "Valid observations": (
                f"{count_a}/{count_b}" if count_a is not None and count_b is not None else "Stored summary"
            ),
        })
    return rows


def _ab_question_rows(report):
    if "per_question" in report:
        return report["per_question"]
    return report.get("results", [])


def _ab_question_row(pair):
    if "without_reranking" in pair:
        a = pair.get("without_reranking") or {}
        b = pair.get("with_reranking") or {}
        comparison = pair.get("comparison") or {}
        return {
            "question_id": a.get("question_id") or "N/A",
            "question": a.get("question") or "N/A",
            "answerable": a.get("answerable") if isinstance(a.get("answerable"), bool) else "N/A",
            "A Precision@5": _metric_text(_number_or_none((a.get("metrics") or {}).get("precision@5"))),
            "B Precision@5": _metric_text(_number_or_none((b.get("metrics") or {}).get("precision@5"))),
            "A Recall@5": _metric_text(_number_or_none((a.get("metrics") or {}).get("recall@5"))),
            "B Recall@5": _metric_text(_number_or_none((b.get("metrics") or {}).get("recall@5"))),
            "A MRR": _metric_text(_number_or_none((a.get("metrics") or {}).get("mrr"))),
            "B MRR": _metric_text(_number_or_none((b.get("metrics") or {}).get("mrr"))),
            "A latency (s)": _metric_text(_number_or_none(a.get("latency_seconds"))),
            "B latency (s)": _metric_text(_number_or_none(b.get("latency_seconds"))),
            "Comparison": comparison.get("classification") or "N/A",
        }
    return {
        "question_id": pair.get("question_id") or "N/A",
        "question": pair.get("question") or "N/A",
        "answerable": pair.get("answerable") if isinstance(pair.get("answerable"), bool) else "N/A",
        "A Precision@5": _metric_text(_number_or_none(pair.get("a_precision@5"))),
        "B Precision@5": _metric_text(_number_or_none(pair.get("b_precision@5"))),
        "A Recall@5": _metric_text(_number_or_none(pair.get("a_recall@5"))),
        "B Recall@5": _metric_text(_number_or_none(pair.get("b_recall@5"))),
        "A MRR": _metric_text(_number_or_none(pair.get("a_mrr"))),
        "B MRR": _metric_text(_number_or_none(pair.get("b_mrr"))),
        "A latency (s)": _metric_text(_number_or_none(pair.get("a_latency_seconds"))),
        "B latency (s)": _metric_text(_number_or_none(pair.get("b_latency_seconds"))),
        "Comparison": pair.get("classification") or "N/A",
    }


def _render_ab_comparison(report, report_id):
    st.markdown("### Reranking Comparison")
    if "per_question" in report:
        summary = report.get("summary") or {}
        rows = report.get("per_question") or []
    else:
        summary = {}
        rows = report.get("results") or []

    st.markdown("#### Without reranking")
    st.caption("Hybrid retrieval (Dense + BM25 + RRF)")
    st.markdown("#### With reranking")
    st.caption("Hybrid retrieval followed by Cross-Encoder reranking")
    comparison_rows = _comparison_table(report)
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)
    st.caption(
        "A/B latency measures retrieval (including reranking where enabled); "
        "it is not comparable to full RAG answer-generation latency."
    )

    classifications = summary.get("question_classifications") or {}
    if classifications:
        st.caption(
            "Question outcomes — improved: "
            f"{len(classifications.get('improved', []))}, worsened: "
            f"{len(classifications.get('worsened', []))}, unchanged: "
            f"{len(classifications.get('unchanged', []))}."
        )
    table_rows = [_ab_question_row(pair) for pair in rows]
    st.markdown("#### Question-Level Comparison")
    if not table_rows:
        st.info("This A/B report contains no question-level results.")
        return
    st.dataframe(table_rows, use_container_width=True, hide_index=True)
    labels = [
        str(row.get("question_id") or f"Question {index + 1}")
        for index, row in enumerate(rows)
    ]
    selected = st.selectbox(
        "Inspect an A/B question",
        options=list(range(len(rows))),
        format_func=lambda index: labels[index],
        key=f"evaluation_ab_question_{report_id}",
    )
    pair = rows[selected]
    with st.expander(f"A/B question details: {labels[selected]}", expanded=False):
        if "without_reranking" in pair:
            for label, configuration in (
                ("Without reranking", "without_reranking"),
                ("With reranking", "with_reranking"),
            ):
                result = pair.get(configuration) or {}
                st.markdown(f"**{label}**")
                _display_value("Retrieved sources", result.get("retrieved_sources"))
                _display_value("Retrieved chunks", result.get("retrieved_chunks"))
                _display_value("Metrics", result.get("metrics"))
                latency = _number_or_none(result.get("latency_seconds"))
                _display_value("Retrieval latency", f"{latency:.4f} seconds" if latency is not None else None)
            _display_value("Comparison", pair.get("comparison"))
        else:
            _display_value("Retrieved sources without reranking", pair.get("a_retrieved_sources"))
            _display_value("Retrieved sources with reranking", pair.get("b_retrieved_sources"))


def _render_legacy(report, report_type):
    if report_type == "legacy_retrieval":
        st.markdown("### Legacy Retrieval Results")
        st.caption("Historical retrieval-only measurements; shown separately from RAGAS reports.")
    else:
        st.markdown("### Legacy Reranking Results")
        st.caption("Historical reranking measurements; latency is reported in milliseconds.")
    st.dataframe(report.get("results", []), use_container_width=True, hide_index=True)


def _load_selected_report(report_service, selected, file_format):
    report_type = selected["report_type"]
    if report_type == "normal_rag_evaluation":
        return report_service.load_normal_evaluation(selected["report_id"], file_format)
    if report_type == "retrieval_ab_comparison":
        return report_service.load_ab_comparison(selected["report_id"], file_format)
    if report_type == "legacy_retrieval":
        return report_service.load_legacy_retrieval()
    return report_service.load_legacy_reranking()


def _execute_rag_evaluation(application_service):
    from scripts.run_rag_evaluation import run_evaluation

    with application_service.benchmark_execution():
        return asyncio.run(run_evaluation())


def _execute_retrieval_comparison(application_service):
    from scripts.compare_retrieval_configurations import run_comparison

    with application_service.benchmark_execution():
        return run_comparison()


def _show_execution_result(action):
    result = st.session_state.get("evaluation_execution_result") or {}
    if result.get("action") != action:
        return

    status = result.get("evaluation_status", "COMPLETED" if result.get("success") else "FAILED")
    if status == "COMPLETED":
        st.success(result["message"])
    elif status == "PARTIAL":
        st.warning(result["message"])
        for failure in result.get("metric_failure_summaries", []):
            error = failure.get("error") or {}
            st.caption(
                f"{failure.get('metric', 'Metric')} failed: "
                f"{(error.get('message') or 'Execution error')[:500]}"
            )
    else:
        st.error(result["message"])
    report_paths = result.get("report_paths") or []
    if report_paths:
        st.caption("Generated reports:")
        for path in report_paths:
            st.text(path)
    elif status in {"COMPLETED", "PARTIAL"}:
        st.info("The runner completed without exporting report files.")


def _run_confirmed_benchmark(action, application_service):
    state = st.session_state
    state.pop("evaluation_pending_action", None)
    state.pop("evaluation_execution_result", None)
    state["evaluation_execution_running"] = action
    label = (
        "RAG evaluation" if action == "rag"
        else "retrieval A/B comparison"
    )
    try:
        with st.spinner(f"Running {label}. This may take several minutes..."):
            if action == "rag":
                result = _execute_rag_evaluation(application_service)
                status = result.get("evaluation_status", "COMPLETED")
                message = {
                    "COMPLETED": "RAG evaluation completed successfully.",
                    "PARTIAL": "RAG evaluation completed with metric failures.",
                    "FAILED": "RAG evaluation failed to produce a usable RAGAS result.",
                }.get(status, "RAG evaluation returned an unknown status.")
            else:
                result = _execute_retrieval_comparison(application_service)
                status = "COMPLETED"
                message = "Retrieval A/B comparison completed successfully."
        state["evaluation_execution_result"] = {
            "action": action,
            "success": status == "COMPLETED",
            "evaluation_status": status,
            "message": message,
            "report_paths": result.get("report_paths", []),
            "metric_failure_summaries": result.get("metric_failure_summaries", []),
        }
    except Exception as error:
        service_degraded = bool(getattr(application_service, "degraded", False))
        restoration_message = (
            " The application service is degraded because pipeline restoration "
            "failed; normal application operations remain blocked."
            if service_degraded else ""
        )
        safe_error = sanitize_error(error)
        state["evaluation_execution_result"] = {
            "action": action,
            "success": False,
            "evaluation_status": "FAILED",
            "message": (
                f"{label.capitalize()} failed ({safe_error['type']}): {safe_error['message']} "
                "No automatic retry was started. Check the benchmark data and "
                "server configuration, then start a new run explicitly."
                f"{restoration_message}"
            ),
            "report_paths": [],
        }
    finally:
        state.pop("evaluation_execution_running", None)


def _render_execution_action(action, label, application_service, can_execute):
    state = st.session_state
    running = state.get("evaluation_execution_running") is not None
    if state.get("evaluation_pending_action") != action:
        if st.button(
            label,
            key=f"start_{action}_benchmark",
            disabled=(not can_execute or running),
        ):
            state["evaluation_pending_action"] = action
            previous_result = state.get("evaluation_execution_result") or {}
            if previous_result.get("action") == action:
                state.pop("evaluation_execution_result", None)

    if state.get("evaluation_pending_action") == action:
        st.warning(f"Confirm that you want to start the {label.lower()} now.")
        confirm_column, cancel_column = st.columns(2)
        with confirm_column:
            confirmed = st.button(
                f"Confirm {label}",
                key=f"confirm_{action}_benchmark",
                type="primary",
                disabled=(not can_execute or running),
            )
        with cancel_column:
            cancelled = st.button(
                "Cancel",
                key=f"cancel_{action}_benchmark",
                disabled=running,
            )
        if cancelled:
            state.pop("evaluation_pending_action", None)
        elif confirmed:
            _run_confirmed_benchmark(action, application_service)

    _show_execution_result(action)


def _render_execution_controls(application_service, application_service_ready):
    st.markdown("### Run Benchmarks")
    st.warning(
        "RAG evaluation may call Gemini/RAGAS APIs and incur usage costs. "
        "Each benchmark starts only after you choose Run and then confirm."
    )
    can_execute = (
        application_service is not None
        and application_service_ready
        and not getattr(application_service, "degraded", True)
    )
    if not can_execute:
        st.info(
            "Benchmark execution is unavailable because the application "
            "service is not ready. Historical reports remain available below."
        )
    _render_execution_action(
        "rag", "Run RAG Evaluation", application_service, can_execute
    )
    _render_execution_action(
        "ab", "Run Retrieval A/B Comparison", application_service, can_execute
    )


def render_evaluation_dashboard(
    report_service=None,
    application_service=None,
    application_service_ready=False,
):
    """Render historical reports and explicitly confirmed benchmark actions."""
    st.title("Evaluation Dashboard")
    st.caption("Review historical RAG quality and retrieval benchmark results.")
    _render_execution_controls(application_service, application_service_ready)
    service = report_service or EvaluationReportService()
    st.button("Refresh historical reports", key="refresh_evaluation_reports")
    try:
        reports = service.list_reports()
    except Exception:
        st.error("Historical reports could not be read. Check the local reports directory.")
        return

    if not reports:
        st.info("No historical evaluation reports are available yet.")
        return

    ab_reports = [report for report in reports if report["report_type"] == "retrieval_ab_comparison"]
    selected_id = st.selectbox(
        "Historical report",
        options=[report["report_id"] for report in reports],
        format_func=lambda report_id: next(
            (
                f"{REPORT_TYPE_LABELS.get(report['report_type'], report['report_type'])} · {report_id}"
                for report in reports if report["report_id"] == report_id
            ),
            report_id,
        ),
        key="evaluation_report_selection",
    )
    selected = next(report for report in reports if report["report_id"] == selected_id)
    if selected["status"] == "invalid":
        st.error("This report is malformed or uses an unsupported schema. Select another report.")
        return
    if selected["status"] == "partial":
        st.warning("One report format is unavailable or malformed. You can select a valid format below.")

    available_formats = list(selected.get("files", {}))
    if selected["report_type"] in {"normal_rag_evaluation", "retrieval_ab_comparison"}:
        selected_format = st.selectbox(
            "Report format",
            options=available_formats,
            format_func=lambda value: value.upper(),
            key=f"evaluation_format_{selected_id}",
        )
    else:
        selected_format = "csv"

    try:
        loaded = _load_selected_report(service, selected, selected_format)
    except EvaluationReportError:
        st.error("This report could not be displayed. Select another report or format.")
        return
    except Exception:
        st.error("This report could not be displayed because its data is incomplete.")
        return

    metadata = service.get_report_metadata(selected_id)
    report_type = selected["report_type"]
    if report_type == "normal_rag_evaluation":
        records = loaded.get("results") or []
        _render_overview(selected_id, metadata, records, report_type)
        _render_normal_status(loaded)
        _render_normal_metrics(records)
        _render_normal_questions(records, selected_id)
    elif report_type == "retrieval_ab_comparison":
        if "per_question" in loaded:
            records = loaded.get("per_question") or []
        else:
            records = loaded.get("results") or []
        overview_records = [
            pair.get("without_reranking", pair) if isinstance(pair, dict) else {}
            for pair in records
        ]
        _render_overview(selected_id, metadata, overview_records, report_type)
        _render_ab_comparison(loaded, selected_id)
    else:
        legacy_questions = {
            record.get("query") for record in loaded.get("results", [])
            if record.get("query")
        }
        _render_overview(
            selected_id,
            metadata,
            loaded.get("results", []),
            report_type,
            question_count=len(legacy_questions),
        )
        _render_legacy(loaded, report_type)

    if not ab_reports:
        st.markdown("### Reranking Comparison")
        st.info("No historical retrieval A/B comparison reports are available yet.")
