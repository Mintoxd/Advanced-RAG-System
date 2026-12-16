"""Evaluation status aggregation and safe diagnostic formatting."""

import re


COMPLETED = "COMPLETED"
PARTIAL = "PARTIAL"
FAILED = "FAILED"
LEGACY_UNKNOWN = "LEGACY_UNKNOWN"


_SECRET_PATTERNS = (
    re.compile(r"(?i)(google_api_key|(?:api[_ -]?)?key|access[_ -]?token|password|secret)\s*[:=]\s*([^\s,;]+)"),
    re.compile(r"(?i)\b(?:secret|credential|password|token)\b(?:\s+[A-Za-z0-9._-]+){0,4}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+"),
)


def sanitize_error(error):
    """Keep useful exception context while removing common credential forms."""
    message = str(error)
    message = _SECRET_PATTERNS[0].sub(r"\1=[REDACTED]", message)
    for pattern in _SECRET_PATTERNS[1:]:
        message = pattern.sub("[REDACTED]", message)
    message = re.sub(r"[\r\n\t]+", " ", message).strip()
    if not message:
        message = "No additional error details were provided."
    return {"type": type(error).__name__, "message": message[:500]}


def build_evaluation_summary(results):
    """Aggregate per-question metric records without treating None as failure."""
    metrics = {}
    ragas_failure_count = 0
    ragas_attempted_count = 0
    any_failure = False

    for result in results:
        for name, detail in (result.get("metric_statuses") or {}).items():
            summary = metrics.setdefault(name, {
                "status": "success", "success_count": 0, "failure_count": 0,
                "disabled_count": 0, "unsupported_count": 0,
                "unavailable_count": 0, "failures": [],
            })
            detail_status = detail.get("status", "success")
            if detail_status == "failure":
                any_failure = True
                summary["failure_count"] += 1
                summary["status"] = "failure"
                if name in {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}:
                    if detail.get("attempted", True):
                        ragas_attempted_count += 1
                    ragas_failure_count += 1
                failure = {
                    "question_id": result.get("question_id"),
                    "error": detail.get("error"),
                }
                summary["failures"].append(failure)
            elif detail_status == "disabled":
                summary["disabled_count"] += 1
                if summary["status"] == "success":
                    summary["status"] = "disabled"
            elif detail_status == "unsupported":
                # Cost reporting is explicitly unsupported and does not make
                # otherwise valid metric execution a partial evaluation.
                if name != "cost":
                    any_failure = True
                summary["unsupported_count"] += 1
                summary["status"] = "unsupported"
            elif detail_status == "unavailable":
                summary["unavailable_count"] += 1
                if summary["status"] == "success":
                    summary["status"] = "unavailable"
            else:
                summary["success_count"] += 1
                if detail.get("value") is None:
                    summary["unavailable_count"] += 1
                if name in {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}:
                    if detail.get("attempted", True):
                        ragas_attempted_count += 1

    for summary in metrics.values():
        if summary["failure_count"]:
            summary["status"] = "failure"
        elif summary["unsupported_count"]:
            summary["status"] = "unsupported"
        elif summary["success_count"]:
            summary["status"] = "success"
        elif summary["unavailable_count"]:
            summary["status"] = "unavailable"
        elif summary["disabled_count"]:
            summary["status"] = "disabled"

    if not results:
        status = FAILED
    elif ragas_attempted_count and ragas_failure_count == ragas_attempted_count:
        status = FAILED
    elif any_failure:
        status = PARTIAL
    else:
        status = COMPLETED

    failures = [
        {"metric": name, **failure}
        for name, summary in metrics.items()
        for failure in summary["failures"]
    ]
    return {
        "evaluation_status": status,
        "metric_summary": metrics,
        "metric_failure_summaries": failures,
        "successful_metric_count": sum(item["status"] == "success" for item in metrics.values()),
        "failed_metric_count": sum(item["status"] == "failure" for item in metrics.values()),
        "disabled_metric_count": sum(item["disabled_count"] > 0 for item in metrics.values()),
        "unsupported_metric_count": sum(item["unsupported_count"] > 0 for item in metrics.values()),
        "unavailable_metric_count": sum(item["unavailable_count"] > 0 for item in metrics.values()),
        "successful_metric_executions": sum(item["success_count"] for item in metrics.values()),
        "failed_metric_executions": sum(item["failure_count"] for item in metrics.values()),
    }
