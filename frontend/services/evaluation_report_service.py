"""Read-only discovery and loading for the project's existing evaluation reports."""

import ast
import csv
import json
import re
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIRECTORY = PROJECT_ROOT / "reports" / "evaluation"

NORMAL_PREFIX = "rag_evaluation_"
AB_PREFIX = "retrieval_ab_comparison_"
LEGACY_RETRIEVAL = "retrieval_evaluation.csv"
LEGACY_RERANKING = "reranking_evaluation.csv"

NORMAL_REQUIRED_FIELDS = {
    "question_id",
    "question",
    "answerable",
    "reference",
    "generated_answer",
    "relevant_sources",
    "retrieved_sources",
    "latency_seconds",
}
AB_REQUIRED_FIELDS = {
    "created_at",
    "collection_name",
    "total_questions",
    "summary",
    "per_question",
}
AB_CSV_REQUIRED_FIELDS = {
    "question_id", "question", "answerable", "relevant_sources",
    "a_retrieved_sources", "a_precision@5", "a_recall@5", "a_mrr",
    "a_latency_seconds", "b_retrieved_sources", "b_precision@5",
    "b_recall@5", "b_mrr", "b_latency_seconds", "classification",
    "metric_delta_sum", "relevant_sources_removed",
}
LEGACY_RETRIEVAL_FIELDS = {
    "Query", "Method", "Precision@5", "Recall@5", "MRR",
    "Retrieved Documents",
}
LEGACY_RERANKING_FIELDS = {
    "query", "method", "precision_at_5", "recall_at_5", "mrr",
    "latency_ms",
}
EVALUATION_STATUSES = {"COMPLETED", "PARTIAL", "FAILED", "LEGACY_UNKNOWN"}


class EvaluationReportError(ValueError):
    """Base error for report selection, parsing, or schema validation."""


class ReportNotFoundError(EvaluationReportError):
    pass


class ReportValidationError(EvaluationReportError):
    pass


class EvaluationReportService:
    """Discover and parse reports without running evaluations or touching Qdrant."""

    def __init__(self, report_directory=None):
        self.report_directory = Path(
            report_directory if report_directory is not None
            else DEFAULT_REPORT_DIRECTORY
        )

    def _safe_file(self, filename):
        """Resolve a child report filename and reject traversal and escaping links."""
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
        ):
            raise ReportNotFoundError("Invalid report selection.")

        root = self.report_directory.resolve()
        candidate = (self.report_directory / filename).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ReportNotFoundError("Report path is outside the report directory.") from error
        if candidate.parent != root or not candidate.is_file():
            raise ReportNotFoundError("Selected report was not found.")
        return candidate

    @staticmethod
    def _normal_stem(stem):
        return bool(re.fullmatch(
            r"rag_evaluation_.+_\d{8}_\d{6}(?:_\d+)?", stem
        ))

    @staticmethod
    def _ab_stem(stem):
        return stem.startswith(AB_PREFIX) and len(stem) > len(AB_PREFIX)

    def _discover(self):
        if not self.report_directory.exists():
            return {}
        if not self.report_directory.is_dir():
            raise EvaluationReportError("Report location is not a directory.")

        discovered = {}

        def add(report_id, report_type, file_format, path):
            resolved = self._safe_file(path.name)
            entry = discovered.setdefault(report_id, {
                "report_id": report_id,
                "report_type": report_type,
                "files": {},
            })
            entry["files"][file_format] = resolved.name

        for path in self.report_directory.iterdir():
            if not path.is_file():
                continue
            name = path.name
            suffix = path.suffix.lower()
            stem = path.stem
            if suffix not in {".json", ".csv"}:
                continue
            try:
                if self._normal_stem(stem):
                    add(stem, "normal_rag_evaluation", suffix[1:], path)
                elif self._ab_stem(stem):
                    add(stem, "retrieval_ab_comparison", suffix[1:], path)
                elif name == LEGACY_RETRIEVAL:
                    add("legacy_retrieval", "legacy_retrieval", "csv", path)
                elif name == LEGACY_RERANKING:
                    add("legacy_reranking", "legacy_reranking", "csv", path)
            except ReportNotFoundError:
                # Do not follow symlinks that resolve outside the report root.
                continue

        return discovered

    @staticmethod
    def _require_fields(record, required, label):
        if not isinstance(record, dict):
            raise ReportValidationError(f"{label} must be an object.")
        missing = required - record.keys()
        if missing:
            raise ReportValidationError(
                f"{label} is missing required fields: {sorted(missing)}."
            )

    @staticmethod
    def _parse_json(path):
        try:
            with path.open("r", encoding="utf-8-sig") as report_file:
                return json.load(report_file)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ReportValidationError(
                f"Could not read JSON report '{path.name}'."
            ) from error

    @staticmethod
    def _read_csv(path, required_fields):
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as report_file:
                reader = csv.DictReader(report_file, strict=True)
                fields = reader.fieldnames
                if not fields:
                    raise ReportValidationError(
                        f"CSV report '{path.name}' has no header."
                    )
                missing = required_fields - set(fields)
                if missing:
                    raise ReportValidationError(
                        f"CSV report '{path.name}' is missing required columns: "
                        f"{sorted(missing)}."
                    )
                rows = []
                for row_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise ReportValidationError(
                            f"CSV report '{path.name}' has malformed row {row_number}."
                        )
                    if not any(value not in (None, "") for value in row.values()):
                        continue
                    missing_values = [
                        field for field in required_fields if row.get(field) is None
                    ]
                    if missing_values:
                        raise ReportValidationError(
                            f"CSV report '{path.name}' row {row_number} is missing "
                            f"values for: {sorted(missing_values)}."
                        )
                    rows.append(row)
                return rows
        except ReportValidationError:
            raise
        except (OSError, UnicodeError, csv.Error) as error:
            raise ReportValidationError(
                f"Could not read CSV report '{path.name}'."
            ) from error

    @staticmethod
    def _parse_bool(value, label):
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
        raise ReportValidationError(f"{label} must be a boolean value.")

    @staticmethod
    def _parse_number(value, label, integer=False):
        if value is None or value == "":
            return None
        try:
            return int(value) if integer else float(value)
        except (TypeError, ValueError) as error:
            raise ReportValidationError(f"{label} must be numeric.") from error

    @staticmethod
    def _parse_json_cell(value, label):
        if value is None or value == "":
            return []
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            # Older CSV exports used Python repr() for list/dict cells. Parse
            # those literals safely while keeping JSON as the preferred format.
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError, TypeError) as error:
                raise ReportValidationError(
                    f"{label} must contain JSON-compatible data."
                ) from error

    def _normal_json_results(self, path):
        payload = self._parse_json(path)
        if isinstance(payload, list):
            results = payload
            metadata = {"evaluation_status": "LEGACY_UNKNOWN"}
        elif isinstance(payload, dict):
            results = payload.get("results")
            metadata = {
                key: payload[key]
                for key in (
                    "evaluation_status", "metric_summary",
                    "metric_failure_summaries", "successful_metric_count",
                    "failed_metric_count", "disabled_metric_count",
                    "unsupported_metric_count", "unavailable_metric_count",
                    "successful_metric_executions", "failed_metric_executions",
                )
                if key in payload
            }
            if metadata.get("evaluation_status") not in EVALUATION_STATUSES - {"LEGACY_UNKNOWN"}:
                raise ReportValidationError("Normal evaluation JSON has an invalid evaluation status.")
            if "metric_summary" in metadata and not isinstance(metadata["metric_summary"], dict):
                raise ReportValidationError("Normal evaluation metric_summary must be an object.")
            if "metric_failure_summaries" in metadata and not isinstance(metadata["metric_failure_summaries"], list):
                raise ReportValidationError("Normal evaluation metric_failure_summaries must be a list.")
        else:
            raise ReportValidationError(
                "Normal evaluation JSON must contain a question list or report object."
            )
        if not isinstance(results, list):
            raise ReportValidationError("Normal evaluation report results must be a list.")
        if not results:
            raise ReportValidationError("Normal evaluation JSON contains no question records.")
        for index, record in enumerate(results):
            self._require_fields(record, NORMAL_REQUIRED_FIELDS, f"Record {index}")
            if not isinstance(record["question_id"], str) or not isinstance(record["question"], str):
                raise ReportValidationError(f"Record {index} has invalid question fields.")
            self._parse_bool(record["answerable"], f"Record {index} answerable")
        return {"results": results, **metadata}

    def _normal_csv_results(self, path):
        fields = NORMAL_REQUIRED_FIELDS
        rows = self._read_csv(path, fields)
        if not rows:
            raise ReportValidationError("Normal evaluation CSV contains no question records.")
        results = []
        json_fields = {
            "relevant_sources", "retrieved_sources", "retrieved_chunks_details",
            "retrieved_contexts", "token_usage", "metric_statuses",
            "metric_failure_summary",
        }
        numeric_fields = {
            "latency_seconds", "precision@5", "recall@5", "mrr",
            "faithfulness", "answer_relevancy", "context_precision", "context_recall",
        }
        for row_number, row in enumerate(rows, start=2):
            parsed = dict(row)
            parsed["answerable"] = self._parse_bool(
                row["answerable"], f"Row {row_number} answerable"
            )
            for field in json_fields & row.keys():
                parsed[field] = self._parse_json_cell(row[field], f"Row {row_number} {field}")
            for field in numeric_fields & row.keys():
                parsed[field] = self._parse_number(row[field], f"Row {row_number} {field}")
            if "retrieved_chunks" in row:
                parsed["retrieved_chunks"] = self._parse_number(
                    row["retrieved_chunks"], f"Row {row_number} retrieved_chunks", integer=True
                )
            results.append(parsed)
        status = "LEGACY_UNKNOWN"
        if "evaluation_status" in rows[0]:
            statuses = {row.get("evaluation_status") for row in rows}
            if len(statuses) != 1 or next(iter(statuses)) not in EVALUATION_STATUSES - {"LEGACY_UNKNOWN"}:
                raise ReportValidationError("Normal evaluation CSV has inconsistent evaluation status.")
            status = next(iter(statuses))
        failure_summaries = []
        if results and "metric_failure_summary" in results[0]:
            failure_summaries = results[0]["metric_failure_summary"] or []
            if not isinstance(failure_summaries, list):
                raise ReportValidationError("Metric failure summary must be a list.")
        return {
            "results": results,
            "evaluation_status": status,
            "metric_failure_summaries": failure_summaries,
        }

    def _ab_json_report(self, path):
        payload = self._parse_json(path)
        self._require_fields(payload, AB_REQUIRED_FIELDS, "A/B report")
        if payload["collection_name"] != "advanced_rag_benchmark":
            raise ReportValidationError(
                "A/B report does not identify the benchmark collection."
            )
        if not isinstance(payload["summary"], dict) or not isinstance(payload["per_question"], list):
            raise ReportValidationError("A/B report summary or per_question has an invalid type.")
        if not payload["per_question"]:
            raise ReportValidationError("A/B report contains no per_question results.")
        if not isinstance(payload["total_questions"], int):
            raise ReportValidationError("A/B report total_questions must be an integer.")
        if payload["total_questions"] != len(payload["per_question"]):
            raise ReportValidationError("A/B report question count does not match per_question.")
        for index, paired in enumerate(payload["per_question"]):
            self._require_fields(
                paired, {"without_reranking", "with_reranking", "comparison"},
                f"A/B question {index}"
            )
            for configuration in ("without_reranking", "with_reranking"):
                result = paired[configuration]
                self._require_fields(
                    result,
                    {"question_id", "question", "answerable", "retrieved_sources", "metrics", "latency_seconds"},
                    f"A/B question {index} {configuration}"
                )
                if not isinstance(result["metrics"], dict):
                    raise ReportValidationError(
                        f"A/B question {index} {configuration} metrics must be an object."
                    )
        return payload

    def _ab_csv_results(self, path):
        rows = self._read_csv(path, AB_CSV_REQUIRED_FIELDS)
        if not rows:
            raise ReportValidationError("A/B CSV contains no question results.")
        results = []
        json_fields = {
            "relevant_sources", "a_retrieved_sources", "b_retrieved_sources",
            "relevant_sources_removed",
        }
        numeric_fields = {
            "a_precision@5", "a_recall@5", "a_mrr", "a_latency_seconds",
            "b_precision@5", "b_recall@5", "b_mrr", "b_latency_seconds",
            "metric_delta_sum",
        }
        for row_number, row in enumerate(rows, start=2):
            parsed = dict(row)
            parsed["answerable"] = self._parse_bool(
                row["answerable"], f"Row {row_number} answerable"
            )
            for field in json_fields:
                parsed[field] = self._parse_json_cell(row[field], f"Row {row_number} {field}")
            for field in numeric_fields:
                parsed[field] = self._parse_number(row[field], f"Row {row_number} {field}")
            results.append(parsed)
        return results

    def _legacy_rows(self, path, report_type):
        fields = (
            LEGACY_RETRIEVAL_FIELDS if report_type == "legacy_retrieval"
            else LEGACY_RERANKING_FIELDS
        )
        rows = self._read_csv(path, fields)
        if not rows:
            raise ReportValidationError(f"{path.name} contains no evaluation rows.")
        parsed_rows = []
        for row_number, row in enumerate(rows, start=2):
            if report_type == "legacy_retrieval":
                parsed_rows.append({
                    "query": row["Query"],
                    "method": row["Method"],
                    "precision@5": self._parse_number(row["Precision@5"], f"Row {row_number} Precision@5"),
                    "recall@5": self._parse_number(row["Recall@5"], f"Row {row_number} Recall@5"),
                    "mrr": self._parse_number(row["MRR"], f"Row {row_number} MRR"),
                    "retrieved_documents": [
                        value.strip() for value in row["Retrieved Documents"].split(",")
                        if value.strip()
                    ],
                })
            else:
                parsed_rows.append({
                    "query": row["query"],
                    "method": row["method"],
                    "precision@5": self._parse_number(row["precision_at_5"], f"Row {row_number} precision_at_5"),
                    "recall@5": self._parse_number(row["recall_at_5"], f"Row {row_number} recall_at_5"),
                    "mrr": self._parse_number(row["mrr"], f"Row {row_number} mrr"),
                    "latency_ms": self._parse_number(row["latency_ms"], f"Row {row_number} latency_ms"),
                })
        return parsed_rows

    def list_reports(self):
        """Return report metadata; invalid recognized files remain discoverable."""
        reports = []
        for report_id, entry in self._discover().items():
            metadata = {
                "report_id": report_id,
                "report_type": entry["report_type"],
                "files": dict(entry["files"]),
                "status": "available",
                "question_count": None,
                "created_at": None,
                "errors": [],
            }
            timestamp_match = re.fullmatch(
                r"rag_evaluation_.+_(\d{8}_\d{6}(?:_\d+)?)",
                report_id,
            )
            if timestamp_match:
                timestamp = timestamp_match.group(1)
                timestamp_format = (
                    "%Y%m%d_%H%M%S_%f"
                    if timestamp.count("_") == 2
                    else "%Y%m%d_%H%M%S"
                )
                try:
                    metadata["created_at"] = datetime.strptime(
                        timestamp, timestamp_format
                    ).isoformat()
                except ValueError:
                    pass
            formats = ["json", "csv"] if entry["report_type"] in {
                "normal_rag_evaluation", "retrieval_ab_comparison"
            } else ["csv"]
            for file_format in formats:
                filename = entry["files"].get(file_format)
                if filename is None:
                    continue
                try:
                    loaded = self._load_entry(entry, file_format)
                    if entry["report_type"] == "normal_rag_evaluation":
                        metadata["question_count"] = len(loaded["results"])
                    elif entry["report_type"] == "retrieval_ab_comparison":
                        metadata["question_count"] = loaded["total_questions"] if file_format == "json" else len(loaded["results"])
                        metadata["created_at"] = loaded.get("created_at") if file_format == "json" else metadata["created_at"]
                except EvaluationReportError as error:
                    metadata["errors"].append({"format": file_format, "message": str(error)})
            if metadata["errors"]:
                metadata["status"] = "invalid" if len(metadata["errors"]) == len(entry["files"]) else "partial"
            reports.append(metadata)
        return sorted(reports, key=lambda item: item["report_id"], reverse=True)

    def _get_entry(self, report_id, expected_type=None):
        if not isinstance(report_id, str) or not report_id or Path(report_id).name != report_id or "/" in report_id or "\\" in report_id:
            raise ReportNotFoundError("Invalid report selection.")
        entry = self._discover().get(report_id)
        if entry is None:
            raise ReportNotFoundError(f"Report '{report_id}' was not found.")
        if expected_type and entry["report_type"] != expected_type:
            raise EvaluationReportError(
                f"Report '{report_id}' is not a {expected_type} report."
            )
        return entry

    def _load_entry(self, entry, file_format):
        filename = entry["files"].get(file_format)
        if filename is None:
            raise ReportNotFoundError(f"Report has no {file_format.upper()} file.")
        path = self._safe_file(filename)
        report_type = entry["report_type"]
        if report_type == "normal_rag_evaluation":
            report = (
                self._normal_json_results(path) if file_format == "json"
                else self._normal_csv_results(path)
            )
            return {"metadata": self._metadata(entry), "format": file_format, **report}
        if report_type == "retrieval_ab_comparison":
            if file_format == "json":
                return self._ab_json_report(path)
            return {
                "metadata": self._metadata(entry),
                "format": file_format,
                "results": self._ab_csv_results(path),
            }
        rows = self._legacy_rows(path, report_type)
        return {"metadata": self._metadata(entry), "format": file_format, "results": rows}

    @staticmethod
    def _metadata(entry):
        return {
            "report_id": entry["report_id"],
            "report_type": entry["report_type"],
            "files": dict(entry["files"]),
        }

    def get_report_metadata(self, report_id):
        entry = self._get_entry(report_id)
        listing = next(
            (report for report in self.list_reports() if report["report_id"] == report_id),
            None,
        )
        if listing is None:
            raise ReportNotFoundError(f"Report '{report_id}' was not found.")
        return listing

    def load_normal_evaluation(self, report_id, file_format=None):
        entry = self._get_entry(report_id, "normal_rag_evaluation")
        selected_format = file_format or ("json" if "json" in entry["files"] else "csv")
        return self._load_entry(entry, selected_format)

    def load_ab_comparison(self, report_id, file_format=None):
        entry = self._get_entry(report_id, "retrieval_ab_comparison")
        selected_format = file_format or ("json" if "json" in entry["files"] else "csv")
        return self._load_entry(entry, selected_format)

    def load_legacy_retrieval(self):
        entry = self._get_entry("legacy_retrieval", "legacy_retrieval")
        return self._load_entry(entry, "csv")

    def load_legacy_reranking(self):
        entry = self._get_entry("legacy_reranking", "legacy_reranking")
        return self._load_entry(entry, "csv")

    def get_question_results(self, report_id, question_id=None):
        entry = self._get_entry(report_id)
        loaded = self._load_entry(
            entry,
            "json" if "json" in entry["files"] else "csv",
        )
        if entry["report_type"] == "retrieval_ab_comparison" and "per_question" in loaded:
            results = loaded["per_question"]
            if question_id is None:
                return results
            return [
                result for result in results
                if result.get("without_reranking", {}).get("question_id") == question_id
            ]
        results = loaded["results"]
        if question_id is None:
            return results
        return [
            result for result in results
            if result.get("question_id", result.get("query")) == question_id
        ]
