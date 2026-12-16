import time

from configs.evaluation_config import EVALUATION_CONFIG
from configs.runtime_validation import validate_evaluation_config
from src.evaluation.evaluation_status import build_evaluation_summary, sanitize_error
from src.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)
RETRIEVAL_METRICS = ("precision@5", "recall@5", "mrr")


class AutomatedRAGEvaluator:
    def __init__(self, rag_pipeline, config=None):
        if config is not None:
            validate_evaluation_config(config)
        self.rag_pipeline = rag_pipeline
        self.evaluation_config = dict(
            EVALUATION_CONFIG if config is None else config
        )
        self.ragas_engine = None
        self.results = []
        self.status_summary = None
        self.last_metric_statuses = {}

    def _config(self):
        # Keep compatibility with instances created directly in older tests.
        return getattr(self, "evaluation_config", EVALUATION_CONFIG)

    @staticmethod
    def _names(value):
        if isinstance(value, (list, tuple)) and all(
            isinstance(name, str) for name in value
        ):
            return list(dict.fromkeys(value))
        return []

    @staticmethod
    def _status(status, reason, attempted=False, value=None):
        return {
            "status": status,
            "value": value,
            "attempted": attempted,
            "unavailable_reason": reason,
        }

    def extract_retrieved_sources(self, result):
        retrieved_sources = result.get("retrieved_sources", [])
        filenames = []
        for source in retrieved_sources:
            filename = source.get("filename")
            if filename and filename not in filenames:
                filenames.append(filename)
        return filenames

    def _get_ragas_engine(self):
        engine = getattr(self, "ragas_engine", None)
        if engine is None:
            from src.evaluation.ragas_engine import RAGASEvaluationEngine

            engine = RAGASEvaluationEngine()
            self.ragas_engine = engine
        return engine

    async def evaluate_ragas(
        self, question, answer, contexts, reference, answerable
    ):
        config = self._config()
        configured_names = self._names(config.get("ragas_metrics", ()))
        configured = set(configured_names)
        scores = {name: None for name in RAGAS_METRICS}
        statuses = {
            name: self._status(
                "disabled", "Metric is not included in the configured RAGAS metric list."
            )
            for name in RAGAS_METRICS
            if name not in configured
        }

        for name in configured_names:
            if name not in RAGAS_METRICS:
                scores[name] = None
                statuses[name] = self._status(
                    "unsupported", "Unknown RAGAS metric name."
                )

        if not config.get("enable_ragas", True):
            for name in configured_names:
                if name in RAGAS_METRICS:
                    scores[name] = None
                    statuses[name] = self._status(
                        "disabled", "RAGAS evaluation is disabled by configuration."
                    )
            self.last_metric_statuses = statuses
            return scores

        runnable = []
        for name in configured_names:
            if name not in RAGAS_METRICS:
                continue
            if not answer:
                statuses[name] = self._status(
                    "unavailable", "No generated answer was available."
                )
            elif name in {"context_precision", "context_recall"} and not answerable:
                statuses[name] = self._status(
                    "unavailable", "Question is marked unanswerable."
                )
            elif name == "faithfulness" and not contexts:
                statuses[name] = self._status(
                    "unavailable", "No retrieved contexts were available."
                )
            else:
                runnable.append(name)

        if not runnable:
            self.last_metric_statuses = statuses
            return scores

        try:
            engine = self._get_ragas_engine()
        except Exception as error:
            safe_error = sanitize_error(error)
            for name in runnable:
                statuses[name] = {
                    "status": "failure",
                    "value": None,
                    "attempted": True,
                    "error": safe_error,
                }
            self.last_metric_statuses = statuses
            return scores

        for metric_name in runnable:
            try:
                metric = engine.get_metric(metric_name)
                if metric_name == "faithfulness":
                    metric_result = await metric.ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    )
                elif metric_name == "answer_relevancy":
                    metric_result = await metric.ascore(
                        user_input=question, response=answer
                    )
                else:
                    metric_result = await metric.ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    )

                value = metric_result.value
                scores[metric_name] = value
                if value is None:
                    statuses[metric_name] = {
                        "status": "success",
                        "value": None,
                        "attempted": True,
                        "unavailable_reason": "The metric returned no value.",
                    }
                else:
                    statuses[metric_name] = {
                        "status": "success",
                        "value": value,
                        "attempted": True,
                    }
            except Exception as error:
                safe_error = sanitize_error(error)
                print(
                    f"RAGAS error [{metric_name}]: "
                    f"{safe_error['type']}: {safe_error['message']}"
                )
                statuses[metric_name] = {
                    "status": "failure",
                    "value": None,
                    "attempted": True,
                    "error": safe_error,
                }

        self.last_metric_statuses = statuses
        return scores

    def _evaluate_retrieval(self, retrieved_sources, relevant_sources, answerable):
        config = self._config()
        configured_names = self._names(config.get("retrieval_metrics", ()))
        configured = set(configured_names)
        scores = {name: None for name in RETRIEVAL_METRICS}
        statuses = {
            name: self._status(
                "disabled", "Metric is not included in the configured retrieval metric list."
            )
            for name in RETRIEVAL_METRICS
            if name not in configured
        }

        for name in configured_names:
            if name not in RETRIEVAL_METRICS:
                scores[name] = None
                statuses[name] = self._status(
                    "unsupported", "Unknown retrieval metric name."
                )

        for name in configured_names:
            if name not in RETRIEVAL_METRICS:
                continue
            if not config.get("enable_retrieval_evaluation", True):
                statuses[name] = self._status(
                    "disabled", "Retrieval evaluation is disabled by configuration."
                )
                continue
            if not answerable:
                statuses[name] = self._status(
                    "unavailable", "Question is marked unanswerable."
                )
                continue

            if name == "precision@5":
                value = precision_at_k(retrieved_sources, relevant_sources, 5)
            elif name == "recall@5":
                value = recall_at_k(retrieved_sources, relevant_sources, 5)
            else:
                value = reciprocal_rank(retrieved_sources, relevant_sources)
            scores[name] = value
            if value is None:
                statuses[name] = self._status(
                    "unavailable", "No relevant sources were available.", attempted=True
                )
            else:
                statuses[name] = {
                    "status": "success", "value": value, "attempted": True
                }
        return scores, statuses

    async def evaluate_question(self, record):
        question_id = record["question_id"]
        question = record["question"]
        reference = record["reference"]
        relevant_sources = record["relevant_sources"]
        answerable = record["answerable"]

        print("\n" + "-" * 65)
        print(f"Evaluating {question_id}: {question}")

        config = self._config()
        latency_enabled = bool(config.get("enable_latency_tracking", True))
        start_time = time.perf_counter() if latency_enabled else None
        rag_result = self.rag_pipeline.ask(
            question=question,
            limit=5,
            rerank=False,
        )
        latency = (
            round(time.perf_counter() - start_time, 4)
            if latency_enabled else None
        )

        answer = rag_result["answer"]
        contexts = rag_result.get("retrieved_contexts", [])
        retrieved_sources = self.extract_retrieved_sources(rag_result)
        retrieved_chunks_details = rag_result.get("retrieved_chunks_details", [])

        retrieval_scores, retrieval_statuses = self._evaluate_retrieval(
            retrieved_sources, relevant_sources, answerable
        )
        ragas_scores = await self.evaluate_ragas(
            question=question,
            answer=answer,
            contexts=contexts,
            reference=reference,
            answerable=answerable,
        )

        metric_statuses = {
            **retrieval_statuses,
            **self.last_metric_statuses,
            "latency_seconds": (
                {"status": "success", "value": latency, "attempted": True}
                if latency_enabled
                else self._status(
                    "disabled", "Latency tracking is disabled by configuration."
                )
            ),
            "cost": self._status(
                "unsupported",
                "Cost calculation is not implemented; no cost is inferred.",
            ),
        }
        evaluation_result = {
            "question_id": question_id,
            "question": question,
            "category": record["category"],
            "difficulty": record["difficulty"],
            "answerable": answerable,
            "reference": reference,
            "generated_answer": answer,
            "relevant_sources": relevant_sources,
            "retrieved_sources": retrieved_sources,
            "retrieved_chunks": rag_result.get("retrieved_chunks", 0),
            "retrieved_chunks_details": retrieved_chunks_details,
            "retrieved_contexts": contexts,
            "latency_seconds": latency,
            "model": rag_result.get("model"),
            "token_usage": rag_result.get("usage", {}),
            **retrieval_scores,
            **ragas_scores,
            "metric_statuses": metric_statuses,
        }
        self.results.append(evaluation_result)

        print("\nRESULTS:")
        print("Latency:", f"{latency:.4f} seconds" if latency is not None else "N/A")
        print("Retrieved sources:", retrieved_sources)
        print("Retrieved chunks:", len(retrieved_chunks_details))
        for metric, score in {**retrieval_scores, **ragas_scores}.items():
            print(f"{metric}: {score:.4f}" if score is not None else f"{metric}: N/A")
        return evaluation_result

    async def run(self, records):
        total = len(records)
        print("\n" + "=" * 65)
        print("AUTOMATED RAG EVALUATION")
        print("=" * 65)
        print("Questions:", total)
        for index, record in enumerate(records, start=1):
            print(f"\nProgress: {index}/{total}")
            await self.evaluate_question(record)
        self.status_summary = build_evaluation_summary(self.results)
        print("\nEvaluation status:", self.status_summary["evaluation_status"])
        print("Evaluation completed.")
        return self.results

    def close(self):
        if self.ragas_engine:
            self.ragas_engine.close()
