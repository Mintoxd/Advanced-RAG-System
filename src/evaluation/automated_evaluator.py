import time

from src.evaluation.ragas_engine import RAGASEvaluationEngine
from src.evaluation.retrieval_metrics import evaluate_retrieval


class AutomatedRAGEvaluator:

    def __init__(self, rag_pipeline):

        self.rag_pipeline = rag_pipeline
        self.ragas_engine = RAGASEvaluationEngine()
        self.results = []

    # --------------------------------------------------
    # EXTRACT RETRIEVED SOURCES
    # --------------------------------------------------

    def extract_retrieved_sources(self, result):

        retrieved_sources = result.get(
            "retrieved_sources",
            []
        )

        filenames = []

        for source in retrieved_sources:

            filename = source.get("filename")

            if filename and filename not in filenames:
                filenames.append(filename)

        return filenames

    # --------------------------------------------------
    # EVALUATE RAGAS METRICS
    # --------------------------------------------------

    async def evaluate_ragas(
        self,
        question,
        answer,
        contexts,
        reference,
        answerable
    ):

        scores = {}

        if not answer:
            return scores

        metrics_to_run = [
            "faithfulness",
            "answer_relevancy"
        ]

        if answerable:

            metrics_to_run.extend([
                "context_precision",
                "context_recall"
            ])

        for metric_name in metrics_to_run:

            try:

                metric = self.ragas_engine.get_metric(
                    metric_name
                )

                if metric_name == "faithfulness":

                    if not contexts:
                        scores[metric_name] = None
                        continue

                    metric_result = await metric.ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts
                    )

                elif metric_name == "answer_relevancy":

                    metric_result = await metric.ascore(
                        user_input=question,
                        response=answer
                    )

                elif metric_name == "context_precision":

                    metric_result = await metric.ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts
                    )

                elif metric_name == "context_recall":

                    metric_result = await metric.ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts
                    )

                scores[metric_name] = metric_result.value

            except Exception as error:

                print(
                    f"RAGAS error [{metric_name}]: {error}"
                )

                scores[metric_name] = None

        return scores

    # --------------------------------------------------
    # EVALUATE SINGLE QUESTION
    # --------------------------------------------------

    async def evaluate_question(self, record):

        question_id = record["question_id"]
        question = record["question"]
        reference = record["reference"]
        relevant_sources = record["relevant_sources"]
        answerable = record["answerable"]

        print("\n" + "-" * 65)
        print(f"Evaluating {question_id}: {question}")

        # STEP 1: GENERATE ANSWER

        start_time = time.perf_counter()

        rag_result = self.rag_pipeline.ask(
            question=question,
            limit=5,
            rerank=False
        )

        latency = time.perf_counter() - start_time

        answer = rag_result["answer"]

        contexts = rag_result.get(
            "retrieved_contexts",
            []
        )

        # STEP 2: EXTRACT RETRIEVED INFORMATION

        retrieved_sources = self.extract_retrieved_sources(
            rag_result
        )

        retrieved_chunks_details = rag_result.get(
            "retrieved_chunks_details",
            []
        )

        # STEP 3: RETRIEVAL METRICS

        if answerable:

            retrieval_scores = evaluate_retrieval(
                retrieved_ids=retrieved_sources,
                relevant_ids=relevant_sources,
                k=5
            )

        else:

            retrieval_scores = {
                "precision@5": None,
                "recall@5": None,
                "mrr": None
            }

        # STEP 4: RAGAS METRICS

        print("Running RAGAS evaluation...")

        ragas_scores = await self.evaluate_ragas(
            question=question,
            answer=answer,
            contexts=contexts,
            reference=reference,
            answerable=answerable
        )

        # STEP 5: COLLECT RESULTS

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

            "retrieved_chunks": rag_result.get(
                "retrieved_chunks",
                0
            ),

            "retrieved_chunks_details": retrieved_chunks_details,

            "retrieved_contexts": contexts,

            "latency_seconds": round(latency, 4),

            "model": rag_result.get("model"),

            "token_usage": rag_result.get("usage", {}),

            **retrieval_scores,

            **ragas_scores

        }

        self.results.append(evaluation_result)

        # STEP 6: DISPLAY RESULTS

        print("\nRESULTS:")

        print("Latency:", round(latency, 4), "seconds")

        print("Retrieved sources:", retrieved_sources)

        print("Retrieved chunks:", len(retrieved_chunks_details))

        for metric, score in {
            **retrieval_scores,
            **ragas_scores
        }.items():

            if score is not None:
                print(f"{metric}: {score:.4f}")
            else:
                print(f"{metric}: N/A")

        return evaluation_result

    # --------------------------------------------------
    # RUN EVALUATION
    # --------------------------------------------------

    async def run(self, records):

        total = len(records)

        print("\n" + "=" * 65)
        print("AUTOMATED RAG EVALUATION")
        print("=" * 65)

        print("Questions:", total)

        for index, record in enumerate(records, start=1):

            print(f"\nProgress: {index}/{total}")

            await self.evaluate_question(record)

        print("\nEvaluation completed.")

        return self.results

    # --------------------------------------------------
    # CLOSE RESOURCES
    # --------------------------------------------------

    def close(self):

        if self.ragas_engine:
            self.ragas_engine.close()