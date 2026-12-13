import sys
import asyncio
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ragas_engine import RAGASEvaluationEngine


async def main():
    print("\n" + "=" * 60)
    print("RAGAS COMPLETE METRIC SCORING TEST")
    print("=" * 60)

    engine = None

    question = "What is Retrieval-Augmented Generation?"

    context = [
        (
            "Retrieval-Augmented Generation (RAG) combines "
            "information retrieval with text generation. "
            "It retrieves relevant information from an external "
            "knowledge source and provides that information "
            "to a language model as context."
        )
    ]

    answer = (
        "RAG combines information retrieval and text generation. "
        "It retrieves relevant information from an external "
        "knowledge source and supplies it to a language model "
        "as context."
    )

    reference = (
        "Retrieval-Augmented Generation combines a retrieval "
        "component with a generative model. It retrieves relevant "
        "external information and uses it to generate a response."
    )

    try:
        engine = RAGASEvaluationEngine()

        test_cases = {
            "answer_relevancy": {
                "user_input": question,
                "response": answer
            },
            "context_precision": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": context
            },
            "context_recall": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": context
            }
        }

        for metric_name, inputs in test_cases.items():

            print(f"\nEvaluating: {metric_name}")
            metric = engine.get_metric(metric_name)

            result = await metric.ascore(**inputs)

            print("Result:", result)

            assert result.value is not None
            assert 0.0 <= result.value <= 1.0

            print(f"Score: {result.value:.4f}")
            print("-" * 40)

        print("\n" + "=" * 60)
        print("ALL REMAINING RAGAS METRICS PASSED")
        print("=" * 60)

    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    asyncio.run(main())