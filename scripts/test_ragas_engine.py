import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ragas_engine import RAGASEvaluationEngine
from configs.ragas_config import RAGAS_CONFIG


def main():

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION ENGINE TEST")
    print("=" * 60)

    engine = None

    try:

        print("\nInitializing RAGAS evaluation engine...")

        engine = RAGASEvaluationEngine()

        print("\nLLM Model:")
        print(RAGAS_CONFIG["llm_model"])

        print("\nEmbedding Model:")
        print(RAGAS_CONFIG["embedding_model"])

        print("\nAvailable Metrics:")

        metrics = engine.get_available_metrics()

        for metric in metrics:
            print(f"[OK] {metric}")

        assert len(metrics) == 4

        assert "faithfulness" in metrics
        assert "answer_relevancy" in metrics
        assert "context_precision" in metrics
        assert "context_recall" in metrics

        print("\nTesting metric retrieval...")

        for metric_name in metrics:

            metric = engine.get_metric(metric_name)

            assert metric is not None

            print(f"[OK] {metric_name} initialized")

        print("\n" + "=" * 60)
        print("RAGAS ENGINE INITIALIZATION PASSED")
        print("=" * 60)

    finally:

        if engine is not None:
            engine.close()


if __name__ == "__main__":
    main()