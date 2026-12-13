import sys
from pathlib import Path

# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.evaluation_config import EVALUATION_CONFIG


def test_evaluation_config():

    assert EVALUATION_CONFIG["minimum_dataset_size"] == 20

    assert EVALUATION_CONFIG["enable_ragas"] is True

    assert EVALUATION_CONFIG["enable_retrieval_evaluation"] is True

    assert EVALUATION_CONFIG["enable_latency_tracking"] is True

    assert EVALUATION_CONFIG["enable_cost_tracking"] is True

    assert "faithfulness" in EVALUATION_CONFIG["ragas_metrics"]

    assert "answer_relevancy" in EVALUATION_CONFIG["ragas_metrics"]

    assert "context_precision" in EVALUATION_CONFIG["ragas_metrics"]

    assert "context_recall" in EVALUATION_CONFIG["ragas_metrics"]

    print("EVALUATION CONFIGURATION TEST PASSED!")


if __name__ == "__main__":

    test_evaluation_config()