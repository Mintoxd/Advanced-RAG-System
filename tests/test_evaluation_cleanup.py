import pytest

from src.evaluation.resource_cleanup import close_resources, raise_with_cleanup


class Client:
    def __init__(self, error=None):
        self.error = error
        self.close_attempted = False

    def close(self):
        self.close_attempted = True
        if self.error:
            raise self.error


def test_both_ragas_clients_are_closed_when_first_close_fails():
    from src.evaluation.ragas_engine import RAGASEvaluationEngine

    first = Client(RuntimeError("OpenAI close failed"))
    second = Client()
    engine = RAGASEvaluationEngine.__new__(RAGASEvaluationEngine)
    engine.llm_client = first
    engine.google_client = second

    with pytest.raises(RuntimeError, match="OpenAI close failed"):
        engine.close()

    assert first.close_attempted is True
    assert second.close_attempted is True


def test_all_cleanup_failures_are_reported():
    first_error = RuntimeError("first close failed")
    second_error = RuntimeError("second close failed")
    first, second = Client(first_error), Client(second_error)

    with pytest.raises(ExceptionGroup) as raised:
        close_resources((first, second))

    assert raised.value.exceptions == (first_error, second_error)
    assert first.close_attempted and second.close_attempted


def test_primary_evaluation_error_is_preserved_with_cleanup_error():
    primary = ValueError("evaluation failed")
    cleanup = RuntimeError("evaluator close failed")
    evaluator = Client(cleanup)
    pipeline = Client()

    with pytest.raises(ValueError) as raised:
        raise_with_cleanup(primary, (evaluator, pipeline))

    assert raised.value is primary
    assert raised.value.__cause__ is cleanup
    assert evaluator.close_attempted and pipeline.close_attempted
