from types import SimpleNamespace

import pytest

from configs.generation_config import GENERATION_CONFIG
from configs.runtime_validation import validate_generation_config
from src.generation.citation_manager import CitationManager
from src.generation.context_builder import ContextBuilder
from src.generation.prompt_templates import SYSTEM_PROMPT, USER_PROMPT
import src.generation.generation_engine as generation_engine_module


def test_source_labels_remain_context_managed_and_citations_are_verified():
    context_result = ContextBuilder().build_context([{
        "id": "chunk-1",
        "content": "The archive was established in 1984.",
        "metadata": {
            "filename": "archive.pdf",
            "document_id": "archive-document",
            "page_number": 2,
        },
    }])

    assert "include_sources" not in GENERATION_CONFIG
    assert "[S1]" in context_result["context"]
    assert context_result["sources"][0]["filename"] == "archive.pdf"
    assert "Include appropriate source citations." in USER_PROMPT
    assert "only citation tokens present in the retrieved context" in SYSTEM_PROMPT

    checked = CitationManager().validate_citations(
        "The archive was established in 1984 [S1]. Unknown source [S99].",
        context_result["sources"],
    )
    assert checked["verified_citations"] == context_result["sources"]
    assert checked["invalid_citations"] == ["[S99]"]
    assert "[Unverified citation omitted]" in checked["answer"]


@pytest.mark.parametrize(
    "option", ["include_sources", "streaming"]
)
@pytest.mark.parametrize("value", [True, False])
def test_removed_generation_options_are_rejected(option, value):
    config = dict(GENERATION_CONFIG)
    config[option] = value

    with pytest.raises(ValueError, match="Unsupported generation configuration"):
        validate_generation_config(config)


def test_generation_uses_synchronous_invoke_without_streaming_options(monkeypatch):
    calls = {"llm": None, "invoke": []}

    class FakeChain:
        def invoke(self, inputs):
            calls["invoke"].append(inputs)
            return SimpleNamespace(
                content="Verified answer [S1].",
                usage_metadata={"input_tokens": 8, "output_tokens": 3},
            )

    class FakePrompt:
        def __or__(self, llm):
            return FakeChain()

    def fake_chat_model(**kwargs):
        calls["llm"] = kwargs
        return object()

    monkeypatch.setattr(
        generation_engine_module, "validate_google_api_key", lambda: None
    )
    monkeypatch.setattr(
        generation_engine_module, "validate_generation_config", lambda config: None
    )
    monkeypatch.setattr(
        generation_engine_module, "get_rag_prompt", lambda: FakePrompt()
    )
    monkeypatch.setattr(
        generation_engine_module, "ChatGoogleGenerativeAI", fake_chat_model
    )

    engine = generation_engine_module.GenerationEngine()
    result = engine.generate("Question?", "Context with [S1].")

    assert calls["invoke"] == [{
        "question": "Question?",
        "context": "Context with [S1].",
    }]
    assert calls["llm"]["model"] == GENERATION_CONFIG["model"]
    assert "streaming" not in calls["llm"]
    assert "include_sources" not in calls["llm"]
    assert result == {
        "answer": "Verified answer [S1].",
        "model": GENERATION_CONFIG["model"],
        "usage": {"input_tokens": 8, "output_tokens": 3},
    }


def test_empty_context_uses_existing_fallback_without_invoking_model(monkeypatch):
    engine = generation_engine_module.GenerationEngine.__new__(
        generation_engine_module.GenerationEngine
    )
    engine.model_name = "test-model"
    engine.chain = SimpleNamespace(
        invoke=lambda inputs: pytest.fail("Empty context must not call the model")
    )

    result = engine.generate("Question?", "")

    assert result == {
        "answer": "I could not find sufficient information in the provided documents.",
        "model": "test-model",
        "usage": {},
    }
