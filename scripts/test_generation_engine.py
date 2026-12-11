import sys

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.generation.generation_engine import GenerationEngine


engine = GenerationEngine()


context = """
Document: rag_overview.pdf

Retrieval Augmented Generation (RAG) combines information
retrieval with generative language models.

RAG retrieves relevant information from external documents
and provides that information as context to a language model.

This helps reduce hallucinations because the model can
generate answers grounded in retrieved information.
"""


question = "How does RAG help reduce hallucinations?"


print("\nGENERATING ANSWER...\n")

result = engine.generate(
    question=question,
    context=context
)


assert result["answer"]

assert result["model"]

print("=" * 60)

print("QUESTION:")
print(question)

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nMODEL:")
print(result["model"])

print("\nTOKEN USAGE:")
print(result["usage"])

print("=" * 60)

print("\nGENERATION ENGINE TEST PASSED!")