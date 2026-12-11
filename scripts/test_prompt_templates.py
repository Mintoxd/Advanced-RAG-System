import sys

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.generation.prompt_templates import (
    get_rag_prompt,
    SYSTEM_PROMPT,
    USER_PROMPT
)


prompt = get_rag_prompt()

formatted_prompt = prompt.format_messages(
    context="RAG retrieves relevant documents to provide grounded answers.",
    question="What is RAG?"
)

assert len(formatted_prompt) == 2

assert "RAG retrieves relevant documents" in formatted_prompt[0].content

assert "What is RAG?" in formatted_prompt[1].content

assert "Do not invent facts" in SYSTEM_PROMPT

assert "citations" in SYSTEM_PROMPT.lower()

assert "{context}" in SYSTEM_PROMPT

assert "{question}" in USER_PROMPT

print("Prompt template created successfully.")

print("\nSYSTEM MESSAGE:")
print(formatted_prompt[0].content)

print("\nUSER MESSAGE:")
print(formatted_prompt[1].content)

print("\nPROMPT TEMPLATE TEST PASSED!")