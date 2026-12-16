from langchain_google_genai import ChatGoogleGenerativeAI

from configs.generation_config import GENERATION_CONFIG
from configs.runtime_validation import validate_generation_config, validate_google_api_key
from src.generation.prompt_templates import get_rag_prompt


class GenerationEngine:

    def __init__(self):

        self.model_name = GENERATION_CONFIG["model"]

        validate_google_api_key()
        validate_generation_config(GENERATION_CONFIG)

        self.prompt = get_rag_prompt()

        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=GENERATION_CONFIG["temperature"],
            max_output_tokens=GENERATION_CONFIG["max_output_tokens"],
            top_p=GENERATION_CONFIG["top_p"],
            top_k=GENERATION_CONFIG["top_k"]
        )

        self.chain = self.prompt | self.llm

    def extract_text(self, content):

        if isinstance(content, str):
            return content

        if isinstance(content, list):

            text_parts = []

            for block in content:

                if isinstance(block, str):
                    text_parts.append(block)

                elif isinstance(block, dict):

                    if block.get("type") == "text":
                        text_parts.append(
                            block.get("text", "")
                        )

            return "\n".join(
                part for part in text_parts if part
            )

        raise TypeError(
            f"Unsupported Gemini response content type: "
            f"{type(content).__name__}"
        )

    def generate(self, question, context):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not context or not context.strip():

            return {
                "answer": (
                    "I could not find sufficient information "
                    "in the provided documents."
                ),
                "model": self.model_name,
                "usage": {}
            }

        response = self.chain.invoke({
            "question": question,
            "context": context
        })

        answer = self.extract_text(response.content)

        usage = response.usage_metadata or {}

        return {
            "answer": answer,
            "model": self.model_name,
            "usage": usage
        }
