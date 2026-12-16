import os

from openai import OpenAI
from google import genai
from google.genai import types

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from configs.ragas_config import RAGAS_CONFIG
from src.evaluation.resource_cleanup import close_resources, raise_with_cleanup


class ConsistentGoogleEmbeddings(GoogleEmbeddings):
    """
    Google embedding adapter that embeds texts individually.

    Avoids inconsistent batch responses and ensures every
    embedding uses the configured 3072-dimensional output.
    """

    def embed_texts(self, texts, **kwargs):

        if not texts:
            return []

        return [
            self.embed_text(text, **kwargs)
            for text in texts
        ]


class RAGASEvaluationEngine:

    def __init__(self):

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not configured."
            )

        self.llm_client = None
        self.google_client = None
        try:
            self.llm_client = OpenAI(
                api_key=api_key,
                base_url=(
                    "https://generativelanguage.googleapis.com/v1beta/openai/"
                ),
                timeout=RAGAS_CONFIG["timeout"],
                max_retries=RAGAS_CONFIG["max_retries"]
            )

            self.llm = llm_factory(
                model=RAGAS_CONFIG["llm_model"],
                provider="openai",
                client=self.llm_client,
                temperature=RAGAS_CONFIG["temperature"]
            )

            self.google_client = genai.Client(api_key=api_key)

            embedding_config = types.EmbedContentConfig(
                output_dimensionality=3072
            )

            self.embeddings = ConsistentGoogleEmbeddings(
                client=self.google_client,
                model=RAGAS_CONFIG["embedding_model"],
                config=embedding_config
            )

            self.metrics = {

            "faithfulness": Faithfulness(
                llm=self.llm
            ),

            "answer_relevancy": AnswerRelevancy(
                llm=self.llm,
                embeddings=self.embeddings
            ),

            "context_precision": ContextPrecision(
                llm=self.llm
            ),

            "context_recall": ContextRecall(
                llm=self.llm
            )

            }
        except BaseException as error:
            raise_with_cleanup(
                error, (self.google_client, self.llm_client)
            )

    def get_metric(self, metric_name):

        if metric_name not in self.metrics:
            raise ValueError(
                f"Unknown RAGAS metric: {metric_name}"
            )

        return self.metrics[metric_name]

    def get_available_metrics(self):

        return list(self.metrics.keys())

    def close(self):
        close_resources((self.llm_client, self.google_client))
