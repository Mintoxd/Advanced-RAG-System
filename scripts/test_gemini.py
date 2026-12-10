import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

model = os.getenv("GEMINI_MODEL")
embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL")

print("\nTesting Gemini Generation...")

try:
    response = client.models.generate_content(
        model=model,
        contents="Explain RAG in one sentence."
    )
    print("Generation successful!")
    print(response.text)

except Exception as e:
    print("Generation failed:", e)

print("\nTesting Gemini Embeddings...")

try:
    response = client.models.embed_content(
        model=embedding_model,
        contents="Advanced RAG System"
    )
    print("Embedding successful!")
    print("Dimensions:", len(response.embeddings[0].values))

except Exception as e:
    print("Embedding failed:", e)