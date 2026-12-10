import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient, models

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL")

DB_PATH = "data/qdrant_storage"
COLLECTION_NAME = "advanced_rag_documents"
VECTOR_SIZE = 3072

gemini = genai.Client(api_key=GOOGLE_API_KEY)

qdrant = QdrantClient(path=DB_PATH)

print("\nGenerating Gemini Embedding...")

response = gemini.models.embed_content(
    model=EMBEDDING_MODEL,
    contents="Retrieval Augmented Generation combines document retrieval with language generation."
)

vector = response.embeddings[0].values

print("Embedding generated!")
print("Dimensions:", len(vector))

print("\nStoring Vector in Qdrant...")

qdrant.upsert(
    collection_name=COLLECTION_NAME,
    points=[
        models.PointStruct(
            id=2,
            vector=vector,
            payload={
                "document": "integration_test.txt",
                "content": "Testing Gemini and Qdrant integration."
            }
        )
    ]
)

print("Vector stored successfully!")

print("\nTesting Similarity Search...")

results = qdrant.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,
    limit=1
)

for result in results.points:
    print("Document:", result.payload["document"])
    print("Score:", result.score)

print("\nCleaning Up Test Data...")

qdrant.delete(
    collection_name=COLLECTION_NAME,
    points_selector=models.PointIdsList(
        points=[1, 2]
    )
)

print("Test vectors removed!")

qdrant.close()

print("\nALL INTEGRATION TESTS PASSED!")