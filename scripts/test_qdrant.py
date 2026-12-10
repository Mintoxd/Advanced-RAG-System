from qdrant_client import QdrantClient, models
from pathlib import Path

DB_PATH = "data/qdrant_storage"
COLLECTION_NAME = "advanced_rag_documents"
VECTOR_SIZE = 3072

Path(DB_PATH).mkdir(parents=True, exist_ok=True)

client = QdrantClient(path=DB_PATH)

print("\nTesting Qdrant Connection...")

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

print("Collection ready!")

print("\nTesting Vector Insertion...")

sample_vector = [0.0] * VECTOR_SIZE
sample_vector[0] = 1.0

client.upsert(
    collection_name=COLLECTION_NAME,
    points=[
        models.PointStruct(
            id=1,
            vector=sample_vector,
            payload={
                "document": "test_document.pdf",
                "content": "This is a test document for Advanced RAG."
            }
        )
    ]
)

print("Vector inserted successfully!")

print("\nTesting Similarity Search...")

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=sample_vector,
    limit=1
)

for result in results.points:
    print("Document:", result.payload["document"])
    print("Similarity Score:", result.score)

print("\nAll Qdrant tests passed!")

client.close()