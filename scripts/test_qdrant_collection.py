import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import QdrantClient, models
from configs.qdrant_config import QDRANT_CONFIG


client = QdrantClient(
    path=QDRANT_CONFIG["storage_path"]
)

collection_name = QDRANT_CONFIG["collection_name"]

try:
    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=QDRANT_CONFIG["vector_size"],
                distance=models.Distance.COSINE
            )
        )

        print("Collection created successfully!")

    else:
        print("Collection already exists.")

    collection = client.get_collection(collection_name)

    vector_config = collection.config.params.vectors

    assert vector_config.size == QDRANT_CONFIG["vector_size"]
    assert vector_config.distance == models.Distance.COSINE

    print("\nQDRANT COLLECTION CONFIGURATION")
    print("--------------------------------")
    print("Collection:", collection_name)
    print("Vector dimensions:", vector_config.size)
    print("Distance metric:", vector_config.distance)
    print("Points stored:", collection.points_count)

    print("\nQDRANT COLLECTION TEST PASSED!")

finally:
    client.close()