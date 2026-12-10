import uuid


def add_chunk_metadata(chunks, document_metadata, strategy):

    enriched_chunks = []

    for index, chunk in enumerate(chunks):

        metadata = {
            **document_metadata,
            "chunk_id": str(uuid.uuid4()),
            "chunk_index": index,
            "chunking_strategy": strategy,
            "character_count": len(chunk),
            "estimated_token_count": max(1, round(len(chunk) / 4))
        }

        enriched_chunks.append({
            "content": chunk,
            "metadata": metadata
        })

    return enriched_chunks