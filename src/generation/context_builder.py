from configs.generation_config import GENERATION_CONFIG


class ContextBuilder:

    def __init__(self):

        self.max_chunks = GENERATION_CONFIG["max_context_chunks"]

        self.max_characters = GENERATION_CONFIG["max_context_characters"]

    def build_context(self, documents):

        if not documents:

            return {
                "context": "",
                "sources": [],
                "retrieved_contexts": [],
                "chunks_used": 0
            }

        selected_documents = documents[:self.max_chunks]

        context_parts = []
        sources = []
        retrieved_contexts = []

        current_length = 0

        for index, document in enumerate(selected_documents, start=1):

            content = document.get("content", "").strip()

            if not content:
                continue

            metadata = document.get("metadata", {})

            filename = metadata.get(
                "filename",
                metadata.get("source_filename", "Unknown document")
            )

            page_number = metadata.get("page_number")

            if page_number is not None:

                source_label = (
                    f"[Source: {filename}, Page: {page_number}]"
                )

            else:

                source_label = f"[Source: {filename}]"

            section = (
                f"\n--- Document {index} ---\n"
                f"{source_label}\n"
                f"{content}\n"
            )

            remaining_characters = (
                self.max_characters - current_length
            )

            if remaining_characters <= len(source_label) + 30:
                break

            if len(section) > remaining_characters:

                available_content = (
                    remaining_characters
                    - len(section)
                    + len(content)
                )

                if available_content <= 0:
                    break

                content = content[:available_content]

                section = (
                    f"\n--- Document {index} ---\n"
                    f"{source_label}\n"
                    f"{content}\n"
                )

            context_parts.append(section)

            retrieved_contexts.append(content)

            current_length += len(section)

            sources.append({
                "source_number": index,
                "filename": filename,
                "page_number": page_number,
                "file_type": metadata.get("file_type"),
                "chunk_id": metadata.get("chunk_id"),
                "chunk_index": metadata.get("chunk_index")
            })

            if current_length >= self.max_characters:
                break

        return {
            "context": "\n".join(context_parts),
            "sources": sources,
            "retrieved_contexts": retrieved_contexts,
            "chunks_used": len(sources)
        }