import re


class CitationManager:

    def format_source_label(self, source):

        filename = source.get("filename", "Unknown document")

        page_number = source.get("page_number")

        if page_number is not None:
            return f"[Source: {filename}, Page: {page_number}]"

        return f"[Source: {filename}]"

    def validate_citations(self, answer, sources):

        if not answer:
            return {
                "answer": "",
                "verified_citations": [],
                "invalid_citations": []
            }

        valid_sources = {}

        for source in sources:

            label = self.format_source_label(source)

            valid_sources[label] = source

        citation_pattern = r"\[Source:[^\]]+\]"

        detected_citations = re.findall(
            citation_pattern,
            answer
        )

        verified_citations = []

        invalid_citations = []

        validated_answer = answer

        for citation in detected_citations:

            if citation in valid_sources:

                if citation not in verified_citations:
                    verified_citations.append(citation)

            else:

                if citation not in invalid_citations:
                    invalid_citations.append(citation)

                validated_answer = validated_answer.replace(
                    citation,
                    "[Unverified citation omitted]"
                )

        verified_sources = [
            valid_sources[citation]
            for citation in verified_citations
        ]

        return {
            "answer": validated_answer,
            "verified_citations": verified_sources,
            "invalid_citations": invalid_citations
        }

    def get_all_sources(self, sources):

        unique_sources = {}

        for source in sources:

            label = self.format_source_label(source)

            unique_sources[label] = source

        return list(unique_sources.values())