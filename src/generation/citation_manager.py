import re
from collections.abc import Mapping


class CitationManager:
    """Validate answer-specific citation tokens against the supplied context."""

    CITATION_PATTERN = re.compile(r"\[S\d+\]")
    CITATION_GROUP_PATTERN = re.compile(r"\[([^\[\]\r\n]*)\]")
    CITATION_LIST_PATTERN = re.compile(r"\s*S\d+(?:\s*,\s*S\d+)*\s*\Z")
    CITATION_LABEL_PATTERN = re.compile(r"S\d+")
    CITATION_HINT_PATTERN = re.compile(r"\bS\d+\b")
    UNCLOSED_CITATION_PATTERN = re.compile(
        r"\[[^\[\]\r\n.!?]*\bS\d+\b[^\[\]\r\n.!?]*(?=[.!?](?:\s|$)|$)"
    )
    UNVERIFIED_MARKER = "[Unverified citation omitted]"

    def format_source_label(self, source):
        # Retained for callers that display legacy source metadata.
        if not isinstance(source, Mapping):
            source = {}
        filename = source.get("filename") or "Filename unavailable"
        page_number = source.get("page_number")
        if page_number is not None:
            return f"[Source: {filename}, Page: {page_number}]"
        return f"[Source: {filename}]"

    def validate_citations(self, answer, sources):
        if not answer:
            return {"answer": "", "verified_citations": [], "invalid_citations": []}

        try:
            source_items = iter(sources) if sources is not None else iter(())
        except TypeError:
            source_items = iter(())
        valid_sources = {}
        for source in source_items:
            if not isinstance(source, Mapping):
                continue
            label = source.get("citation_label")
            if isinstance(label, str):
                valid_sources[label] = source
        verified_labels = []
        invalid = []

        def record_invalid(citation):
            if citation not in invalid:
                invalid.append(citation)

        def validate_group(match):
            group = match.group(0)
            body = match.group(1)
            if self.CITATION_LIST_PATTERN.fullmatch(body):
                labels = self.CITATION_LABEL_PATTERN.findall(body)
                rendered = []
                for label in labels:
                    citation = f"[{label}]"
                    if citation in valid_sources:
                        if citation not in verified_labels:
                            verified_labels.append(citation)
                        rendered.append(citation)
                    else:
                        record_invalid(citation)
                        rendered.append(self.UNVERIFIED_MARKER)
                return " ".join(rendered)

            if self.CITATION_HINT_PATTERN.search(body):
                record_invalid(group)
                return self.UNVERIFIED_MARKER
            return group

        validated_answer = self.CITATION_GROUP_PATTERN.sub(
            validate_group, answer
        )

        def reject_unclosed_group(match):
            record_invalid(match.group(0))
            return self.UNVERIFIED_MARKER

        validated_answer = self.UNCLOSED_CITATION_PATTERN.sub(
            reject_unclosed_group, validated_answer
        )

        return {
            "answer": validated_answer,
            "verified_citations": [valid_sources[label] for label in verified_labels],
            "invalid_citations": invalid,
        }

    def get_all_sources(self, sources):
        unique_sources = {}
        try:
            source_items = iter(sources) if sources is not None else iter(())
        except TypeError:
            source_items = iter(())
        for source in source_items:
            if not isinstance(source, Mapping):
                continue
            label = source.get("citation_label")
            if isinstance(label, str) and label:
                unique_sources[label] = source
        return list(unique_sources.values())
