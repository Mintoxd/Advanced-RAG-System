import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

from configs.application_config import APPLICATION_CONFIG
from src.chunking.pipeline import ChunkingPipeline
from src.embeddings.pipeline import EmbeddingPipeline
from src.embeddings.vector_store import VectorStore
from src.generation.rag_pipeline import RAGPipeline
from src.ingestion.pipeline import IngestionPipeline


class ApplicationServiceError(RuntimeError):
    pass


class ApplicationServiceDegradedError(ApplicationServiceError):
    pass


class RecoveryJournalError(ApplicationServiceError):
    pass


class ApplicationService:

    JOURNAL_VERSION = 1
    JOURNAL_STATUSES = {"pending", "indexing"}
    _SHA256_PATTERN = re.compile(r"[a-fA-F0-9]{64}\Z")

    def __init__(
        self,
        upload_directory=None,
        max_upload_size_bytes=None,
        recovery_journal_path=None,
        max_upload_files=None,
        max_aggregate_upload_size_bytes=None,
    ):
        self.collection_name = APPLICATION_CONFIG.get("collection_name")
        if self.collection_name != "advanced_rag_documents":
            raise ValueError("ApplicationService only uses advanced_rag_documents.")
        configured_upload_directory = (
            APPLICATION_CONFIG.get("upload_directory")
            if upload_directory is None else upload_directory
        )
        configured_journal_path = (
            APPLICATION_CONFIG.get("recovery_journal_path")
            if recovery_journal_path is None else recovery_journal_path
        )
        self.upload_directory = self._configuration_path(
            configured_upload_directory, "Upload directory"
        )
        self.recovery_journal_path = self._configuration_path(
            configured_journal_path, "Recovery journal path"
        )
        if self.recovery_journal_path == self.upload_directory or (
            self.upload_directory in self.recovery_journal_path.parents
        ):
            raise ValueError("Recovery journal must be outside data/uploads.")
        self.max_upload_size_bytes = self._configuration_limit(
            max_upload_size_bytes if max_upload_size_bytes is not None
            else APPLICATION_CONFIG.get("max_upload_size_bytes"),
            "Per-file upload size limit",
        )
        self.max_upload_files = (
            max_upload_files if max_upload_files is not None
            else APPLICATION_CONFIG.get("max_upload_files")
        )
        self.max_aggregate_upload_size_bytes = (
            max_aggregate_upload_size_bytes
            if max_aggregate_upload_size_bytes is not None
            else APPLICATION_CONFIG.get("max_aggregate_upload_size_bytes")
        )
        self.max_upload_files = self._configuration_limit(
            self.max_upload_files, "Maximum upload file count"
        )
        self.max_aggregate_upload_size_bytes = self._configuration_limit(
            self.max_aggregate_upload_size_bytes, "Aggregate upload size limit"
        )
        if self.max_aggregate_upload_size_bytes < self.max_upload_size_bytes:
            raise ValueError("Aggregate upload size limit cannot be lower than the per-file limit.")
        supported_extensions = APPLICATION_CONFIG.get("supported_extensions")
        if (
            not isinstance(supported_extensions, (set, frozenset))
            or not supported_extensions
            or any(not isinstance(ext, str) or not ext.startswith(".") for ext in supported_extensions)
        ):
            raise ValueError("Supported upload extensions configuration is invalid.")
        self.supported_extensions = frozenset(supported_extensions)
        self.chunking_strategy = APPLICATION_CONFIG.get("chunking_strategy")
        if self.chunking_strategy not in {"fixed", "recursive", "semantic"}:
            raise ValueError("Chunking strategy configuration is invalid.")
        self.rag_pipeline = None
        self.documents = []
        self.known_file_hashes = set()
        self.initialized = False
        self.degraded = False
        self.degraded_reason = None
        self._lock = threading.RLock()
        self._benchmark_active = False
        self._pending_document_stores = []

    @staticmethod
    def _configuration_path(value, label):
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            raise ValueError(f"{label} configuration is missing or invalid.")
        return Path(value)

    @staticmethod
    def _configuration_limit(value, label):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer.")
        return value

    @classmethod
    def _valid_file_hash(cls, value):
        return isinstance(value, str) and cls._SHA256_PATTERN.fullmatch(value) is not None

    def _ensure_benchmark_inactive(self):
        if self._benchmark_active:
            raise ApplicationServiceError(
                "Application operations are suspended during benchmark execution."
            )

    @contextmanager
    def benchmark_execution(self):
        """Exclusively suspend the application pipeline for a benchmark."""
        with self._lock:
            self._ensure_benchmark_inactive()
            if self.degraded:
                raise ApplicationServiceDegradedError(
                    self.degraded_reason or "Application service is degraded."
                )

            restore_pipeline = self.initialized
            documents = list(self.documents)
            self._close_rag()
            self._benchmark_active = True
            benchmark_error = None
            try:
                yield
            except BaseException as error:
                benchmark_error = error
                raise
            finally:
                restoration_error = None
                if restore_pipeline:
                    try:
                        self._activate_documents(documents)
                        self.initialized = True
                    except BaseException as error:
                        restoration_error = error
                        self._mark_degraded(
                            f"Could not restore application RAG pipeline after benchmark: {error}"
                        )
                self._benchmark_active = False

                if restoration_error is not None:
                    degraded_error = ApplicationServiceDegradedError(
                        self.degraded_reason
                    )
                    if benchmark_error is not None:
                        raise degraded_error from benchmark_error
                    raise degraded_error from restoration_error

    def _read_documents(self):
        self._close_pending_document_stores()
        store = VectorStore(collection_name=self.collection_name, recreate=False)
        try:
            documents = store.get_all_documents()
        except BaseException as read_error:
            try:
                store.close()
            except BaseException as cleanup_error:
                self._pending_document_stores.append(store)
                raise read_error from cleanup_error
            raise
        try:
            store.close()
        except BaseException:
            self._pending_document_stores.append(store)
            raise
        return documents

    def _close_pending_document_stores(self):
        if not self._pending_document_stores:
            return

        pending = self._pending_document_stores
        retained = []
        errors = []
        for store in pending:
            try:
                store.close()
            except BaseException as error:
                retained.append(store)
                errors.append(error)

        self._pending_document_stores = retained
        if not errors:
            return
        if len(errors) == 1:
            raise errors[0]
        if all(isinstance(error, Exception) for error in errors):
            raise ExceptionGroup("Temporary document store cleanup failed", errors)
        raise BaseExceptionGroup("Temporary document store cleanup failed", errors)

    def _activate_documents(self, documents):
        documents = self._normalize_document_records(documents)
        pipeline = (
            RAGPipeline(documents=documents, collection_name=self.collection_name)
            if documents else None
        )
        self.documents = documents
        self.known_file_hashes = {
            metadata["file_hash"].lower()
            for document in documents
            if self._valid_file_hash(
                (metadata := document["metadata"]).get("file_hash")
            )
        }
        self.rag_pipeline = pipeline
        self.degraded = False
        self.degraded_reason = None

    @classmethod
    def _normalize_document_records(cls, documents):
        """Keep well-formed chunks and normalize optional persisted metadata."""
        if not isinstance(documents, (list, tuple)):
            return []

        normalized = []
        for document in documents:
            if not isinstance(document, Mapping):
                continue

            content = document.get("content")
            if not isinstance(content, str) or not content.strip():
                continue

            raw_metadata = document.get("metadata")
            metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}

            file_hash = metadata.get("file_hash")
            if cls._valid_file_hash(file_hash):
                metadata["file_hash"] = file_hash.lower()

            document_id = metadata.get("document_id")
            if isinstance(document_id, str) and document_id.strip():
                metadata["document_id"] = document_id.strip()

            chunk_id = document.get("id")
            if isinstance(chunk_id, bool) or not isinstance(chunk_id, (str, int)):
                chunk_id = metadata.get("chunk_id")
            if (
                isinstance(chunk_id, bool)
                or not isinstance(chunk_id, (str, int))
                or (isinstance(chunk_id, str) and not chunk_id.strip())
            ):
                continue

            # The persisted point ID is the stable chunk identity. Aligning the
            # BM25 ID with it prevents malformed metadata from merging results.
            metadata["chunk_id"] = chunk_id
            normalized_document = dict(document)
            normalized_document["id"] = chunk_id
            normalized_document["content"] = content
            normalized_document["metadata"] = metadata
            normalized.append(normalized_document)

        return normalized

    def get_document_inventory(self):
        """Return one display record per safely identified document in the snapshot."""
        with self._lock:
            self._ensure_benchmark_inactive()
            if not self.initialized:
                self.initialize()
            if self.degraded:
                raise ApplicationServiceDegradedError(
                    self.degraded_reason or "Application service is degraded."
                )

            chunk_metadata_fields = {
                "chunk_id", "chunk_index", "chunking_strategy",
                "character_count", "estimated_token_count",
            }
            grouped = {}
            for index, document in enumerate(self.documents):
                if not isinstance(document, Mapping):
                    continue
                raw_metadata = document.get("metadata")
                metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}

                file_hash = metadata.get("file_hash")
                if isinstance(file_hash, str) and re.fullmatch(
                    r"[a-fA-F0-9]{64}", file_hash
                ):
                    identity_type = "file_hash"
                    identity = file_hash.lower()
                else:
                    document_id = metadata.get("document_id")
                    if isinstance(document_id, str) and document_id.strip():
                        identity_type = "document_id"
                        identity = document_id.strip()
                    else:
                        # Without a stable identity, avoid merging by filename.
                        identity_type = "chunk"
                        identity = index

                key = (identity_type, identity)
                inventory_record = grouped.get(key)
                if inventory_record is None:
                    filename = metadata.get("filename") or metadata.get("source_filename")
                    if not isinstance(filename, str) or not filename.strip():
                        filename = None
                    file_type = metadata.get("file_type")
                    if not isinstance(file_type, str) or not file_type.strip():
                        file_type = None
                    inventory_record = {
                        "identity_type": identity_type,
                        "identity": identity,
                        "filename": filename.strip() if filename else None,
                        "file_type": file_type.strip() if file_type else None,
                        "chunk_count": 0,
                        "indexing_status": "indexed",
                        "metadata": {},
                    }
                    grouped[key] = inventory_record

                inventory_record["chunk_count"] += 1
                for name, value in metadata.items():
                    if name not in chunk_metadata_fields and value is not None:
                        inventory_record["metadata"].setdefault(name, value)

            return list(grouped.values())

    @classmethod
    def _validate_journal_entries(cls, entries):
        if not isinstance(entries, list):
            raise RecoveryJournalError("Recovery journal entries must be a list.")

        seen_hashes = set()
        validated = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise RecoveryJournalError(
                    f"Recovery journal entry {index} is not an object."
                )

            file_hash = entry.get("file_hash")
            filename = entry.get("upload_filename")
            upload_path = entry.get("upload_path")
            status = entry.get("operation_status")

            if not isinstance(file_hash, str) or not re.fullmatch(
                r"[a-fA-F0-9]{64}", file_hash
            ):
                raise RecoveryJournalError(
                    f"Recovery journal entry {index} has an invalid file_hash."
                )
            if not isinstance(filename, str) or not filename.strip():
                raise RecoveryJournalError(
                    f"Recovery journal entry {index} has an invalid upload_filename."
                )
            if not isinstance(upload_path, str) or not upload_path.strip():
                raise RecoveryJournalError(
                    f"Recovery journal entry {index} has an invalid upload_path."
                )
            if status not in cls.JOURNAL_STATUSES:
                raise RecoveryJournalError(
                    f"Recovery journal entry {index} has an invalid operation_status."
                )
            if file_hash in seen_hashes:
                raise RecoveryJournalError(
                    f"Recovery journal contains duplicate file_hash {file_hash}."
                )

            seen_hashes.add(file_hash)
            validated.append({
                "file_hash": file_hash,
                "upload_filename": filename,
                "upload_path": upload_path,
                "operation_status": status
            })

        return validated

    def _load_recovery_entries(self):
        try:
            if not self.recovery_journal_path.exists():
                return []
            contents = self.recovery_journal_path.read_text(encoding="utf-8")
        except Exception as error:
            raise RecoveryJournalError(
                f"Could not read recovery journal: {error}"
            ) from error

        if not contents.strip():
            return []

        try:
            payload = json.loads(contents)
        except Exception as error:
            raise RecoveryJournalError(
                f"Recovery journal is corrupted: {error}"
            ) from error

        if (
            not isinstance(payload, dict)
            or payload.get("version") != self.JOURNAL_VERSION
            or "entries" not in payload
        ):
            raise RecoveryJournalError(
                "Recovery journal has an unsupported or malformed structure."
            )
        return self._validate_journal_entries(payload["entries"])

    def _write_recovery_entries(self, entries):
        entries = self._validate_journal_entries(entries)
        payload = {"version": self.JOURNAL_VERSION, "entries": entries}
        temporary_path = None

        try:
            self.recovery_journal_path.parent.mkdir(
                parents=True, exist_ok=True
            )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.recovery_journal_path.parent,
                prefix=f"{self.recovery_journal_path.name}.",
                suffix=".tmp",
                delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(payload, temporary_file, indent=2)
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, self.recovery_journal_path)
            temporary_path = None
        except Exception:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _add_recovery_entry(self, entry):
        entries = self._load_recovery_entries()
        if any(item["file_hash"] == entry["file_hash"] for item in entries):
            raise RecoveryJournalError(
                "A recovery entry already exists for this file hash."
            )
        self._write_recovery_entries([*entries, entry])

    def _set_recovery_status(self, file_hash, status):
        if status not in self.JOURNAL_STATUSES:
            raise ValueError(f"Invalid journal status: {status}")
        entries = self._load_recovery_entries()
        for entry in entries:
            if entry["file_hash"] == file_hash:
                entry["operation_status"] = status
                self._write_recovery_entries(entries)
                return
        raise RecoveryJournalError("Recovery entry disappeared before indexing.")

    def _remove_recovery_entry(self, file_hash):
        entries = self._load_recovery_entries()
        remaining = [
            entry for entry in entries if entry["file_hash"] != file_hash
        ]
        if len(remaining) == len(entries):
            raise RecoveryJournalError(
                "Recovery entry was missing during journal cleanup."
            )
        self._write_recovery_entries(remaining)

    def _recover_pending_indexing(self):
        try:
            entries = self._load_recovery_entries()
        except Exception as error:
            self._mark_degraded(str(error))
            raise ApplicationServiceDegradedError(
                self.degraded_reason
            ) from error

        if not entries:
            return

        store = None
        recovery_error = None
        close_error = None
        cleaned_hashes = []
        try:
            store = VectorStore(
                collection_name="advanced_rag_documents",
                recreate=False
            )
            for entry in entries:
                file_hash = entry["file_hash"]
                store.delete_by_file_hash(file_hash)
                remaining_documents = store.get_all_documents()
                if any(
                    (document.get("metadata") or {}).get("file_hash")
                    == file_hash
                    for document in remaining_documents
                ):
                    raise RuntimeError(
                        f"Recovery left indexed chunks for {file_hash}."
                    )
                cleaned_hashes.append(file_hash)
        except Exception as error:
            recovery_error = error
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception as error:
                    close_error = error

        # Keep every journal entry if the client could not be closed. The
        # cleanup will be retried on the next process start.
        if close_error is None:
            for file_hash in cleaned_hashes:
                try:
                    self._remove_recovery_entry(file_hash)
                except Exception as error:
                    recovery_error = error
                    break

        if recovery_error is not None or close_error is not None:
            details = []
            if recovery_error is not None:
                details.append(f"recovery cleanup failed: {recovery_error}")
            if close_error is not None:
                details.append(f"Qdrant client cleanup failed: {close_error}")
            self._mark_degraded("; ".join(details))
            raise ApplicationServiceDegradedError(
                self.degraded_reason
            ) from (recovery_error or close_error)

    def initialize(self):
        with self._lock:
            self._ensure_benchmark_inactive()
            if self.initialized and not self.degraded:
                return {"collection_name": self.collection_name,
                        "document_count": len(self.documents), "degraded": False}
            try:
                # A degraded service can still own a pipeline whose earlier
                # close attempt failed. Retry that cleanup before opening a
                # replacement VectorStore or RAG pipeline.
                if self.rag_pipeline is not None:
                    self._close_rag()
                    self.initialized = False
                self._recover_pending_indexing()
                documents = self._read_documents()
                self._activate_documents(documents)
                self.initialized = True
            except Exception as error:
                self._mark_degraded(f"Initialization failed: {error}")
                raise ApplicationServiceError(self.degraded_reason) from error
            return {"collection_name": self.collection_name,
                    "document_count": len(self.documents), "degraded": False}

    def _mark_degraded(self, reason):
        # Keep ownership of a pipeline if cleanup failed so close() can retry.
        self.degraded = True
        self.degraded_reason = str(reason)

    def _close_rag(self):
        pipeline = self.rag_pipeline
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception as error:
                self.degraded = True
                self.degraded_reason = f"Could not close RAG pipeline: {error}"
                raise ApplicationServiceDegradedError(self.degraded_reason) from error
            self.rag_pipeline = None

    @staticmethod
    def sanitize_filename(filename):
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("A filename is required.")
        name = filename.replace(chr(92), "/").rsplit("/", 1)[-1]
        name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip(" .")
        if not name or name in {".", ".."}:
            raise ValueError("The filename is invalid.")
        original_suffix = Path(name).suffix
        suffix = original_suffix.lower()
        stem = name[:-len(original_suffix)] if original_suffix else name
        stem = stem.strip(" .")
        if not stem:
            raise ValueError("The filename is invalid.")
        reserved = {
            "CON", "PRN", "AUX", "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10))
        }
        if stem.upper() in reserved:
            stem = "_" + stem
        return f"{stem[:max(1, 180 - len(suffix))]}{suffix}"

    def _validate_upload(self, filename, content):
        safe_name = self.sanitize_filename(filename)
        extension = Path(safe_name).suffix.lower()
        if extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file format: {extension}")
        if not isinstance(content, (bytes, bytearray, memoryview)):
            raise TypeError("Upload content must be bytes.")
        content_size = len(content)
        if content_size == 0:
            raise ValueError("Uploaded file is empty.")
        if content_size > self.max_upload_size_bytes:
            raise ValueError(
                f"Uploaded file exceeds the configured size limit "
                f"of {self.max_upload_size_bytes} bytes."
            )
        return safe_name, bytes(content)

    @staticmethod
    def _upload_name_and_size(upload):
        if isinstance(upload, dict):
            filename, size = upload.get("name"), upload.get("size")
        elif isinstance(upload, tuple) and len(upload) == 2:
            filename, value = upload
            size = value if isinstance(value, int) else len(value)
        else:
            filename = getattr(upload, "name", None)
            size = getattr(upload, "size", None)
        if not isinstance(filename, str) or not isinstance(size, int) or size < 0:
            raise ValueError("Upload batch contains invalid file metadata.")
        return filename, size

    def validate_upload_batch(self, uploads):
        """Validate batch metadata without reading or copying file contents."""
        uploads = list(uploads)
        if not uploads:
            raise ValueError("Select at least one file to upload.")
        if len(uploads) > self.max_upload_files:
            raise ValueError(
                f"Upload contains {len(uploads)} files; maximum is {self.max_upload_files}."
            )

        total_size = 0
        validated = []
        for upload in uploads:
            filename, size = self._upload_name_and_size(upload)
            safe_name = self.sanitize_filename(filename)
            extension = Path(safe_name).suffix.lower()
            if extension not in self.supported_extensions:
                raise ValueError(f"Unsupported file format: {extension}")
            if size == 0:
                raise ValueError(f"Uploaded file is empty: {safe_name}")
            if size > self.max_upload_size_bytes:
                raise ValueError(
                    f"{safe_name} exceeds the per-file size limit of "
                    f"{self.max_upload_size_bytes} bytes."
                )
            total_size += size
            if total_size > self.max_aggregate_upload_size_bytes:
                raise ValueError(
                    "Upload batch exceeds the aggregate size limit of "
                    f"{self.max_aggregate_upload_size_bytes} bytes."
                )
            validated.append((upload, safe_name, size))
        return validated

    def ingest_upload_batch(self, uploads):
        """Validate the complete submission, then ingest files sequentially."""
        with self._lock:
            self._ensure_benchmark_inactive()
            validated = self.validate_upload_batch(uploads)
            results = []
            for upload, filename, _ in validated:
                try:
                    if isinstance(upload, tuple):
                        content = upload[1]
                    elif isinstance(upload, dict):
                        content = upload.get("content")
                    else:
                        content = upload.getvalue()
                    results.append(self.ingest_upload(filename, content))
                except Exception as error:
                    results.append({
                        "filename": filename, "status": "failed",
                        "error": str(error), "chunks_indexed": 0,
                    })
            return results

    def ingest_upload(self, filename, content):
        with self._lock:
            self._ensure_benchmark_inactive()
            if not self.initialized:
                self.initialize()
            if self.degraded:
                raise ApplicationServiceDegradedError(
                    self.degraded_reason or "Application service is degraded."
                )

            safe_name, content = self._validate_upload(filename, content)
            file_hash = hashlib.sha256(content).hexdigest()
            if file_hash in self.known_file_hashes:
                return {"status": "duplicate", "filename": safe_name,
                        "file_hash": file_hash, "chunks_indexed": 0}

            self.upload_directory.mkdir(parents=True, exist_ok=True)
            upload_dir = self.upload_directory / uuid.uuid4().hex
            upload_dir.mkdir(exist_ok=False)
            path = upload_dir / safe_name
            with path.open("xb") as output:
                output.write(content)

            try:
                loaded = IngestionPipeline().process_file(path)
                if loaded["status"] != "success":
                    return {"status": loaded["status"], "filename": safe_name,
                            "path": str(path), "file_hash": file_hash,
                            "chunks_indexed": 0}
                chunks = ChunkingPipeline(
                    strategy=self.chunking_strategy
                ).process_documents(loaded["documents"])
                if not chunks:
                    return {"status": "empty", "filename": safe_name,
                            "path": str(path), "file_hash": file_hash,
                            "chunks_indexed": 0}
            except Exception as error:
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "error": str(error)}

            recovery_entry = {
                "file_hash": file_hash,
                "upload_filename": safe_name,
                "upload_path": str(path),
                "operation_status": "pending"
            }
            try:
                self._add_recovery_entry(recovery_entry)
            except Exception as error:
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0,
                        "error": f"Could not journal indexing operation: {error}"}

            try:
                self._close_rag()
            except ApplicationServiceDegradedError as error:
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "degraded": True,
                        "error": str(error)}

            try:
                self._set_recovery_status(file_hash, "indexing")
            except Exception as error:
                self._mark_degraded(
                    f"Could not update recovery journal before indexing: {error}"
                )
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "degraded": True,
                        "error": self.degraded_reason}

            embedder = None
            operation_error = None
            close_error = None
            refreshed_documents = None
            try:
                embedder = EmbeddingPipeline(collection_name=self.collection_name)
                count = embedder.index_chunks(chunks)
                if count != len(chunks):
                    raise ApplicationServiceError(
                        f"Expected {len(chunks)} stored chunks, got {count}."
                    )
                refreshed_documents = embedder.vector_store.get_all_documents()
            except Exception as error:
                operation_error = error
            finally:
                if embedder is not None:
                    try:
                        embedder.close()
                    except Exception as error:
                        close_error = error

            if close_error:
                self._mark_degraded(
                    "Could not close embedding pipeline; recovery entry retained: "
                    f"{close_error}"
                )
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "degraded": True,
                        "error": self.degraded_reason}
            if operation_error:
                rolled_back = self._rollback_and_refresh(file_hash)
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "rolled_back": rolled_back,
                        "degraded": self.degraded, "error": str(operation_error),
                        "degraded_reason": self.degraded_reason}

            try:
                if not any(
                    (document.get("metadata") or {}).get("file_hash")
                    == file_hash
                    for document in (refreshed_documents or [])
                ):
                    raise ApplicationServiceError(
                        "Indexed file was not present in the refreshed collection."
                    )
                self._activate_documents(refreshed_documents or [])
                self.initialized = True
            except Exception as error:
                rolled_back = self._rollback_and_refresh(file_hash)
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "rolled_back": rolled_back,
                        "degraded": self.degraded,
                        "error": f"Pipeline refresh failed: {error}",
                        "degraded_reason": self.degraded_reason}

            try:
                self._remove_recovery_entry(file_hash)
            except Exception as error:
                try:
                    self._close_rag()
                except Exception:
                    pass
                self._mark_degraded(
                    f"Indexing completed but recovery journal cleanup failed: {error}"
                )
                return {"status": "failed", "filename": safe_name,
                        "path": str(path), "file_hash": file_hash,
                        "chunks_indexed": 0, "degraded": True,
                        "error": self.degraded_reason}

            return {"status": "indexed", "filename": safe_name,
                    "path": str(path), "file_hash": file_hash,
                    "documents_processed": len(loaded["documents"]),
                    "chunks_indexed": len(chunks),
                    "collection_name": self.collection_name}

    def _rollback_and_refresh(self, file_hash):
        store = None
        operation_error = None
        close_error = None
        documents = None
        try:
            store = VectorStore(
                collection_name="advanced_rag_documents",
                recreate=False
            )
            store.delete_by_file_hash(file_hash)
            documents = store.get_all_documents()
            if any(
                (document.get("metadata") or {}).get("file_hash") == file_hash
                for document in documents
            ):
                raise RuntimeError(
                    f"Rollback left indexed chunks for {file_hash}."
                )
        except Exception as error:
            operation_error = error
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception as error:
                    close_error = error

        if operation_error is not None or close_error is not None:
            details = []
            if operation_error is not None:
                details.append(f"rollback failed: {operation_error}")
            if close_error is not None:
                details.append(f"Qdrant client cleanup failed: {close_error}")
            self._mark_degraded("; ".join(details))
            return False

        try:
            self._activate_documents(documents)
            self.initialized = True
        except Exception as error:
            self._mark_degraded(
                f"Rollback completed but RAG/BM25 refresh failed: {error}"
            )
            return False

        try:
            self._remove_recovery_entry(file_hash)
        except Exception as error:
            try:
                self._close_rag()
            except Exception:
                pass
            self._mark_degraded(
                f"Rollback completed but journal cleanup failed: {error}"
            )
            return False
        return True

    def refresh_pipeline(self):
        with self._lock:
            self._ensure_benchmark_inactive()
            try:
                self._close_rag()
                self._recover_pending_indexing()
                self._activate_documents(self._read_documents())
                self.initialized = True
            except Exception as error:
                self._mark_degraded(f"Pipeline refresh failed: {error}")
                raise ApplicationServiceDegradedError(self.degraded_reason) from error
            return len(self.documents)

    def get_dashboard_statistics(self):
        """Return counts from the service's current application-collection snapshot."""
        with self._lock:
            self._ensure_benchmark_inactive()
            if not self.initialized:
                self.initialize()
            if self.degraded:
                raise ApplicationServiceDegradedError(
                    self.degraded_reason or "Application service is degraded."
                )

            source_documents = self.documents
            documents = self._normalize_document_records(source_documents)
            file_hashes = set()
            source_count = (
                len(source_documents)
                if isinstance(source_documents, (list, tuple)) else 0
            )
            identity_metadata_complete = (
                isinstance(source_documents, (list, tuple))
                and len(documents) == source_count
            )
            for document in documents:
                file_hash = document["metadata"].get("file_hash")
                if not self._valid_file_hash(file_hash):
                    identity_metadata_complete = False
                else:
                    file_hashes.add(file_hash.lower())

            return {
                "collection_name": self.collection_name,
                "document_count": (
                    len(file_hashes) if identity_metadata_complete else None
                ),
                "chunk_count": len(documents),
                "service_status": "ready",
                "supported_format_count": len(self.supported_extensions),
            }

    @staticmethod
    def _empty_answer():
        return {
            "answer": "I could not find sufficient information in the provided documents.",
            "sources": [], "retrieved_sources": [], "retrieved_contexts": [],
            "retrieved_chunks_details": [], "invalid_citations": [],
            "retrieved_chunks": 0, "model": None, "usage": {}
        }

    def answer(self, question, rerank=False, limit=5, metadata_filter=None):
        with self._lock:
            self._ensure_benchmark_inactive()
            if not self.initialized:
                self.initialize()
            if self.degraded:
                raise ApplicationServiceDegradedError(
                    self.degraded_reason or "Application service is degraded."
                )
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Question cannot be empty.")
            if not isinstance(limit, int) or limit <= 0:
                raise ValueError("Retrieval limit must be positive.")
            if self.rag_pipeline is None:
                return self._empty_answer()
            return self.rag_pipeline.ask(
                question=question, limit=limit, metadata_filter=metadata_filter,
                rerank=rerank
            )

    def close(self):
        with self._lock:
            self._ensure_benchmark_inactive()
            errors = []
            try:
                self._close_rag()
            except BaseException as error:
                errors.append(error)
            try:
                self._close_pending_document_stores()
            except BaseException as error:
                errors.append(error)

            if errors:
                details = "; ".join(str(error) for error in errors)
                self._mark_degraded(f"Could not close application resources: {details}")
                if len(errors) == 1:
                    raise errors[0]
                if all(isinstance(error, Exception) for error in errors):
                    raise ExceptionGroup(
                        "Multiple application resource cleanup failures", errors
                    )
                raise BaseExceptionGroup(
                    "Multiple application resource cleanup failures", errors
                )
            self.initialized = False
