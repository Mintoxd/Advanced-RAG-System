"""Validation and recoverable promotion helpers for local benchmark data."""

import uuid

from qdrant_client import models


APPLICATION_COLLECTION = "advanced_rag_documents"
BENCHMARK_COLLECTION = "advanced_rag_benchmark"
STAGING_PREFIX = "advanced_rag_benchmark_staging_"
BACKUP_PREFIX = "advanced_rag_benchmark_backup_"


class BenchmarkCollectionError(RuntimeError):
    pass


class BenchmarkPromotionRecoveryError(BenchmarkCollectionError):
    pass


def _vectors_config(client, collection_name):
    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise BenchmarkCollectionError(
            f"Collection {collection_name} does not use the expected unnamed dense vector schema."
        )
    return vectors


def _collection_create_options(info):
    params = info.config.params
    options = {"vectors_config": params.vectors}
    param_fields = (
        "sparse_vectors", "shard_number", "sharding_method",
        "replication_factor", "write_consistency_factor", "on_disk_payload",
    )
    config_fields = (
        "hnsw_config", "wal_config", "optimizers_config",
        "quantization_config", "strict_mode_config",
    )
    for field in param_fields:
        value = getattr(params, field, None)
        if value is not None:
            options["sparse_vectors_config" if field == "sparse_vectors" else field] = value
    for field in config_fields:
        value = getattr(info.config, field, None)
        if value is not None:
            options[field] = value
    return options


def validate_staging_collection(
    client, staging_name, expected_chunks, *, vector_size=3072,
):
    if staging_name == APPLICATION_COLLECTION or not staging_name.startswith(STAGING_PREFIX):
        raise BenchmarkCollectionError("Refusing to validate a non-staging collection.")
    if not expected_chunks:
        raise BenchmarkCollectionError("Staging validation requires expected chunks.")

    vectors = _vectors_config(client, staging_name)
    if vectors.size != vector_size or vectors.distance != models.Distance.COSINE:
        raise BenchmarkCollectionError("Staging collection vector configuration is incompatible.")

    expected_ids = {chunk["metadata"]["chunk_id"] for chunk in expected_chunks}
    if len(expected_ids) != len(expected_chunks):
        raise BenchmarkCollectionError("Expected benchmark chunk IDs are not unique.")

    reported_count = client.count(staging_name, exact=True).count
    if reported_count != len(expected_chunks):
        raise BenchmarkCollectionError(
            f"Staging contains {reported_count} points; expected {len(expected_chunks)}."
        )

    found_ids = set()
    found_sources = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=staging_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            point_id = str(point.id)
            if point_id in found_ids or point_id not in expected_ids:
                raise BenchmarkCollectionError("Staging contains duplicate or unexpected point IDs.")
            if not isinstance(payload.get("content"), str) or metadata.get("chunk_id") != point_id:
                raise BenchmarkCollectionError("Staging point payload is incomplete or incompatible.")
            source_id = metadata.get("source_id")
            if not isinstance(source_id, str) or not source_id:
                raise BenchmarkCollectionError("Staging point is missing its benchmark source_id.")
            found_ids.add(point_id)
            found_sources[source_id] = found_sources.get(source_id, 0) + 1
        if offset is None:
            break

    if found_ids != expected_ids:
        raise BenchmarkCollectionError("Staging point inventory does not match expected chunks.")
    expected_sources = {}
    for chunk in expected_chunks:
        source_id = chunk["metadata"].get("source_id")
        expected_sources[source_id] = expected_sources.get(source_id, 0) + 1
    if found_sources != expected_sources:
        raise BenchmarkCollectionError("Staging source counts do not match expected chunks.")
    return {"point_count": len(found_ids), "source_counts": found_sources}


def _copy_collection(client, source, destination, source_info, destination_info=None):
    # Use the prior active collection's full create parameters when promoting
    # so local collection settings survive the point copy.
    config_info = destination_info or source_info
    client.create_collection(
        collection_name=destination,
        **_collection_create_options(config_info),
        init_from=source,
    )


def cleanup_staging_collection(client, staging_name):
    if staging_name == APPLICATION_COLLECTION or not staging_name.startswith(STAGING_PREFIX):
        raise BenchmarkCollectionError("Refusing to clean a non-staging collection.")
    try:
        if client.collection_exists(staging_name):
            deleted = client.delete_collection(staging_name)
            if deleted is False:
                raise BenchmarkCollectionError("Qdrant did not delete the staging collection.")
    except BenchmarkCollectionError:
        raise
    except BaseException as error:
        raise BenchmarkCollectionError(
            f"Could not clean staging collection {staging_name}: {error}"
        ) from error


def promote_staging_collection(
    client, staging_name, expected_chunks, active_name=BENCHMARK_COLLECTION,
):
    """Promote a validated stage, retaining a clone for rollback during replacement."""
    if active_name != BENCHMARK_COLLECTION or active_name == APPLICATION_COLLECTION:
        raise BenchmarkCollectionError("Refusing to replace a protected collection.")
    if not staging_name.startswith(STAGING_PREFIX) or staging_name in {
        active_name, APPLICATION_COLLECTION
    }:
        raise BenchmarkCollectionError("Refusing to promote a non-staging collection.")
    if not client.collection_exists(staging_name):
        raise BenchmarkCollectionError("Validated staging collection no longer exists.")

    validate_staging_collection(client, staging_name, expected_chunks)
    staging_info = client.get_collection(staging_name)
    staging_vectors = _vectors_config(client, staging_name)
    staging_count = client.count(staging_name, exact=True).count
    active_exists = client.collection_exists(active_name)
    backup_name = None
    active_info = None
    active_vectors = None

    if active_exists:
        active_info = client.get_collection(active_name)
        active_vectors = _vectors_config(client, active_name)
        if (
            active_vectors.size != staging_vectors.size
            or active_vectors.distance != staging_vectors.distance
        ):
            raise BenchmarkCollectionError(
                "Active benchmark vector dimensions or distance differ from staging; refusing replacement."
            )
        backup_name = f"{BACKUP_PREFIX}{uuid.uuid4().hex}"
        try:
            _copy_collection(client, active_name, backup_name, active_info)
            if client.count(backup_name, exact=True).count != client.count(active_name, exact=True).count:
                raise BenchmarkCollectionError("Backup collection count does not match the active collection.")
        except BaseException as backup_error:
            try:
                if client.collection_exists(backup_name):
                    client.delete_collection(backup_name)
            except BaseException as cleanup_error:
                raise BenchmarkCollectionError(
                    f"Backup creation failed; active collection is unchanged, but "
                    f"partial backup cleanup also failed for {backup_name}: {cleanup_error}"
                ) from backup_error
            raise BenchmarkCollectionError(
                "Could not make a verified benchmark backup; active collection is unchanged."
            ) from backup_error

    try:
        if active_exists:
            client.delete_collection(active_name)
        _copy_collection(
            client, staging_name, active_name, staging_info,
            destination_info=active_info,
        )
        promoted_count = client.count(active_name, exact=True).count
        if promoted_count != staging_count:
            raise BenchmarkCollectionError(
                f"Promoted collection has {promoted_count} points; expected {staging_count}."
            )
    except BaseException as promotion_error:
        try:
            if client.collection_exists(active_name):
                client.delete_collection(active_name)
            if backup_name is not None:
                backup_info = client.get_collection(backup_name)
                _copy_collection(
                    client, backup_name, active_name, backup_info,
                    destination_info=active_info or backup_info,
                )
                restored_count = client.count(active_name, exact=True).count
                backup_count = client.count(backup_name, exact=True).count
                if restored_count != backup_count:
                    raise BenchmarkCollectionError("Restored collection count does not match backup.")
                client.delete_collection(backup_name)
        except BaseException as recovery_error:
            retained = f" Recovery backup retained as {backup_name}." if backup_name else ""
            raise BenchmarkPromotionRecoveryError(
                f"Promotion failed and automatic restoration also failed.{retained} "
                f"Active collection state requires inspection: {recovery_error}"
            ) from promotion_error
        message = (
            "Promotion failed; the previous benchmark collection was restored."
            if backup_name else
            "Promotion failed; no previous benchmark collection existed to restore."
        )
        raise BenchmarkCollectionError(message) from promotion_error

    if backup_name is not None:
        try:
            client.delete_collection(backup_name)
        except BaseException as cleanup_error:
            raise BenchmarkCollectionError(
                f"New benchmark collection is active, but backup cleanup failed; "
                f"backup retained as {backup_name}: {cleanup_error}"
            ) from cleanup_error
    return {"collection_name": active_name, "point_count": staging_count}
