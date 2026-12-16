"""Helpers for closing owned evaluation resources without skipping cleanup."""


def close_resources(resources):
    errors = []
    for resource in resources:
        if resource is None:
            continue
        try:
            resource.close()
        except BaseException as error:
            errors.append(error)

    if not errors:
        return
    if len(errors) == 1:
        raise errors[0]
    if all(isinstance(error, Exception) for error in errors):
        raise ExceptionGroup("Multiple resource cleanup failures", errors)
    raise BaseExceptionGroup("Multiple resource cleanup failures", errors)


def raise_with_cleanup(primary_error, resources):
    """Raise a primary operation error while retaining cleanup failures."""
    try:
        close_resources(resources)
    except BaseException as cleanup_error:
        raise primary_error from cleanup_error
    raise primary_error
