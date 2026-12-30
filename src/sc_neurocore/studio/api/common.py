# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shared Studio API error boundary

"""Translate route-adapter failures without exposing internal details."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any, cast

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from sc_neurocore.compiler.precision_search import PrecisionTargetUnreachable
from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.studio.benchmark_databank import (
    BenchmarkDatabankCapacityError,
    BenchmarkDatabankDamaged,
)
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.nir_dependency import NIRDependencyUnavailable
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.replay_pack import ReplayRejected
from sc_neurocore.studio.training_contract import TrainingConfigError
from sc_neurocore.studio.workspace_lock import WorkspaceLockTimeout, WorkspaceLockUnavailable
from sc_neurocore.studio.workspace_review import (
    WorkspaceReviewedRevisionUnreadable,
    WorkspaceReviewStateChanged,
    WorkspaceReviewStorageError,
)
from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError
from sc_neurocore.studio.workspace_store import (
    WorkspaceConflict,
    WorkspaceRecoveryNeeded,
    WorkspaceReplaced,
)

logger = logging.getLogger("sc_neurocore.studio.app")


def _safe(fn: Callable[..., Any]) -> Any:
    """Run ``fn`` and translate failures into the public HTTP error contract.

    Model-run contract errors (:class:`ModelInputError`,
    :class:`ModelSimulationFailure`) become HTTP 422 with their structured
    public detail; other input errors become a generic 422 and anything else a
    logged 500 without internal details.

    A :class:`WorkspaceConflict` becomes HTTP 409 with the revision that is
    actually current. It is translated here rather than per route because it is
    a ``ValueError``: a route that forgot it would report "invalid input" for a
    save that was perfectly valid and simply arrived second.

    A :class:`WorkspaceRecoveryNeeded` becomes HTTP 409 with the numbers of the stored
    revisions, so that a project whose head is lost can be opened by one of them.

    A :class:`WorkspaceReplaced` becomes HTTP 409 as well: the project that the caller opened
    was deleted, and the name is free or belongs to another one.

    A :class:`WorkspaceReviewStateChanged` becomes HTTP 409 too: the comment is about a state
    that the revision does not hold any more.

    A :class:`WorkspaceSchemaError` becomes HTTP 422 and says why a stored project does not
    open: it is damaged, it lies in the wrong place, or a later release wrote it. For a value
    that a project cannot carry it names the place, so that it can be found and repaired.
    A :class:`WorkspaceReviewedRevisionUnreadable` becomes HTTP 422 too: the comments are
    intact, and the revision that one of them is about can be repaired.

    A :class:`WorkspaceReviewStorageError` or :class:`BenchmarkDatabankDamaged` becomes HTTP
    500 with the damaged place, because the caller can neither cause nor avoid it but must
    know why the comments or results are missing.

    A :class:`WorkspaceLockTimeout` becomes HTTP 503: another writer held the
    workspace for the whole bounded wait, nothing was written, and the same
    request can be retried. It is translated here rather than left to the
    generic handler because it is an :class:`OSError`, which would otherwise
    be reported as an internal error the caller could do nothing about.
    A :class:`WorkspaceLockUnavailable`, on a full disk for example, becomes HTTP
    503 as well and says what to check.

    A :class:`TrainingConfigError` becomes HTTP 422 with the field it refused
    and the supported values, for the same reason: a generic "invalid input"
    would leave a caller guessing which of eleven fields the Studio cannot run.

    Replay refusals preserve their schema/request stage and explanation as HTTP
    422, including missing full traces and the export byte limit.
    The NIR installation precondition carries its own HTTP 422 code and remedy.

    An :class:`EquationRefusal` becomes HTTP 422 with its text, which is written for the
    author of the equation and names the part to repair.

    A :class:`StudioJobQueueFull` passes through to :func:`job_queue_full_handler`.
    It is a ``ValueError`` as well, and the request it refuses is valid.
    """
    try:
        return fn()
    except (HTTPException, StudioJobQueueFull):
        raise
    except BenchmarkDatabankCapacityError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except (
        WorkspaceConflict,
        WorkspaceRecoveryNeeded,
        WorkspaceReplaced,
        WorkspaceReviewStateChanged,
    ) as exc:
        raise HTTPException(status_code=409, detail=exc.to_public_detail()) from None
    except (WorkspaceLockTimeout, WorkspaceLockUnavailable) as exc:
        raise HTTPException(status_code=503, detail=exc.to_public_detail()) from None
    except (
        WorkspaceSchemaError,
        WorkspaceReviewedRevisionUnreadable,
        TrainingConfigError,
        ReplayRejected,
        NIRDependencyUnavailable,
        PrecisionTargetUnreachable,
        ModelInputError,
        ModelSimulationFailure,
    ) as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None
    except (WorkspaceReviewStorageError, BenchmarkDatabankDamaged) as exc:
        logger.error("Stored data is damaged: %s", exc)
        raise HTTPException(status_code=500, detail=exc.to_public_detail()) from None
    except EquationRefusal as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (ValueError, TypeError, KeyError):
        raise HTTPException(status_code=422, detail="Invalid input") from None
    except Exception:
        logger.exception("Studio API internal error in %r", fn)
        raise HTTPException(status_code=500, detail="Internal error") from None


def _json_safe(value: Any, *, redact: bool) -> Any:
    """Render invalid numbers and Unicode safely, and redact nested credential fields on request."""
    if isinstance(value, str):
        return value.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {
            _json_safe(str(key), redact=redact): (
                "[REDACTED_SECRET]"
                if redact
                and any(word in str(key).lower() for word in ("password", "token", "secret"))
                else _json_safe(item, redact=redact)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, redact=redact) for item in value]
    return value


async def http_error_handler(request: Request, exc: Exception) -> Response:
    """Return an HTTP error with its status even when its detail quotes text that has no bytes.

    A refusal may name what the caller sent, such as an unknown parameter. JSON can
    carry half of a surrogate pair, and Python keeps it as text, but it cannot be
    written into a response: the refused request would end in HTTP 500. The detail is
    rendered as in :func:`request_validation_error_handler`, without redaction, since
    the routes write it themselves.

    Parameters
    ----------
    request : Request
        The request that was refused.
    exc : Exception
        The HTTP error that a route or the router raised.

    Returns
    -------
    Response
        The answer of FastAPI's own handler, with a detail that can be encoded.
    """
    error = cast(StarletteHTTPException, exc)
    printable = StarletteHTTPException(
        status_code=error.status_code,
        detail=_json_safe(error.detail, redact=False),
        headers=error.headers,
    )
    return await http_exception_handler(request, printable)


async def job_queue_full_handler(_request: Request, exc: Exception) -> Response:
    """Return HTTP 503 with the counts of the full job queue.

    Every slot and every place behind them was taken. Nothing was admitted or
    recorded, the request itself is valid and the same request can be repeated,
    so no route may answer it as invalid input or as an internal error.
    """
    detail = cast(StudioJobQueueFull, exc).to_public_detail()
    return JSONResponse(status_code=503, content={"detail": detail})


async def request_validation_error_handler(request: Request, exc: Exception) -> Response:
    """Return HTTP 422 even for non-finite numbers or unpaired Unicode surrogates.

    The default handler echoes the offending input inside the error detail; a
    non-finite float there makes the JSON encoder raise and turns a rejected
    request into HTTP 500. Unpaired Unicode surrogates fail UTF-8 encoding in
    the same way. Render non-finite numbers as text and unpaired surrogates as
    literal backslash escapes, retaining valid Unicode and field-error details.
    Identity requests and malformed JSON omit input and exception context;
    secret locations and nested credential keys never echo their values.
    """
    if not isinstance(exc, RequestValidationError):
        # Named invariant (owner ruling 2026-12-18): the application registers this handler
        # only for RequestValidationError, and Starlette calls a handler only for its
        # registered class and its subclasses; the check narrows the declared Exception type.
        raise exc  # pragma: no cover - named invariant
    # The router compares this path. ``request.url`` leaves out its tabs and line breaks.
    routed_path: str = request.scope["path"]
    identity_request = routed_path.startswith(("/api/studio/auth/", "/api/studio/identity/"))
    errors = []
    for error in exc.errors():
        safe_error = dict(error)
        secret_location = any(
            isinstance(part, str)
            and any(word in part.lower() for word in ("password", "token", "secret"))
            for part in error.get("loc", ())
        )
        if identity_request or secret_location or error.get("type") == "json_invalid":
            safe_error.pop("input", None)
            safe_error.pop("ctx", None)
        errors.append(safe_error)
    detail = _json_safe(jsonable_encoder(errors), redact=True)
    return JSONResponse(status_code=422, content={"detail": detail})
