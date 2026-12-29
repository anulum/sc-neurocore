# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — WebSocket progress streaming for Studio long-running ops

"""Bounded, cancellable WebSocket progress streaming for Studio operations."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable
from typing import Annotated, Any, Self

from fastapi import HTTPException, WebSocketDisconnect
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from sc_neurocore.neurons.seed_domain import SeedOutOfDomain
from sc_neurocore.studio.analysis import HeatmapProgress, HeatmapRefused
from sc_neurocore.studio.api.analysis_guards import (
    _analysis_budget_from_settings,
    _guard_analysis_request,
    _guard_model_scan_request,
    guard_heatmap_budget,
    run_heatmap_analysis,
    validate_parameter_sweep_trial,
)
from sc_neurocore.studio.api.schemas import (
    ExperimentSeed,
    ModelSimulateRequest,
    PositiveFiniteFloat,
    StudioProtocol,
    StudioTrial,
    require_axis_span,
)
from sc_neurocore.studio.characterize import (
    _catalogue_simulation_count,
    characterize_catalogue,
    characterize_model,
)
from sc_neurocore.studio.event_detection import DEFAULT_EVENT_DETECTION
from sc_neurocore.studio.experiment_spec import ExperimentRejected
from sc_neurocore.studio.firing_pattern import classify_firing_pattern
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.platform import AnalysisBudget, StudioRuntimeSettings
from sc_neurocore.studio.request_faults import first_fault

logger = logging.getLogger("sc_neurocore.studio.progress")

DEFAULT_WS_PROGRESS_MAX_FRAME_BYTES = 65_536
DEFAULT_WS_PROGRESS_RECEIVE_TIMEOUT_SECONDS = 15.0
DEFAULT_WS_PROGRESS_MAX_CONCURRENT = 4
MAX_WS_HEATMAP_STEPS = 30
MAX_WS_PARAMS = 64
_QUEUE_PUT_TIMEOUT_SECONDS = 0.25
_QUEUE_MAX_WAIT_SECONDS = 5.0
_DEFAULT_PROGRESS_SEMAPHORE = threading.Semaphore(DEFAULT_WS_PROGRESS_MAX_CONCURRENT)
_DEFAULT_ANALYSIS_BUDGET = AnalysisBudget()


def _require_finite_number(value: object) -> float:
    """Require a numeric value representable as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError("Expected a finite number")
    return numeric


def _require_positive_finite_number(value: object) -> float:
    """Reject booleans, non-numbers, non-finite floats and non-positive values."""
    numeric = _require_finite_number(value)
    if numeric <= 0.0:
        raise ValueError("Expected a positive finite number")
    return numeric


def _validate_param_mapping(
    value: dict[str, Any] | None,
) -> dict[str, int | float] | None:
    """Validate bounded parameter overrides without coercing booleans."""
    if value is None:
        return None
    if len(value) > MAX_WS_PARAMS:
        raise ValueError("Too many parameter overrides")
    validated: dict[str, int | float] = {}
    for key, raw in value.items():
        if not isinstance(key, str) or not key or len(key) > 64:
            raise ValueError("Invalid parameter name")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("Parameter value must be numeric")
        if isinstance(raw, float) and not math.isfinite(raw):
            raise ValueError("Parameter value must be finite")
        validated[key] = raw
    return validated


class WsCharacterizeConfig(ModelSimulateRequest):
    """Use the HTTP simulation fields and preserve streamed-request defaults."""

    name: str = Field(
        default="LIFNeuron",
        min_length=1,
        max_length=128,
        validation_alias=AliasChoices("name", "model_name"),
    )
    duration: PositiveFiniteFloat = 200.0

    @field_validator("params")
    @classmethod
    def _check_params(cls, value: dict[str, Any] | None) -> dict[str, int | float] | None:
        """Apply the stream's bounds to parameter count and names."""
        return _validate_param_mapping(value)


class WsHeatmapConfig(BaseModel):
    """Fail-closed configuration for a streamed two-parameter heatmap sweep."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default="LIFNeuron",
        min_length=1,
        max_length=128,
        validation_alias=AliasChoices("name", "model_name"),
        serialization_alias="model_name",
    )
    params: dict[str, Any] | None = None
    dt: Any = None
    duration: Any = 100.0
    current: Any = 10.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    param_x: str = Field(min_length=1, max_length=64)
    x_min: Any = 0.0
    x_max: Any = 1.0
    x_steps: Annotated[StrictInt, Field(ge=1, le=MAX_WS_HEATMAP_STEPS)] = 10
    param_y: str = Field(min_length=1, max_length=64)
    y_min: Any = 0.0
    y_max: Any = 1.0
    y_steps: Annotated[StrictInt, Field(ge=1, le=MAX_WS_HEATMAP_STEPS)] = 10
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    @field_validator("params")
    @classmethod
    def _check_params(cls, value: dict[str, Any] | None) -> dict[str, int | float] | None:
        """Validate parameter override names, count and numeric finiteness."""
        return _validate_param_mapping(value)

    @field_validator("dt")
    @classmethod
    def _check_dt(cls, value: Any) -> float | None:
        """Validate optional timestep as a positive finite number."""
        if value is None:
            return None
        return _require_positive_finite_number(value)

    @field_validator("duration")
    @classmethod
    def _check_duration(cls, value: Any) -> float:
        """Validate simulation duration as a positive finite number."""
        return _require_positive_finite_number(value)

    @field_validator("current", "x_min", "x_max", "y_min", "y_max")
    @classmethod
    def _check_finite(cls, value: Any) -> float:
        """Validate sweep endpoints and current as finite numbers."""
        return _require_finite_number(value)

    @model_validator(mode="after")
    def _refuse_an_axis_without_span(self) -> Self:
        """Refuse equal bounds as the route does; an axis of one value has no span to state."""
        if self.x_steps > 1:
            require_axis_span("x", self.x_min, self.x_max)
        if self.y_steps > 1:
            require_axis_span("y", self.y_min, self.y_max)
        return self


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    """Return whether a worker has been signalled to stop."""
    return cancel_event is not None and cancel_event.is_set()


def _emit_progress(
    q: queue.Queue[dict[str, Any]],
    item: dict[str, Any],
    cancel_event: threading.Event | None,
    *,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
) -> bool:
    """Push one progress frame without blocking permanently on a disconnected reader."""
    deadline = time.monotonic() + max(0.0, max_wait)
    while True:
        if _is_cancelled(cancel_event):
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            q.put(item, timeout=min(put_timeout, remaining))
            return True
        except queue.Full:
            continue


def _public_progress_error(exc: Exception) -> str:
    """Translate a worker exception into a secret-free, path-free error message."""
    cause = exc.__cause__
    if isinstance(exc, ExperimentRejected) and isinstance(cause, SeedOutOfDomain):
        low, high = cause.domain
        return f"seed: the model accepts integers in [{low}, {high}]"
    if isinstance(exc, (ModelInputError, ExperimentRejected)):
        return "Invalid simulation input"
    if isinstance(exc, ModelSimulationFailure):
        return "Simulation failed"
    if isinstance(exc, HeatmapRefused):
        return str(exc)
    logger.exception("Studio WebSocket progress worker failed")
    return "Progress operation failed"


def _error_frame(exc: Exception) -> dict[str, Any]:
    """Return the last frame of a failed operation.

    A refusal carries the detail that the direct route answers with, so that both name the
    same field and reason.
    """
    frame: dict[str, Any] = {"type": "error", "msg": _public_progress_error(exc)}
    if isinstance(
        exc, (ExperimentRejected, HeatmapRefused, ModelInputError, ModelSimulationFailure)
    ):
        frame["detail"] = exc.to_public_detail()
    return frame


def _invalid_request_frame(error: ValidationError) -> dict[str, Any]:
    """Return the frame that names the first wrong field of a configuration."""
    field, reason = first_fault(error)
    place = {"field": field} if field else {}
    detail = {"error": "invalid_request", **place, "reason": reason}
    return {"type": "error", "msg": "Invalid request", "detail": detail}


class _ProgressStopped(Exception):
    """The stream was cancelled or could not accept another frame."""


def _characterize_with_progress(
    simulate_fn: Callable[..., dict[str, Any]] | None,
    base_config: dict[str, Any],
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
) -> None:
    """Stream the shared scientific result with bounded cancellation and backpressure."""
    emit = functools.partial(
        _emit_progress, cancel_event=cancel_event, put_timeout=put_timeout, max_wait=max_wait
    )

    def progress(step: str, percent: int, message: str) -> None:
        """Report an upcoming sample or stop before entering its simulator."""
        if not emit(q, {"type": "progress", "step": step, "pct": percent, "msg": message}):
            raise _ProgressStopped

    try:
        result = (
            characterize_catalogue(base_config, progress=progress)
            if simulate_fn is None
            else characterize_model(simulate_fn, base_config, progress=progress)
        )
        emit(q, {"type": "complete", "pct": 100, "result": result})
    except _ProgressStopped:
        return
    except Exception as exc:
        emit(q, _error_frame(exc))


class _HeatmapStopped(Exception):
    """A disconnected or backpressured stream asked the sweep to stop."""


def _heatmap_with_progress(
    run: Callable[[HeatmapProgress], dict[str, Any]],
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
) -> None:
    """Stream the shared sweep with bounded cancellation and backpressure."""
    emit = functools.partial(
        _emit_progress, q, cancel_event=cancel_event, put_timeout=put_timeout, max_wait=max_wait
    )

    def report(done: int, total: int) -> None:
        """Report a point or stop before the simulator starts it."""
        if not emit(
            {
                "type": "progress",
                "step": "heatmap",
                "pct": done * 100 // total,
                "msg": f"Sweep {done + 1}/{total}",
            }
        ):
            raise _HeatmapStopped

    if _is_cancelled(cancel_event):
        return
    try:
        result = run(report)
        emit({"type": "complete", "pct": 100, "result": result})
    except _HeatmapStopped:
        return
    except Exception as exc:
        emit(_error_frame(exc))


def _scan_with_progress(
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    budget: AnalysisBudget = _DEFAULT_ANALYSIS_BUDGET,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
    list_models_fn: Callable[[], list[dict[str, Any]]] | None = None,
    simulate_model_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Admit the acquired catalogue and scan it with bounded progress updates."""
    try:
        if _is_cancelled(cancel_event):
            return
        from sc_neurocore.studio.models import list_models, simulate_model

        active_list_models = list_models_fn or list_models
        active_simulate_model = simulate_model_fn or simulate_model
        models = active_list_models()
        if _is_cancelled(cancel_event):
            return
        total = len(models)
        _guard_model_scan_request(budget, model_count=total, duration=100.0, models=models)
        results: list[dict[str, Any]] = []

        for i, model_info in enumerate(models):
            if _is_cancelled(cancel_event):
                return
            pct = int((i / total) * 100) if total > 0 else 100
            if not _emit_progress(
                q,
                {
                    "type": "progress",
                    "step": "scan",
                    "pct": pct,
                    "msg": f"Scanning {model_info['name']} ({i + 1}/{total})",
                },
                cancel_event,
                put_timeout=put_timeout,
                max_wait=max_wait,
            ):
                return
            try:
                r = active_simulate_model(name=model_info["name"], current=10.0, duration=100.0)
                pattern = classify_firing_pattern(r["spikes"], r["n_steps"], r["dt"])
                results.append(
                    {
                        "name": model_info["name"],
                        "category": model_info["category"],
                        "pattern": pattern["pattern"],
                        "description": pattern["description"],
                        "rate_hz": r["stats"]["rate_hz"],
                        "spike_count": r["spike_count"],
                    }
                )
            except Exception:
                results.append(
                    {
                        "name": model_info["name"],
                        "category": model_info["category"],
                        "pattern": "error",
                        "description": "Simulation failed",
                        "rate_hz": 0,
                        "spike_count": 0,
                    }
                )

        _emit_progress(
            q,
            {"type": "complete", "pct": 100, "result": results},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )
    except HTTPException as exc:
        _emit_progress(
            q,
            {**_budget_error_payload(exc), "_close_code": 1008},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )
    except Exception as exc:
        _emit_progress(
            q,
            _error_frame(exc),
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )


def _reject_non_finite_json_constant(token: str) -> Any:
    """Reject non-standard NaN and Infinity JSON constants."""
    raise ValueError(f"Non-finite JSON constant not permitted: {token}")


async def _send_error_and_close(
    websocket: Any,
    payload: dict[str, Any],
    *,
    code: int = 1000,
) -> None:
    """Send one error payload and close the socket, ignoring disconnect races."""
    try:
        await websocket.send_json(payload)
    except (WebSocketDisconnect, RuntimeError):
        return
    try:
        await websocket.close(code=code)
    except (WebSocketDisconnect, RuntimeError):
        return


def _run_with_semaphore(
    target: Callable[[], None],
    semaphore: threading.Semaphore,
) -> None:
    """Run one worker target and always release its concurrency slot."""
    try:
        target()
    finally:
        semaphore.release()


def _parse_opening_request(raw: str) -> dict[str, Any] | None:
    """Parse the opening WebSocket JSON frame and require a JSON object."""
    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_json_constant)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _budget_error_payload(exc: HTTPException) -> dict[str, Any]:
    """Convert an analysis-budget HTTPException into a safe WebSocket error payload."""
    detail: dict[str, Any] = exc.detail if isinstance(exc.detail, dict) else {}
    payload: dict[str, Any] = {
        "type": "error",
        "code": "analysis_budget_exceeded",
        "msg": "Request exceeds synchronous analysis budget",
    }
    if detail.get("limit") == "timestep":
        payload["msg"] = "Analysis duration or timestep is outside the supported range"
    recommended = detail.get("recommended_route")
    if isinstance(recommended, str):
        payload["recommended_route"] = recommended
    return payload


def _heatmap_admission_error(
    budget: AnalysisBudget, request: dict[str, Any], config: WsHeatmapConfig
) -> dict[str, Any] | None:
    """Return the public refusal before a heatmap reserves a worker slot."""
    try:
        validate_parameter_sweep_trial(request, config.param_x, config.param_y)
        guard_heatmap_budget(budget, request)
    except (ExperimentRejected, ModelInputError) as refusal:
        return _error_frame(refusal)
    except HTTPException as exc:
        return _budget_error_payload(exc)
    return None


async def ws_progress_handler(
    websocket: Any,
    *,
    settings: StudioRuntimeSettings | None = None,
    max_frame_bytes: int | None = None,
    receive_timeout_seconds: float | None = None,
    concurrency_semaphore: threading.Semaphore | None = None,
    thread_factory: Callable[..., Any] = threading.Thread,
) -> None:
    """WebSocket handler for bounded, cancellable Studio progress operations."""
    app_state = getattr(getattr(websocket, "app", None), "state", None)
    active_settings = (
        settings if settings is not None else getattr(app_state, "studio_runtime_settings", None)
    )
    active_timeout = (
        receive_timeout_seconds
        if receive_timeout_seconds is not None
        else getattr(
            app_state,
            "studio_progress_receive_timeout_seconds",
            DEFAULT_WS_PROGRESS_RECEIVE_TIMEOUT_SECONDS,
        )
    )
    active_semaphore = (
        concurrency_semaphore
        if concurrency_semaphore is not None
        else getattr(app_state, "studio_progress_semaphore", _DEFAULT_PROGRESS_SEMAPHORE)
    )
    frame_limit = (
        max_frame_bytes
        if max_frame_bytes is not None
        else (
            min(active_settings.max_request_body_bytes, DEFAULT_WS_PROGRESS_MAX_FRAME_BYTES)
            if active_settings is not None
            else DEFAULT_WS_PROGRESS_MAX_FRAME_BYTES
        )
    )
    budget = (
        _analysis_budget_from_settings(active_settings)
        if active_settings is not None
        else _DEFAULT_ANALYSIS_BUDGET
    )

    try:
        raw = await asyncio.wait_for(
            websocket.receive_text(),
            timeout=active_timeout,
        )
    except TimeoutError:
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Request timed out"},
            code=1008,
        )
        return
    except (WebSocketDisconnect, RuntimeError):
        return
    except Exception:
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Invalid request"},
            code=1008,
        )
        return

    if not isinstance(raw, str) or len(raw.encode("utf-8")) > frame_limit:
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Request exceeds maximum message size"},
            code=1009,
        )
        return

    request = _parse_opening_request(raw)
    if request is None:
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Invalid request"},
            code=1008,
        )
        return

    op = request.get("op")
    if not isinstance(op, str):
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Invalid request"},
            code=1008,
        )
        return

    q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
    cancel_event = threading.Event()
    worker_target: Callable[[], None]

    if op == "characterize":
        raw_config = request.get("config", {})
        if not isinstance(raw_config, dict):
            await _send_error_and_close(
                websocket,
                {"type": "error", "msg": "Invalid request"},
                code=1008,
            )
            return
        try:
            char_cfg = WsCharacterizeConfig.model_validate(raw_config)
        except ValidationError as refusal:
            await _send_error_and_close(websocket, _invalid_request_frame(refusal), code=1008)
            return
        try:
            _guard_analysis_request(
                budget,
                simulation_count=_catalogue_simulation_count(char_cfg.params),
                duration=char_cfg.duration,
                dt=char_cfg.dt,
                model_name=char_cfg.name,
                params=char_cfg.params,
                has_job=False,
            )
        except HTTPException as exc:
            await _send_error_and_close(websocket, _budget_error_payload(exc), code=1008)
            return

        worker_target = functools.partial(
            _characterize_with_progress,
            None,
            char_cfg.model_dump(),
            q,
            cancel_event=cancel_event,
        )

    elif op == "heatmap":
        raw_config = request.get("config", {})
        if not isinstance(raw_config, dict):
            await _send_error_and_close(
                websocket,
                {"type": "error", "msg": "Invalid request"},
                code=1008,
            )
            return
        try:
            heat_cfg = WsHeatmapConfig.model_validate(raw_config)
        except ValidationError as refusal:
            await _send_error_and_close(websocket, _invalid_request_frame(refusal), code=1008)
            return
        heat_request = {
            "equations": None,
            "init": None,
            "threshold": None,
            "reset": None,
            "detection": DEFAULT_EVENT_DETECTION,
            **heat_cfg.model_dump(by_alias=True),
        }
        heat_error = _heatmap_admission_error(budget, heat_request, heat_cfg)
        if heat_error is not None:
            await _send_error_and_close(websocket, heat_error, code=1008)
            return

        worker_target = functools.partial(
            _heatmap_with_progress,
            functools.partial(run_heatmap_analysis, heat_request),
            q,
            cancel_event=cancel_event,
        )

    elif op == "scan":
        worker_target = functools.partial(
            _scan_with_progress, q, budget=budget, cancel_event=cancel_event
        )

    else:
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Unknown operation"},
            code=1000,
        )
        return

    if not active_semaphore.acquire(blocking=False):
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Too many concurrent progress operations"},
            code=1013,
        )
        return

    thread = thread_factory(
        target=_run_with_semaphore,
        args=(worker_target, active_semaphore),
        daemon=True,
    )
    try:
        thread.start()
    except Exception:
        active_semaphore.release()
        await _send_error_and_close(
            websocket,
            {"type": "error", "msg": "Progress operation failed"},
            code=1011,
        )
        return

    loop = asyncio.get_running_loop()
    close_code = 1000
    try:
        while True:
            try:
                msg = await loop.run_in_executor(None, q.get, True, 1.0)
                close_code = msg.pop("_close_code", 1000)
                await websocket.send_json(msg)
                if msg["type"] in ("complete", "error"):
                    break
            except queue.Empty:
                if thread.is_alive():
                    await websocket.send_json({"type": "heartbeat"})
                    continue
                # The worker can put its final frame after the queue wait expires.
                if q.empty():
                    await _send_error_and_close(
                        websocket,
                        {
                            "type": "error",
                            "msg": "Progress operation ended before sending a result",
                        },
                        code=1011,
                    )
                    return
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        cancel_event.set()

    try:
        await websocket.close(code=close_code)
    except (WebSocketDisconnect, RuntimeError):
        pass
