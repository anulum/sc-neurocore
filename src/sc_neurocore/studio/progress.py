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
from typing import Annotated, Any

import numpy as np
from fastapi import HTTPException, WebSocketDisconnect
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
)

from sc_neurocore.studio.api.analysis_guards import (
    _analysis_budget_from_settings,
    _guard_analysis_request,
    _guard_model_scan_request,
)
from sc_neurocore.studio.api.schemas import StudioProtocol
from sc_neurocore.studio.firing_pattern import classify_firing_pattern
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.platform import AnalysisBudget, StudioRuntimeSettings
from sc_neurocore.studio.trace_projection import full_state_traces

logger = logging.getLogger("sc_neurocore.studio.progress")

DEFAULT_WS_PROGRESS_MAX_FRAME_BYTES = 65_536
DEFAULT_WS_PROGRESS_RECEIVE_TIMEOUT_SECONDS = 15.0
DEFAULT_WS_PROGRESS_MAX_CONCURRENT = 4
MAX_WS_HEATMAP_STEPS = 30
MAX_WS_PARAMS = 64
_QUEUE_PUT_TIMEOUT_SECONDS = 0.25
_QUEUE_MAX_WAIT_SECONDS = 5.0
_DEFAULT_PROGRESS_SEMAPHORE = threading.Semaphore(DEFAULT_WS_PROGRESS_MAX_CONCURRENT)


def _require_finite_number(value: object) -> float:
    """Reject booleans, non-numbers and non-finite floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    numeric = float(value)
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


class WsCharacterizeConfig(BaseModel):
    """Fail-closed configuration for a streamed characterisation request."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default="LIFNeuron",
        min_length=1,
        max_length=128,
        validation_alias=AliasChoices("name", "model_name"),
    )
    params: dict[str, Any] | None = None
    dt: Any = None
    duration: Any = 200.0
    current: Any = 10.0
    protocol: StudioProtocol = "constant"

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

    @field_validator("current")
    @classmethod
    def _check_current(cls, value: Any) -> float:
        """Validate injected current as a finite number."""
        return _require_finite_number(value)


class WsHeatmapConfig(BaseModel):
    """Fail-closed configuration for a streamed two-parameter heatmap sweep."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default="LIFNeuron",
        min_length=1,
        max_length=128,
        validation_alias=AliasChoices("name", "model_name"),
    )
    params: dict[str, Any] | None = None
    dt: Any = None
    duration: Any = 100.0
    current: Any = 10.0
    param_x: str = Field(min_length=1, max_length=64)
    x_min: Any = 0.0
    x_max: Any = 1.0
    x_steps: Annotated[StrictInt, Field(ge=1, le=MAX_WS_HEATMAP_STEPS)] = 10
    param_y: str = Field(min_length=1, max_length=64)
    y_min: Any = 0.0
    y_max: Any = 1.0
    y_steps: Annotated[StrictInt, Field(ge=1, le=MAX_WS_HEATMAP_STEPS)] = 10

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
    if isinstance(exc, ModelInputError):
        return "Invalid simulation input"
    if isinstance(exc, ModelSimulationFailure):
        return "Simulation failed"
    logger.exception("Studio WebSocket progress worker failed")
    return "Progress operation failed"


def _characterize_with_progress(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
) -> None:
    """Run characterisation with bounded, cancellable progress updates."""
    try:
        if _is_cancelled(cancel_event):
            return
        total_steps = 20 + 15 * 2 + 2
        step = 0

        if not _emit_progress(
            q,
            {"type": "progress", "step": "trace", "pct": 0, "msg": "Running default simulation"},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        ):
            return
        trace = simulate_fn(**base_config)
        pattern = classify_firing_pattern(trace["spikes"], trace["n_steps"], trace["dt"])
        step += 1

        base_current = base_config.get("current", 10.0)
        i_max = max(abs(base_current) * 3, 50)
        currents = np.linspace(0, i_max, 20).tolist()
        rates: list[float] = []

        for i, current_val in enumerate(currents):
            if _is_cancelled(cancel_event):
                return
            pct = int((step / total_steps) * 100)
            if not _emit_progress(
                q,
                {
                    "type": "progress",
                    "step": "fi_curve",
                    "pct": pct,
                    "msg": f"f-I curve {i + 1}/20",
                },
                cancel_event,
                put_timeout=put_timeout,
                max_wait=max_wait,
            ):
                return
            try:
                r = simulate_fn(**{**base_config, "current": current_val})
                rates.append(r["stats"]["rate_hz"])
            except Exception:
                rates.append(0.0)
            step += 1

        threshold_current = None
        for i, rate in enumerate(rates):
            if rate > 0:
                threshold_current = round(currents[i], 2)
                break

        max_rate = round(max(rates), 1) if rates else 0.0

        state_ranges = {}
        for var, values in full_state_traces(trace).items():
            arr = np.array(values)
            state_ranges[var] = {
                "min": round(float(np.min(arr)), 2),
                "max": round(float(np.max(arr)), 2),
                "mean": round(float(np.mean(arr)), 2),
            }

        params = base_config.get("params") or {}
        sensitivities: list[dict[str, Any]] = []
        param_list = list(params.items())[:15]
        for pi, (pname, pval) in enumerate(param_list):
            if _is_cancelled(cancel_event):
                return
            if pval == 0:
                step += 2
                continue
            pct = int((step / total_steps) * 100)
            if not _emit_progress(
                q,
                {
                    "type": "progress",
                    "step": "sensitivity",
                    "pct": pct,
                    "msg": f"Sensitivity {pi + 1}/{len(param_list)}: {pname}",
                },
                cancel_event,
                put_timeout=put_timeout,
                max_wait=max_wait,
            ):
                return
            delta = abs(pval) * 0.1
            try:
                r_lo = simulate_fn(**{**base_config, "params": {**params, pname: pval - delta}})
                r_hi = simulate_fn(**{**base_config, "params": {**params, pname: pval + delta}})
                rate_change = abs(r_hi["stats"]["rate_hz"] - r_lo["stats"]["rate_hz"])
                sensitivities.append({"param": pname, "rate_change": round(rate_change, 2)})
            except (ValueError, ZeroDivisionError, KeyError, RuntimeError):
                pass
            step += 2

        sensitivities.sort(key=lambda s: s["rate_change"], reverse=True)

        result = {
            "pattern": pattern,
            "fi_curve": {"currents": currents, "rates": rates},
            "threshold_current": threshold_current,
            "max_rate": max_rate,
            "state_ranges": state_ranges,
            "top_sensitivities": sensitivities[:5],
            "spike_count": trace["spike_count"],
            "stats": trace["stats"],
        }
        _emit_progress(
            q,
            {"type": "complete", "pct": 100, "result": result},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )
    except Exception as exc:
        _emit_progress(
            q,
            {"type": "error", "msg": _public_progress_error(exc)},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )


def _heatmap_with_progress(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    param_x: str,
    x_vals: list[float],
    param_y: str,
    y_vals: list[float],
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
) -> None:
    """Run 2D heatmap sweep with bounded, cancellable progress updates."""
    try:
        if _is_cancelled(cancel_event):
            return
        total = len(x_vals) * len(y_vals)
        rates: list[list[float]] = []
        done = 0
        params = base_config.get("params") or {}

        for xv in x_vals:
            row: list[float] = []
            for yv in y_vals:
                if _is_cancelled(cancel_event):
                    return
                pct = int((done / total) * 100) if total > 0 else 100
                if not _emit_progress(
                    q,
                    {
                        "type": "progress",
                        "step": "heatmap",
                        "pct": pct,
                        "msg": f"Sweep {done + 1}/{total}",
                    },
                    cancel_event,
                    put_timeout=put_timeout,
                    max_wait=max_wait,
                ):
                    return
                try:
                    sweep_params = {**params, param_x: float(xv), param_y: float(yv)}
                    r = simulate_fn(**{**base_config, "params": sweep_params})
                    row.append(r["stats"]["rate_hz"])
                except Exception:
                    row.append(0.0)
                done += 1
            rates.append(row)

        all_rates = [r for row in rates for r in row]
        result = {
            "param_x": param_x,
            "x_values": [float(v) for v in x_vals],
            "param_y": param_y,
            "y_values": [float(v) for v in y_vals],
            "rates": rates,
            "rate_min": round(min(all_rates), 2) if all_rates else 0,
            "rate_max": round(max(all_rates), 2) if all_rates else 0,
        }
        _emit_progress(
            q,
            {"type": "complete", "pct": 100, "result": result},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )
    except Exception as exc:
        _emit_progress(
            q,
            {"type": "error", "msg": _public_progress_error(exc)},
            cancel_event,
            put_timeout=put_timeout,
            max_wait=max_wait,
        )


def _scan_with_progress(
    q: queue.Queue[dict[str, Any]],
    *,
    cancel_event: threading.Event | None = None,
    put_timeout: float = _QUEUE_PUT_TIMEOUT_SECONDS,
    max_wait: float = _QUEUE_MAX_WAIT_SECONDS,
    list_models_fn: Callable[[], list[dict[str, Any]]] | None = None,
    simulate_model_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Scan all models with bounded, cancellable progress updates."""
    try:
        if _is_cancelled(cancel_event):
            return
        from sc_neurocore.studio.models import list_models, simulate_model

        active_list_models = list_models_fn or list_models
        active_simulate_model = simulate_model_fn or simulate_model
        models = active_list_models()
        total = len(models)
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
    except Exception as exc:
        _emit_progress(
            q,
            {"type": "error", "msg": _public_progress_error(exc)},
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
    recommended = detail.get("recommended_route")
    if isinstance(recommended, str):
        payload["recommended_route"] = recommended
    return payload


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
        else AnalysisBudget()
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
        except ValidationError:
            await _send_error_and_close(
                websocket,
                {"type": "error", "msg": "Invalid request"},
                code=1008,
            )
            return
        param_count = min(len(char_cfg.params or {}), 15)
        try:
            _guard_analysis_request(
                budget,
                simulation_count=1 + 20 + 2 * param_count,
                duration=char_cfg.duration,
                dt=char_cfg.dt,
                model_name=char_cfg.name,
            )
        except HTTPException as exc:
            await _send_error_and_close(websocket, _budget_error_payload(exc), code=1008)
            return

        from sc_neurocore.studio.models import simulate_model

        def char_sim_fn(**kw: Any) -> dict[str, Any]:
            return simulate_model(
                name=char_cfg.name,
                param_overrides=kw.get("params", char_cfg.params),
                dt=kw.get("dt", char_cfg.dt),
                duration=kw.get("duration", char_cfg.duration),
                current=kw.get("current", char_cfg.current),
                protocol=kw.get("protocol", char_cfg.protocol),
            )

        char_base_cfg: dict[str, Any] = {
            "params": char_cfg.params,
            "dt": char_cfg.dt,
            "duration": char_cfg.duration,
            "current": char_cfg.current,
        }
        worker_target = functools.partial(
            _characterize_with_progress,
            char_sim_fn,
            char_base_cfg,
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
        except ValidationError:
            await _send_error_and_close(
                websocket,
                {"type": "error", "msg": "Invalid request"},
                code=1008,
            )
            return
        try:
            _guard_analysis_request(
                budget,
                simulation_count=heat_cfg.x_steps * heat_cfg.y_steps,
                duration=heat_cfg.duration,
                dt=heat_cfg.dt,
                model_name=heat_cfg.name,
            )
        except HTTPException as exc:
            await _send_error_and_close(websocket, _budget_error_payload(exc), code=1008)
            return

        from sc_neurocore.studio.models import simulate_model

        def heat_sim_fn(**kw: Any) -> dict[str, Any]:
            return simulate_model(
                name=heat_cfg.name,
                param_overrides=kw.get("params"),
                dt=kw.get("dt", heat_cfg.dt),
                duration=kw.get("duration", heat_cfg.duration),
                current=kw.get("current", heat_cfg.current),
            )

        heat_base_cfg: dict[str, Any] = {
            "params": heat_cfg.params or {},
            "duration": heat_cfg.duration,
            "current": heat_cfg.current,
        }
        x_vals = np.linspace(heat_cfg.x_min, heat_cfg.x_max, heat_cfg.x_steps).tolist()
        y_vals = np.linspace(heat_cfg.y_min, heat_cfg.y_max, heat_cfg.y_steps).tolist()
        worker_target = functools.partial(
            _heatmap_with_progress,
            heat_sim_fn,
            heat_base_cfg,
            heat_cfg.param_x,
            x_vals,
            heat_cfg.param_y,
            y_vals,
            q,
            cancel_event=cancel_event,
        )

    elif op == "scan":
        from sc_neurocore.studio.models import list_models

        try:
            _guard_model_scan_request(
                budget,
                model_count=len(list_models()),
                duration=100.0,
            )
        except HTTPException as exc:
            await _send_error_and_close(websocket, _budget_error_payload(exc), code=1008)
            return
        worker_target = functools.partial(_scan_with_progress, q, cancel_event=cancel_event)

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
    try:
        while True:
            try:
                msg = await loop.run_in_executor(None, q.get, True, 1.0)
                await websocket.send_json(msg)
                if msg["type"] in ("complete", "error"):
                    break
            except queue.Empty:
                if not thread.is_alive():
                    break
                await websocket.send_json({"type": "heartbeat"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        cancel_event.set()

    try:
        await websocket.close()
    except (WebSocketDisconnect, RuntimeError):
        pass
