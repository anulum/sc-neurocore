# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synthesis and place-and-route routes

"""Run bounded synthesis, estimation, and place-and-route adapters."""

from __future__ import annotations

import copy
import os
import threading
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from fastapi import APIRouter, HTTPException

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import SynthesisTerminalRequest
from sc_neurocore.studio.platform.synthesis_process import (
    SYNTHESIS_MULTI_TARGET_PROCESS_TASK,
    SYNTHESIS_PNR_PROCESS_TASK,
    SYNTHESIS_RUN_PROCESS_TASK,
    SYNTHESIS_TERMINAL_PROCESS_TASK,
)
from sc_neurocore.studio.selected_rtl_evidence import selected_rtl_chain
from sc_neurocore.studio.synthesis import (
    check_tools,
    estimate_resources,
    supported_targets,
    validate_pnr_job_id,
    validate_pnr_relative_path,
)


_Input = ParamSpec("_Input")
_Value = TypeVar("_Value")
_TOOLS_STATUS_CACHE_TTL_SECONDS = 30.0
_MAX_ESTIMATE_IR_OPS = 10_000_000
_TOOLS_STATUS_LOCK = threading.Lock()
_TOOLS_STATUS_CACHE: tuple[float, str, dict[str, Any]] | None = None


def clear_tools_status_cache() -> None:
    """Invalidate the cached EDA tool-availability snapshot."""
    global _TOOLS_STATUS_CACHE
    with _TOOLS_STATUS_LOCK:
        _TOOLS_STATUS_CACHE = None


def _cached_tools_status() -> dict[str, Any]:
    """Return a defensive copy of tool detection results cached for a short TTL."""
    global _TOOLS_STATUS_CACHE
    path_env = os.environ.get("PATH", "")
    now = time.monotonic()
    with _TOOLS_STATUS_LOCK:
        cached = _TOOLS_STATUS_CACHE
        if (
            cached is not None
            and cached[1] == path_env
            and (now - cached[0]) < _TOOLS_STATUS_CACHE_TTL_SECONDS
        ):
            return copy.deepcopy(cached[2])
    fresh = check_tools()
    with _TOOLS_STATUS_LOCK:
        _TOOLS_STATUS_CACHE = (time.monotonic(), path_env, copy.deepcopy(fresh))
    return copy.deepcopy(fresh)


def _checked(
    check: Callable[_Input, _Value], *args: _Input.args, **kwargs: _Input.kwargs
) -> _Value:
    """Return the result of a check, or answer HTTP 422 with its reason before a job exists."""
    try:
        return check(*args, **kwargs)
    except AuthoredRefusal as refusal:
        raise HTTPException(422, str(refusal)) from None


def _validate_synthesis_verilog(verilog: Any) -> str:
    """Return validated Verilog source for bounded synthesis worker routes."""
    if not isinstance(verilog, str):
        raise HTTPException(422, "verilog source must be a string")
    if not verilog.strip():
        raise HTTPException(422, "verilog source required")
    try:
        size = len(verilog.encode("utf-8"))
    except UnicodeEncodeError:
        raise HTTPException(422, "verilog source holds half of a surrogate pair") from None
    if size > 2 * 1024 * 1024:
        raise HTTPException(422, "verilog source exceeds 2 MiB size limit")
    return verilog


def _validate_synthesis_target(target: Any) -> str:
    """Return a validated synthesis target identifier."""
    targets = supported_targets()
    if not isinstance(target, str) or target not in targets:
        raise HTTPException(422, f"unknown synthesis target; supported targets: {list(targets)}")
    return target


def build_synthesis_router(context: StudioApiContext) -> APIRouter:
    """Build the synthesis and place-and-route router over shared Studio runtime state."""
    router = APIRouter()
    eda_process_limits = context.eda_process_limits
    run_studio_process_job_sync = context.run_studio_process_job_sync

    @router.get("/api/synth/tools-status")
    def api_synth_tools() -> Any:
        return _cached_tools_status()

    @router.post("/api/synth/run")
    def api_synth_run(data: dict[str, Any]) -> Any:
        verilog = _validate_synthesis_verilog(data.get("verilog", ""))
        target = _validate_synthesis_target(data.get("target", "ice40"))
        return _safe(
            lambda: run_studio_process_job_sync(
                kind="synthesis",
                owner="studio-synthesis",
                task_path=SYNTHESIS_RUN_PROCESS_TASK,
                include_job_receipt=True,
                payload={
                    "eda_process_cpu_seconds": eda_process_limits.cpu_seconds,
                    "eda_process_memory_bytes": eda_process_limits.address_space_bytes,
                    "eda_process_wall_seconds": eda_process_limits.wall_seconds,
                    "target": target,
                    "verilog": verilog,
                },
            )
        )

    @router.post("/api/synth/multi-target")
    def api_synth_multi(data: dict[str, Any]) -> Any:
        verilog = _validate_synthesis_verilog(data.get("verilog", ""))
        return _safe(
            lambda: run_studio_process_job_sync(
                kind="synthesis",
                owner="studio-synthesis",
                task_path=SYNTHESIS_MULTI_TARGET_PROCESS_TASK,
                include_job_receipt=True,
                payload={
                    "eda_process_cpu_seconds": eda_process_limits.cpu_seconds,
                    "eda_process_memory_bytes": eda_process_limits.address_space_bytes,
                    "eda_process_wall_seconds": eda_process_limits.wall_seconds,
                    "verilog": verilog,
                },
            )
        )

    @router.post("/api/synth/terminal")
    def api_synth_terminal(req: SynthesisTerminalRequest) -> Any:
        verilog = _validate_synthesis_verilog(req.verilog)
        target = _validate_synthesis_target(req.target)
        _checked(
            selected_rtl_chain,
            verilog,
            compile_traceability=req.compile_traceability,
            cosim_parity=req.cosim_parity,
        )
        return _safe(
            lambda: run_studio_process_job_sync(
                kind="synthesis",
                owner="studio-synthesis-terminal",
                task_path=SYNTHESIS_TERMINAL_PROCESS_TASK,
                include_job_receipt=True,
                payload={
                    "compile_traceability": req.compile_traceability,
                    "cosim_parity": req.cosim_parity,
                    "eda_process_cpu_seconds": eda_process_limits.cpu_seconds,
                    "eda_process_memory_bytes": eda_process_limits.address_space_bytes,
                    "eda_process_wall_seconds": eda_process_limits.wall_seconds,
                    "target": target,
                    "verilog": verilog,
                },
            )
        )

    @router.post("/api/synth/estimate")
    def api_synth_estimate(data: dict[str, Any]) -> Any:
        raw_ir_op_count = data.get("ir_op_count", 0)
        target = _validate_synthesis_target(data.get("target", "ice40"))
        if type(raw_ir_op_count) is not int:
            raise HTTPException(422, "ir_op_count must be an integer >= 1")
        ir_op_count = raw_ir_op_count
        if ir_op_count < 1 or ir_op_count > _MAX_ESTIMATE_IR_OPS:
            raise HTTPException(422, f"ir_op_count must be between 1 and {_MAX_ESTIMATE_IR_OPS}")
        return _safe(lambda: estimate_resources(ir_op_count, target))

    @router.post("/api/synth/pnr")
    def api_synth_pnr(data: dict[str, Any]) -> Any:
        raw_job_id = data.get("job_id")
        raw_json_path = data.get("json_path")
        if raw_job_id is not None and raw_json_path is not None:
            raise HTTPException(422, "provide either job_id or json_path, not both")
        if raw_job_id is not None:
            job_id = _checked(validate_pnr_job_id, raw_job_id)
            target = _validate_synthesis_target(data.get("target", "ice40"))
            payload: dict[str, Any] = {
                "eda_process_cpu_seconds": eda_process_limits.cpu_seconds,
                "eda_process_memory_bytes": eda_process_limits.address_space_bytes,
                "eda_process_wall_seconds": eda_process_limits.wall_seconds,
                "job_id": job_id,
                "target": target,
            }
        else:
            if not isinstance(raw_json_path, str) or not raw_json_path.strip():
                raise HTTPException(422, "job_id or confined relative json_path required")
            confined_path = _checked(validate_pnr_relative_path, raw_json_path)
            target = _validate_synthesis_target(data.get("target", "ice40"))
            payload = {
                "eda_process_cpu_seconds": eda_process_limits.cpu_seconds,
                "eda_process_memory_bytes": eda_process_limits.address_space_bytes,
                "eda_process_wall_seconds": eda_process_limits.wall_seconds,
                "json_path": confined_path,
                "target": target,
            }
        return _safe(
            lambda: run_studio_process_job_sync(
                kind="synthesis",
                owner="studio-pnr",
                task_path=SYNTHESIS_PNR_PROCESS_TASK,
                include_job_receipt=True,
                payload=payload,
            )
        )

    return router
