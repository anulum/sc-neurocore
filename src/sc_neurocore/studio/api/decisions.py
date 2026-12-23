# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio policy decisions that do not hold up the event loop

"""Decide on requests in worker threads, because a decision waits for its audit row."""

from __future__ import annotations

from functools import partial

from anyio import CapacityLimiter, fail_after, to_thread

from sc_neurocore.studio.platform import (
    AuditSinkError,
    PolicyDecision,
    PolicyGateway,
    Principal,
    RoutePolicy,
    RouteVisibility,
)


class RecordedDecisions:
    """Ask the policy gateway without stopping the event loop.

    A decision that is recorded waits for the audit log, and another process may hold the log
    for seconds. On the event loop every other answer would wait with it. The threads are apart
    from those that run the routes, so that waiting decisions leave those free.

    Parameters
    ----------
    gateway : PolicyGateway
        Decides and records.
    threads : int, default=40
        How many decisions may wait for the log at once.
    line_seconds : float, default=10.0
        How long a decision may wait for one of these threads before the request is refused.
        Requests would otherwise pile up while the log cannot be had.
    """

    def __init__(
        self, gateway: PolicyGateway, *, threads: int = 40, line_seconds: float = 10.0
    ) -> None:
        self._gateway = gateway
        self._threads = CapacityLimiter(threads)
        self._line_seconds = line_seconds

    async def authorize(
        self,
        policy: RoutePolicy,
        *,
        principal: Principal | None,
        route: str,
        request_id: str | None,
        identity_failure_reason: str | None,
    ) -> PolicyDecision:
        """Return the gateway's decision once its audit row is written.

        Parameters
        ----------
        policy : RoutePolicy
            The policy of the route.
        principal : Principal | None
            Who asks, if known.
        route : str
            The path template of the route.
        request_id : str | None
            The request's identifier for the audit row.
        identity_failure_reason : str | None
            Why the caller is not known.

        Returns
        -------
        PolicyDecision
            Whether the request is served.

        Raises
        ------
        AuditSinkError
            When the row cannot be written, or when no thread came free in time.
        """
        decide = partial(
            self._gateway.authorize,
            policy,
            principal=principal,
            route=route,
            request_id=request_id,
            identity_failure_reason=identity_failure_reason,
        )
        if policy.visibility is RouteVisibility.PUBLIC:
            # nothing is recorded, so nothing can wait
            return decide()
        try:
            # the time runs only until a thread takes the decision, which then ends by itself
            with fail_after(self._line_seconds):
                return await to_thread.run_sync(decide, limiter=self._threads)
        except TimeoutError as error:
            raise AuditSinkError("Studio audit append failed.") from error


__all__ = ["RecordedDecisions"]
