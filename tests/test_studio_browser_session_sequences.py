# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Any sequence of sign-ins, sign-outs and waiting

"""Whatever sign-ins, sign-outs and revocations follow each other, only a live session is accepted."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from sc_neurocore.studio.platform.policy import Principal
from sc_neurocore.studio.platform.sessions import (
    StudioBrowserSessionCapacityError,
    StudioBrowserSessionManager,
)

LIFETIME = 60
PEOPLE = st.sampled_from(["anna", "boris", "cyril"])


class BrowserSessions(RuleBasedStateMachine):
    """People sign in on several browsers, sign out, lose their access and let sessions run out."""

    def __init__(self) -> None:
        super().__init__()
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.manager = StudioBrowserSessionManager(
            ttl_seconds=LIFETIME,
            clock=lambda: self.now,
            max_sessions=3,
            max_sessions_per_principal=2,
        )
        self.issued: list[tuple[str, str, datetime]] = []
        self.ended: set[str] = set()

    def live(self) -> dict[str, str]:
        """Return the person behind every token that must be accepted now."""
        return {
            token: person
            for token, person, end in self.issued
            if token not in self.ended and self.now < end
        }

    @rule(person=PEOPLE)
    def sign_in(self, person: str) -> None:
        """Model expiry, replacement in issue order and refusal when no place is free."""
        principal = Principal(principal_id=person, roles=frozenset({person}))
        live = self.live()
        owned = [token for token, owner in live.items() if owner == person]
        if len(owned) == 2:
            self.ended.add(owned[0])
        elif len(live) == 3:
            with pytest.raises(StudioBrowserSessionCapacityError):
                self.manager.issue(principal)
            return
        issue = self.manager.issue(principal)
        assert issue.expires_at_utc == self.now + timedelta(seconds=LIFETIME)
        assert issue.bearer_token not in {token for token, _, _ in self.issued}
        self.issued.append((issue.bearer_token, person, issue.expires_at_utc))

    @rule(number=st.integers(0, 9))
    def sign_out(self, number: int) -> None:
        """End one session, and say whether there was one to end."""
        token = self.issued[number][0] if number < len(self.issued) else "unknown"
        there = token in self.live()
        assert self.manager.revoke_authorization_header(f"Bearer {token}") is there
        self.ended.add(token)

    @rule(person=PEOPLE)
    def withdraw_access(self, person: str) -> None:
        """End every session of one person and count the live ones."""
        mine = [token for token, owner in self.live().items() if owner == person]
        assert self.manager.revoke_principal(person) == len(mine)
        self.ended.update(mine)

    @rule(seconds=st.sampled_from([1, 20, LIFETIME - 1, LIFETIME]))
    def wait(self, seconds: int) -> None:
        """Let time pass; a session ends at the very second of its limit."""
        self.now += timedelta(seconds=seconds)

    @invariant()
    def exactly_the_live_sessions_are_accepted(self) -> None:
        """Check each token that was ever issued, and what the page is told about it."""
        live = self.live()
        for token, _, _ in self.issued:
            result = self.manager.authenticate_authorization_header(f"Bearer {token}")
            person = live.get(token)
            assert (result.principal.principal_id if result.principal else None) == person
            assert result.failure_reason == (None if person else "invalid_browser_session")
            assert self.manager.public_session(f"Bearer {token}") == {
                "authenticated": person is not None,
                "principal_id": person,
                "roles": [person] if person else [],
            }


TestBrowserSessions = BrowserSessions.TestCase
TestBrowserSessions.settings = settings(max_examples=100, stateful_step_count=20, deadline=None)


@pytest.fixture
def eager_threads() -> Iterator[None]:
    """Let the interpreter change threads as often as it can, as on a busy server."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


def test_many_people_sign_in_while_access_is_withdrawn(eager_threads: None) -> None:
    """Requests from several threads neither fail nor leave a withdrawn session behind."""
    manager = StudioBrowserSessionManager(ttl_seconds=LIFETIME, max_sessions_per_principal=320)
    leaving = Principal(principal_id="leaving", roles=frozenset({"viewer"}))
    staying = Principal(principal_id="staying", roles=frozenset({"viewer"}))
    for _ in range(300):  # keep the original load while leaving room for concurrent sign-ins
        manager.issue(staying)
    failures: list[BaseException] = []
    start = threading.Barrier(5)

    def requests(number: int) -> None:
        """Sign in, use the session and end it, or withdraw the access of one person."""
        try:
            start.wait()
            for _ in range(200):
                if number == 0:
                    token = manager.issue(leaving).bearer_token
                    assert manager.revoke_principal("leaving") >= 1
                    assert not manager.public_session(f"Bearer {token}")["authenticated"]
                else:
                    header = f"Bearer {manager.issue(staying).bearer_token}"
                    assert manager.authenticate_authorization_header(header).principal == staying
                    assert manager.revoke_authorization_header(header)
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=requests, args=(number,)) for number in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []
    assert manager.revoke_principal("staying") == 300


@pytest.mark.parametrize("header", [None, "", "Bearer ", "Basic YTpi", "token"])
def test_a_sign_out_without_a_session_token_ends_nothing(header: str | None) -> None:
    """Only a bearer token names a session, so every other header leaves the sessions alone."""
    manager = StudioBrowserSessionManager(ttl_seconds=LIFETIME)
    issue = manager.issue(Principal(principal_id="anna", roles=frozenset({"viewer"})))
    assert manager.revoke_authorization_header(header) is False
    assert manager.public_session(f"Bearer {issue.bearer_token}")["principal_id"] == "anna"
