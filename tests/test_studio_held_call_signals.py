# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signals sent while the kernel holds a call

"""A signal sent for a held system call is handled before the call goes on."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from tests.studio_seccomp_support import SECCOMP_AVAILABLE, run_child


@pytest.mark.skipif(not SECCOMP_AVAILABLE, reason="held system calls need Linux x86_64")
def test_a_signal_for_a_held_call_is_handled_before_the_call_goes_on(tmp_path: Path) -> None:
    """The notifier takes each signal itself, and no other thread of the child does.

    The child blocks the signal in its main thread, as the purge tests do. The
    notifier sends it while the kernel holds ``mkdir``. A thread that ended the
    child and took the signal instead would run the handler whenever it is
    scheduled, so the handler would miss some of the directories.
    """
    result = run_child(
        dedent(
            """
            import os, signal, sys
            from pathlib import Path
            from tests.studio_syscall_support import finish, hold_system_calls

            root, handled, late = Path(sys.argv[1]), [], []

            def note(number, frame):
                handled.append(number)

            def decide(call):
                os.kill(os.getpid(), signal.SIGUSR1)
                return None

            signal.signal(signal.SIGUSR1, note)
            hold_system_calls(['mkdir'], decide)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            for index in range(400):
                os.mkdir(root / str(index))
                if len(handled) != index + 1:
                    late.append(index)
            finish({'handled': len(handled), 'late': late})
            """
        ),
        arguments=(str(tmp_path),),
    )
    assert result == {"handled": 400, "late": []}
