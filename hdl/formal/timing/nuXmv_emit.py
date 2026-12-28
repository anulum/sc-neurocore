# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — nuXmv emitter for timing properties

"""Bounded timing properties as input of the model checker nuXmv."""

from __future__ import annotations

from .sby_orchestrator import TimingProperty


def emit_nuxmv_module(prop: TimingProperty) -> str:
    """Emit a nuXmv transition model for a bounded timing property."""
    bound = prop.bound_cycles
    return f"""-- SC-NeuroCore timing property: {prop.name}
-- Kind: {prop.kind}
MODULE main
VAR
  {prop.reset_n} : boolean;
  {prop.trigger} : boolean;
  {prop.response} : boolean;
  active : boolean;
  age : 0..{bound};
  violation : boolean;
ASSIGN
  init(active) := FALSE;
  init(age) := 0;
  init(violation) := FALSE;
  next(active) := case
    !next({prop.reset_n}) : FALSE;
    violation : active;
    active & next({prop.response}) : FALSE;
    !active & next({prop.trigger}) & !next({prop.response}) : TRUE;
    TRUE : active;
  esac;
  next(age) := case
    !next({prop.reset_n}) : 0;
    violation : age;
    active & next({prop.response}) : 0;
    !active & next({prop.trigger}) : 0;
    active & age < {bound} : age + 1;
    TRUE : age;
  esac;
  next(violation) := case
    !next({prop.reset_n}) : FALSE;
    violation : TRUE;
    active & !next({prop.response}) & age >= {bound} : TRUE;
    TRUE : FALSE;
  esac;
INVARSPEC !violation
"""
