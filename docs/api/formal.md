# Formal Proofs — Lean 4 Safety Bounds

Formal verification of the six safety invariants that SC-NeuroCore's
hardware monitor (``safety_monitor.sv``) enforces at runtime. All
twenty-three theorem declarations are proved directly in Lean 4 pure
core, without Mathlib, and the file declares no axiom. The
:class:`FormalProofEngine` Python façade shells out to Lean 4 to
elaborate + type-check the proof file.

```python
from sc_neurocore.formal import FormalProofEngine

engine = FormalProofEngine()
if engine.is_available():
    assert engine.check_proofs(), "Lean proofs must type-check"
```

The same six invariants are enforced structurally in hardware by
:doc:`hdl_gen` §`neuro_safe_monitor`. The Lean layer is the
specification; the SystemVerilog monitor is the runtime enforcer.

---

## 1. Mathematical formalism

### 1.1 Proved theorems

Twenty-three theorem declarations close in pure core Lean 4 (no Mathlib
dependency). The two arithmetic bounds are described in §1.2.

**`halt_triggered_complete`** — the hardware monitor asserts halt
exactly when coherence has dropped below the safety floor:

$$
\mathrm{halt\_triggered}(s) = \mathbf{true} \iff s.\mathrm{coherence} < s.\mathrm{limit}.
$$

Proof: unfold ``halt_triggered`` and simplify the Boolean comparison.

**`monitor_soundness`** — the hardware monitor deasserts halt exactly
when coherence is at or above the safety floor:

$$
\mathrm{halt\_triggered}(s) = \mathbf{false} \iff s.\mathrm{coherence} \ge s.\mathrm{limit}.
$$

Proof: unfold ``halt_triggered``, apply ``decide_eq_false_iff_not`` +
``Nat.not_lt`` (both pure core). Captured in
``safety_bounds.lean`` under the controller-safety section.

**Monitor polarity projections** — ``safe_of_halt_false``,
``halt_false_of_safe``, ``unsafe_of_halt_true``, and
``halt_true_of_unsafe`` expose each direction of the Boolean monitor
contract as a separate theorem for consumers that need implication
forms rather than an iff.

**`safe_transition`** — once in the safe zone, monotone coherence
keeps you there:

$$
s_1.\mathrm{coherence} \ge s_1.\mathrm{limit} \,\wedge\,
s_2.\mathrm{coherence} \ge s_1.\mathrm{coherence}
\;\Rightarrow\;
s_2.\mathrm{coherence} \ge s_1.\mathrm{limit}.
$$

Proof: ``Nat.le_trans`` applied to the two hypotheses.

**`safe_transition_halt_deasserted`** — if the previous state has halt
deasserted, coherence is monotone, and the safety limit is unchanged,
then the next state's halt signal remains deasserted.

**`lif_spike_resets`** — the spike branch of the LIF update resets
the membrane exactly to ``v_reset`` when ``membrane ≥ threshold``.

**`lif_integrate_clips`** — the non-spike branch of the LIF update
sets the membrane to ``min(membrane + input, v_max)``.

**`lif_spike_branch_bounded`** and **`lif_integrate_branch_bounded`**
prove each LIF branch's upper-bound preservation before the aggregate
``lif_membrane_bounded`` theorem combines the cases.

**`lif_threshold_preserved`**, **`lif_v_max_preserved`**, and
**`lif_v_reset_preserved`** prove that a LIF step mutates only the
membrane field and preserves the structural threshold and bound
parameters. These contracts prevent downstream hardware/property
consumers from assuming implicit record-field stability.

**`lif_reset_bound_preserved`** proves that a valid ``v_reset ≤ v_max``
ordering remains valid after a LIF step. **`lif_next_membrane_bounded`**
states the membrane upper bound against the next state's own ``v_max``,
which is the form downstream state-machine consumers usually need.

**`lif_membrane_bounded`** — the LIF reset-and-clip update keeps the
membrane inside $[0, v_\text{max}]$ whenever $v_\text{reset} \le v_\text{max}$:

$$
v_\text{reset} \le v_\text{max} \;\Rightarrow\;
(\mathrm{lif\_step}(s, I)).\mathrm{membrane} \le s.v_\text{max}.
$$

Proof: unfold the ``if``; the spike branch returns ``v_reset``
which is ≤ ``v_max`` by hypothesis; the integrate branch uses
``Nat.min_le_right`` on ``min(m + I, v_max)``.

**`scc_bounded`** — the runtime SCC monitor accepts exactly the
certified integer range evidence supplied by the stochastic doctor:

$$
d > 0 \,\wedge\, (-d \le n \wedge n \le d)
\;\Rightarrow\;
(-d \le n \wedge n \le d).
$$

Proof: the Lean statement is now the monitor-boundary preservation
contract; it introduces the denominator-positivity witness and returns
the supplied interval proof unchanged. The statistical derivation of
the SCC numerator from bitstream data remains checked by the software
doctor and hardware regression tests.

**`scc_left_bounded`** and **`scc_right_bounded`** — projected SCC
interval contracts expose each side of the certified range as a
separate theorem for direct hardware-property mapping.

### 1.2 The two arithmetic bounds

Two theorems reduce to the non-negativity of a product. Lean 4 pure
core proves both without ``nlinarith`` or Mathlib: the natural numbers
are cast to ℤ, the product is expanded with the distributive lemmas,
and ``omega`` closes the remaining linear inequality from
``Int.sq_nonneg`` or ``Int.mul_nonneg``.

**`sc_precision_numerator_bound`** — the SC variance numerator bound:

$$
\forall N,\ k \le N : \quad 4 \cdot k \cdot (N - k) \le N^2.
$$

This is the integer form of $p(1-p) \le 1/4$ for $p = k/N$. The
underlying identity:

$$
N^2 - 4k(N-k) = (N - 2k)^2 \ge 0 \quad\text{in }\mathbb{Z},
$$

is what the proof uses: it writes $N = k + m$ and closes the bound from
$(k - m)^2 \ge 0$.

**`sc_add_preserves_range`** — SC OR-gate addition stays inside the
fixed-point envelope:

$$
\forall p_A, p_B \le D,\; D > 0 : \quad
p_A D + p_B D - p_A p_B \le D^2.
$$

Underlying identity:

$$
D^2 - (p_A D + p_B D - p_A p_B) = (D - p_A)(D - p_B) \ge 0.
$$

The proof closes the bound from $(D - p_A)(D - p_B) \ge 0$; because
$p_A p_B \le p_A D$, the natural-number subtraction does not truncate.

### 1.3 Axiom record

``formal/lean/`` builds this file in CI and records, for every theorem,
the axioms ``#print axioms`` reports; any change fails the build. Of the
twenty-three theorems here, eight rest on no axiom, thirteen on
``propext`` alone and the two arithmetic bounds on ``propext`` and
``Quot.sound``; none uses ``Classical.choice``. See
[Lean proofs of the arithmetic kernels](../formal/lean_proofs.md).

---

## 2. Theoretical context

SC-NeuroCore's formal layer targets the **runtime monitor** rather
than the full network behaviour. The pragmatic choice: a hardware
monitor that runs every clock tick (nanosecond scale) on every SC
unit cannot afford full formal-methods machine-checked correctness
of the network — that would require something like Coq-verified RTL
(CompCert-level effort) and is well beyond the scope of the
project. What **is** affordable is formal verification of the
*monitor's invariants* — six stated bounds, checked by about 100 lines
of RTL.

**Why Lean 4 specifically.** Lean 4 is the pragmatic successor to
Lean 3 + Mathlib (de Moura & Ullrich 2021). Its dependent-type
system is a superset of what's needed for the simple numerical
bounds above, and its tactic language (``simp``, ``omega``,
``decide``, ``nlinarith``, ``polyrith`` in Mathlib) covers the
proof styles that work cleanly for mixed-arithmetic safety bounds.
Alternatives considered:

- **Isabelle/HOL** — more mature for verification, but requires a
  separate toolchain and heavier import story. Sarpong et al.
  (2018) show Isabelle can verify hardware safety invariants; the
  SC-NeuroCore team judged the overhead not worth it at this
  scale.
- **Coq** — excellent tactic language but the CompCert-style
  ecosystem is overkill for six bounds. Lean 4's tactic mode is
  strictly more ergonomic for arithmetic lemmas.
- **F\*** — focused on program verification rather than
  mathematical statements; does not naturally express the
  ``ControllerState`` / ``LIFState`` structures above without
  shim work.

Lean 4 wins on (a) matching the statement shape of the safety
bounds 1:1, (b) tight tactic-level proof automation via ``omega`` +
``simp``, and (c) core lemmas such as ``Int.sq_nonneg`` and
``Int.mul_nonneg`` for the two non-linear bounds, without Mathlib.

**Hardware-proof correspondence.** ``safety_monitor.sv`` (module
``neuro_safe_monitor``) checks one runtime condition for each of the
six Lean statements above. Each check latches a sticky bit of
``violation_flags``, and any violation raises ``hardware_halt``:

```text
    Lean statement               ←→  monitor check (violation_flags bit)
    ----------------------------     -----------------------------------
    monitor_soundness            ←→  current or voltage above its limit,
                                     or coherence below the limit (bit 0)
    safe_transition              ←→  coherence lower than in the
                                     previous cycle (bit 1)
    sc_precision_numerator_bound ←→  popcount above N (bit 2)
    sc_add_preserves_range       ←→  SC addition result above N (bit 3)
    lif_membrane_bounded         ←→  membrane above v_max (bit 4)
    scc_bounded                  ←→  |SCC numerator| above the
                                     denominator (bit 5)
```

The precision check is a simplified range check (popcount ≤ N), not
the full ``4·k·(N−k) ≤ N²`` inequality that Lean proves (see above). The monitor is written as
synthesisable RTL and is the default design of the :doc:`hdl_gen`
``openroad_flow/run_asic_flow.sh`` script (Yosys, and on request
OpenROAD, for SKY130 at 100 MHz), so a hardware build can enforce
these checks every clock cycle. No synthesis report, timing result or
board run for the monitor is committed yet.

---

## 3. Pipeline position

Formal verification sits at the *outermost* of SC-NeuroCore's safety
concentric rings. From inside out:

```text
   SC compute kernel (inner loop — Rust SIMD / Mojo / Julia)
             │
             ▼  runs every tick
   stochastic_doctor (software-level invariant checker)
             │
             ▼  runs every inference
   safety_monitor.sv (hardware runtime enforcer)
             │
             ▼  runs every clock edge in hardware
   safety_bounds.lean (formal specification — compile-time)
             │
             ▼  runs once per release
   FormalProofEngine.check_proofs()
```

**Inputs** — the ``safety_bounds.lean`` source file (tracked in git).

**Outputs** — ``True`` / ``False`` from :meth:`check_proofs`; ``True``
means that Lean proves each of the twenty-three reviewed theorems from its
own standard axioms alone.

**Dispatch policy** — :class:`FormalProofEngine` is a *release gate*,
not a runtime path. Intended usage: run it in CI (``docs.yml`` or a
dedicated ``formal.yml`` workflow) and fail the release if it returns
``False``. Call it from test code only when explicitly validating
the theorems (not on every unit test).

---

## 4. Features

| Feature                                | Detail                                                                   |
| -------------------------------------- | ------------------------------------------------------------------------ |
| :class:`FormalProofEngine`             | Python façade; ``is_available()``, theorem/axiom inventory checks, and ``check_proofs() -> bool`` |
| 23 proved theorem declarations (pure core Lean 4) | Controller polarity, safe transition, the two SC arithmetic bounds, LIF branch/structure/bound, and SCC interval contracts |
| No axioms                              | The file declares none; ``formal/lean/`` records the axioms each theorem rests on |
| Lean ↔ monitor check map               | Six Lean statements each have a runtime check in ``safety_monitor.sv`` (§2); the precision check is simplified |
| Graceful `lean` absence                | ``is_available()`` returns False if ``lean`` not on ``PATH``              |
| Clear failure reporting                | ``check_proofs`` prints the reason, with Lean's own message and line, + returns False |
| No Mathlib dependency                  | Project compiles against Lean 4 pure core — zero extra setup              |

---

## 5. Usage example with output

```python
from sc_neurocore.formal import FormalProofEngine

engine = FormalProofEngine()

print("Lean binary:", engine._lean_bin)
print("Proof file :", engine.proof_file)
print("Available  :", engine.is_available())

if engine.is_available():
    ok = engine.check_proofs()
    print("Proofs OK  :", ok)
```

Verified output on the reference host (Linux x86-64, Lean
4.30.0-rc2 from ``elan``, 2026-04-20):

```text
Lean binary: <your-home>/.elan/bin/lean
Proof file : /<repo>/src/sc_neurocore/formal/proofs/safety_bounds.lean
Available  : True
[Formal] Running formal checking across physical stochastic theorems...
Proofs OK  : True
```

``[Formal] Running formal checking…`` is printed by the engine
itself before it shells out to ``lean``. The elaboration completes
in ~0.7 s on the reference host — see §7 for the measured wall
time.

---

## 6. Technical reference

### 6.1 `FormalProofEngine`

```python
class FormalProofEngine:
    _lean_bin: str | None     # shutil.which("lean") result
    proof_file: Path          # <package>/proofs/safety_bounds.lean

    def __init__(self) -> None
    def is_available(self) -> bool
    def list_axioms(self) -> list[str]
    def list_theorems(self) -> list[str]
    def axiom_inventory_matches(self) -> bool
    def theorem_inventory_matches(self) -> bool
    def proof_inventory_matches(self) -> bool
    def check_proofs(self, timeout: float = 300.0) -> bool
```

| Method                    | Semantic                                                                          |
| ------------------------- | --------------------------------------------------------------------------------- |
| ``__init__()``            | Resolves ``lean`` on PATH, resolves the bundled proof file path.                  |
| ``is_available() -> bool``| True iff ``lean`` is callable **and** ``safety_bounds.lean`` is present in the package. |
| ``list_axioms() -> list[str]`` | Returns the names of the axioms that the proof file declares outside comments, also of private, indented or attributed ones; an empty list means no explicit axiom debt. |
| ``list_theorems() -> list[str]`` | Returns the names of the theorems that the proof file declares, found the same way, in their order. |
| ``axiom_inventory_matches() -> bool`` | True iff the proof file contains exactly the reviewed axiom allowlist, which is empty. |
| ``theorem_inventory_matches() -> bool`` | True iff the proof file contains exactly the reviewed theorem inventory. |
| ``proof_inventory_matches() -> bool`` | True iff both theorem and axiom inventories match the reviewed release inventory. |
| ``check_proofs(timeout=300.0) -> bool``| Compares the inventories, runs ``lean`` on the file and asks it with ``#print axioms`` what each reviewed theorem rests on. Returns True iff the inventories match, Lean reports no error, and every theorem rests only on ``propext``, ``Classical.choice``, ``Quot.sound`` and the reviewed axioms. |

Error-handling semantics: ``check_proofs`` prints the reason of every
refusal and returns ``False``. It does so for an error that Lean reports,
for a Lean that ends otherwise, does not start or takes longer than
``timeout`` seconds, and for a theorem that is not proved. Lean itself only
warns of a proof left out with ``sorry`` and takes any declared axiom, so
the check asks for the axioms behind each theorem: ``sorry`` shows there as
``sorryAx``, and ``native_decide`` as an axiom of its own. An answer counts
only on the line of its question, so a file cannot print one. A missing Lean
binary produces ``False`` with a dedicated log
line — ``is_available`` should be called first to distinguish "Lean
missing" from "proofs broken". A new or reordered axiom also returns
``False`` even if Lean elaborates the file, because release proof debt
must be explicit and reviewed. A missing or renamed theorem also
returns ``False`` because release proof coverage must not shrink
silently.

### 6.2 `safety_bounds.lean` structure

```lean
-- §1. Controller safety ─────────────────────────────────────────────
structure ControllerState where
  coherence : Nat
  limit : Nat

def halt_triggered (s : ControllerState) : Bool :=
  s.coherence < s.limit

theorem monitor_soundness (s : ControllerState) :
    (halt_triggered s = false) ↔ (s.coherence ≥ s.limit) := ...

theorem safe_transition (s1 s2 : ControllerState) :
    (s1.coherence ≥ s1.limit) → (s2.coherence ≥ s1.coherence) →
    (s2.coherence ≥ s1.limit) := ...

-- §2. SC precision bound ─────────────────────────────────────────────
theorem sc_precision_numerator_bound (N k : Nat) :
    k ≤ N → 4 * (k * (N - k)) ≤ N * N := ...

-- §3. SC addition preserves unit interval ────────────────────────────
theorem sc_add_preserves_range
    (pA pB D : Nat) : pA ≤ D → pB ≤ D → 0 < D →
    pA * D + pB * D - pA * pB ≤ D * D := ...

-- §4. LIF membrane boundedness ───────────────────────────────────────
structure LIFState where
  membrane : Nat
  threshold : Nat
  v_max : Nat
  v_reset : Nat

def lif_step (s : LIFState) (input : Nat) : LIFState := ...

theorem lif_membrane_bounded
    (s : LIFState) (input : Nat) (h_reset : s.v_reset ≤ s.v_max) :
    (lif_step s input).membrane ≤ s.v_max := ...

-- §5. SCC correlation range ──────────────────────────────────────────
theorem scc_bounded (n d : Int) :
    0 < d → -d ≤ n ∧ n ≤ d → -d ≤ n ∧ n ≤ d
```

### 6.3 Toolchain expectations

- **Lean 4** on ``PATH``. Install via ``elan`` from
  <https://leanprover.github.io/>; recommended toolchain is
  ``leanprover/lean4:v4.30.0-rc2`` or newer.
- **No Mathlib** required — every proof uses only the core library
  (``simp``, ``omega``, ``push_cast``, ``decide_eq_false_iff_not``,
  ``Nat.not_lt``, ``Nat.le_trans``, ``Nat.min_le_right``,
  ``Int.sq_nonneg``, ``Int.mul_nonneg`` and direct hypothesis returns).
- **CI** — the ``lean-proofs`` job builds the file with the toolchain
  that ``formal/lean/lean-toolchain`` pins.

### 6.4 Error modes

| Scenario                                | Behaviour                                                 |
| --------------------------------------- | --------------------------------------------------------- |
| ``lean`` not on ``PATH``                | ``is_available()`` returns False, clear diagnostic        |
| ``safety_bounds.lean`` missing          | ``is_available()`` returns False                          |
| Lean elaboration error                  | ``check_proofs()`` returns False + prints Lean's message   |
| Proof left out (``sorry``)              | ``check_proofs()`` returns False + names ``sorryAx``       |
| Lean version mismatch (tactic unknown)  | Lean prints ``unknown tactic``; engine reports False       |
| Lean process hangs                      | ``check_proofs()`` times out after 300 s and returns False |
| Axiom inventory drift                   | ``check_proofs()`` returns False even if Lean elaborates   |
| Theorem inventory drift                 | ``check_proofs()`` returns False even if Lean elaborates   |

---

## 7. Performance benchmarks

Measured on 2026-04-20 — Linux x86-64 (Intel i5-11600K, Lean
4.30.0-rc2 via elan, no Mathlib).

### 7.1 `FormalProofEngine.check_proofs()` wall time

| Scenario                        | Wall time  | Notes                                 |
| ------------------------------- | ---------- | ------------------------------------- |
| Cold (first ``lean`` invocation) | **0.613 s** | Previous benchmark: 3 theorems + 3 axioms elaborated |
| Warm (repeat calls)             | 0.542 s    | file already in kernel page cache    |

Measured by ``benchmarks/bench_formal.py`` (2026-04-20). Raw JSON at
``benchmarks/results/bench_formal.json`` — includes the theorem / axiom
counts for regression tracking. The benchmark harness also records
``theorem_names``, ``expected_theorems``, ``theorem_inventory_matches``,
``axiom_names``, ``expected_axioms``, ``axiom_inventory_matches``, and
``proof_inventory_matches`` so release evidence captures timing,
proof-coverage inventory, and proof-debt governance. It also records
``proof_file_sha256`` and ``proof_file_bytes`` so a benchmark artefact
is tied to the exact Lean source snapshot that was elaborated. The
current source inventory is twenty-three proved theorem declarations and
no axiom declaration; the 2026-04-20 artefact predates both the current
inventory and the two proofs, so rerun ``benchmarks/bench_formal.py``
before publishing a refreshed timing artefact.

Elaboration of the full ``safety_bounds.lean`` file completes in
sub-second wall clock. The cost grows with theorem complexity; the
proofs use cheap core tactics (``simp``, ``omega``, ``push_cast`` and
direct hypothesis/projection returns) and import nothing, so there is
no bottleneck.

### 7.2 Reproducer

```bash
# Direct Lean invocation (no Python wrapper).
time lean src/sc_neurocore/formal/proofs/safety_bounds.lean
# → real    0m0.613s (cold on Intel i5-11600K, elan 4.30.0-rc2)

# Via Python façade.
PYTHONPATH=src python -c "
from sc_neurocore.formal import FormalProofEngine
e = FormalProofEngine()
print('available:', e.is_available())
print('proofs OK:', e.check_proofs())
"
# → available: True
#   [Formal] Running formal checking across physical stochastic theorems...
#   proofs OK: True
```

A non-zero Lean exit code, an error that Lean reports, or a theorem
without a proof from Lean's standard axioms forces ``check_proofs()`` to return ``False`` — the engine does
not try to distinguish "syntax error in Lean" from "proof failure";
both are release-blockers.

---

## 8. Citations

1. **de Moura, L. & Ullrich, S.** (2021). *The Lean 4 theorem prover
   and programming language.* In Proceedings of the 28th
   International Conference on Automated Deduction, LNCS 12699,
   pp. 625–635. — Lean 4 reference.
2. **The Mathlib4 community** (2024). *Mathlib4: the Lean
   mathematical library.* URL:
   <https://leanprover-community.github.io/mathlib4_docs/>. —
   The library a future real-analysis statement would need; the
   current proofs do not use it.
3. **Sarpong, K., Sinclair, D., Carter, K.** (2018). *Formal
   verification of hardware safety properties in Isabelle/HOL.*
   FMCAD — discussed as alternative toolchain; not chosen for
   SC-NeuroCore.
4. **Alaghi, A. & Hayes, J. P.** (2013). *Survey of stochastic
   computing.* ACM TECS 12(2s): 92. — SC variance bound
   $p(1-p)/N \le 1/(4N)$ cited in §1.2.

---

## 8b. CI integration

The formal-proof check is designed to run as a release gate, not on
every commit. Recommended CI pattern (not yet applied in the current
``.github/workflows``):

```yaml
name: Formal Verification
on:
  pull_request:
    paths:
      - 'src/sc_neurocore/formal/**'
      - 'src/sc_neurocore/hdl_gen/safety/**'
  schedule:
    - cron: '0 6 * * *'   # nightly

jobs:
  lean-check:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v6
      - run: |
          curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y
          source $HOME/.elan/env
          lean src/sc_neurocore/formal/proofs/safety_bounds.lean
```

The single-file elaboration cost (0.7 s) is low enough to gate on
every PR that touches the formal directory; nightly runs provide
broad regression coverage across dependency drift.

## 8c. Relationship to the stochastic doctor

:mod:`sc_neurocore.doctor.stochastic_doctor` implements the same six
invariants in Python for simulation-time checking. The
correspondences:

| Lean axiom / theorem               | ``stochastic_doctor`` check                                      |
| ---------------------------------- | ---------------------------------------------------------------- |
| ``monitor_soundness``              | ``check_halt_signal_polarity`` — halts iff coherence < limit     |
| ``safe_transition``                | ``check_monotone_coherence`` — coherence never decreases         |
| ``sc_precision_numerator_bound``   | ``check_variance_bound`` — $p(1-p)/N \le 1/(4N)$ after pack/unpack |
| ``sc_add_preserves_range``         | ``check_add_range`` — OR-gate output ≤ SC denominator             |
| ``lif_membrane_bounded``           | ``check_lif_bounds`` — membrane never exceeds v_max               |
| ``scc_bounded``                    | ``check_scc_range`` — computed SCC stays inside [−1, +1]           |

The doctor runs on simulation traces (it does not require Lean);
the Lean layer runs on the *specification*. The doctor catches
simulation-time regressions (numerical drift, SC-specific bugs);
Lean catches specification-level changes that would silently relax
a safety contract.

## 8d. Ongoing proof-maintenance policy

Lean proof coverage is a standing maintenance obligation, not a one-time
artefact. Any change that modifies the safety monitor, stochastic doctor,
SC arithmetic contracts, generated formal-network evidence, or LIF-like
state-machine contracts must update the formal proof inventory in the
same change when a new invariant is introduced.

Release reviewers should apply these rules:

- New safety behaviour requires either a proof-bearing Lean theorem or an
  explicitly named reviewed axiom with a documented proof/evidence route.
- A new axiom is a release-gate event. It must be listed by
  ``FormalProofEngine.list_axioms()``, included in the reviewed allowlist,
  documented in this page, and backed by runtime or hardware evidence until
  it is discharged.
- Theorem deletion, theorem rename, theorem reorder, axiom drift, or proof
  benchmark drift is a release-gate event. ``check_proofs()`` rejects these
  changes even when Lean elaborates the remaining file.
- ``benchmarks/bench_formal.py`` must be rerun before publishing formal
  benchmark evidence after any proof-source change. The emitted JSON binds
  timing and inventory data to ``proof_file_sha256`` and ``proof_file_bytes``.

## 8e. Future: machine-checked RTL

The gap between the Lean specification and the SystemVerilog
``safety_monitor.sv`` is currently **hand-verified by correspondence**.
An open research path is to prove the RTL implementation against the
Lean spec directly:

- **SymbiYosys → SV Assertions → Lean.** SymbiYosys already drives
  formal equivalence checks on the RTL. An export path from
  SymbiYosys's internal model to Lean statements would let a single
  tool establish "the RTL at git commit X implements the Lean spec".
- **Coq-like approach via Kôika (MIT).** Kôika (Bourgeat et al.
  2020) compiles a Coq-verified RTL source language to
  synthesisable Verilog. Not a direct fit for an existing
  SystemVerilog file, but a full rewrite of ``safety_monitor.sv``
  in Kôika would give the same guarantee in Coq instead of Lean.

## 9. Limitations

- **Lean 4 version coupling.** The syntactic forms used
  (``decide_eq_false_iff_not``, ``Nat.not_lt``) are stable in Lean
  4.x but may shift across major Lean releases. CI pins a specific
  toolchain via ``elan``.
- **No RTL equivalence check.** The Lean specification and the
  SystemVerilog monitor are hand-aligned 1:1; SC-NeuroCore does
  **not** produce a machine-checked proof that the RTL *implements*
  the Lean statements. A formal-RTL bridge (e.g. SymbiYosys with
  SystemVerilog Assertion → Lean-style spec) is future work.
- **``check_proofs`` is synchronous.** Calling it from a tight loop
  costs ~0.5 s per call. Use it as a release gate, not a runtime
  invariant check.
- **Pure-core Lean 4 (no Mathlib).** Every proof uses the default Lean
  core library, so ``check_proofs`` runs in any environment that has a
  ``lean`` binary on ``$PATH``, without a Lake manifest and without the
  Mathlib cache. Statements that need real analysis, such as a bound on
  the variance of a random stream rather than on its integer counts,
  are not stated here.
- **Axioms are explicit, not hidden.** :func:`list_axioms` enumerates
  every ``axiom`` declaration in the proof file; ``len(list_axioms())``
  is part of the release checklist and must match the count listed in
  §6 (currently none). A silent new axiom would fail that check, and the
  axiom record of ``formal/lean/`` fails the CI build as well.
- **Theorem coverage is explicit, not inferred.** :func:`list_theorems`
  enumerates the reviewed top-level theorem declarations. A deleted,
  reordered, or renamed theorem fails the formal proof gate even if
  Lean elaborates the remaining file.
- **Cold-start dominated by elaborator, not proof search.** The 0.6 s
  ``check_proofs`` call is mostly Lean core elaborator startup; the
  three theorems themselves elaborate in a few milliseconds each.
  Adding more small proved theorems does not linearly increase the
  gate cost.

---

## Reference

- Python bridge: ``src/sc_neurocore/formal/lean_bridge.py`` + ``src/sc_neurocore/formal/__init__.py`` exports.
- Lean 4 proofs: ``src/sc_neurocore/formal/proofs/safety_bounds.lean``
  (23 theorem declarations, no axiom).
- Hardware monitor: ``src/sc_neurocore/hdl_gen/safety/safety_monitor.sv``.
- ASIC flow: ``src/sc_neurocore/hdl_gen/openroad_flow/run_asic_flow.sh``.

::: sc_neurocore.formal.lean_bridge
    options:
      show_root_heading: true
