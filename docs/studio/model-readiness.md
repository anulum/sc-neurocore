<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->

# Model Readiness Labels

A model's panel shows two kinds of tier, and they answer different questions.

- **Declared tiers.** These are the science tiers (S0 to S5) and silicon tiers
  (H0 to H5) that follow from the flags in the model's descriptor. They show
  what the descriptor claims.
- **Verified tiers.** These are shown as, for example, `verified S3 / H0`.
  They count only facets backed by facet receipts that are still fresh, meaning
  their subjects still match the repository. The receipts are read for the
  profile Studio compiles. Verified tiers show what has actually been executed
  and still holds.

The catalogue query endpoint, `GET /api/models/query`, filters on these verified
tiers through `min_verified_science` and `min_verified_silicon`. Each accepts a
decimal integer from zero to five; zero leaves that axis unfiltered. Unicode
decimal digits and leading zeroes are supported. Signs, spaces, fractions,
nondecimal numeric characters and values above five receive HTTP 422 with an
authored explanation in `detail.reason`. Long digit strings follow the same
contract without exposing integer-conversion errors.

## When a model is called perfect

A model is **perfect** when it reaches S5 and the terminal silicon tier that
its deployability class declares.

Studio shows the green `perfect` label only when the *verified* tiers meet
that rule. The model detail carries this as `readiness.is_perfect_verified`.

When only the descriptor's flags meet the rule, the panel shows a muted
`declared perfect · unverified` label instead. The model detail carries this as
`readiness.is_perfect`.

At the time of writing, 49 catalogue models are declared perfect and none is
verified perfect.

## Verified readiness in an installation

In a checkout, a model detail re-derives its verified tiers from current inputs:
a facet receipt counts only while every subject it recorded still has the
digest it had. One catalogue build, model-detail request or readiness-seal
operation shares a parsed receipt inventory across its verifications. Each
model still receives its own profile selection, seal and subject-digest checks;
the parsed inventory is discarded after the operation. The catalogue list is
cached after its first build, while later model-detail requests read fresh
receipt inputs. A malformed receipt remains an explicit metadata error.

Some of those subjects, such as the validator tests and benchmark scripts, are not
part of an installed distribution, so an installation cannot repeat the check.
Before this was addressed, an installed Studio found those subjects missing
and showed receipt-bound tiers as lost: Lapicque as S3 instead of S5, four
models as not enrolled on silicon instead of H1.

An installation therefore serves the verification **sealed** in the checkout
the distribution was built from (`sc_neurocore/studio/verified_readiness.json`,
written by `tools/studio_readiness_seal.py --write`). Both the release and PyPI
workflows run `python tools/studio_readiness_seal.py --check` before building
the Python distribution. A missing seal or a mismatch with the current
checkout stops packaging. If a compiler change invalidates a co-simulation
receipt, rerun the affected checks and review the new evidence before
regenerating the seal. The distribution tests compare every model's verified
tiers with the checkout for both a direct wheel and a wheel built from the
source distribution.

The verified block names its `source`: `receipts` when re-derived now,
`sealed` when read from the seal, and `unsealed` when the seal holds no record,
in which case nothing is shown as verified and `unsealed_reason` says why. The
model panel shows "(sealed at build)" beside sealed tiers.

## Co-simulation results

The co-simulation panel compares the generated RTL with the generated
bit-true C kernel. It does not compare the RTL with the model. An agreement is
therefore shown as `RTL = bit-true C kernel`, with the requested and stress
cycles it covers. Its tooltip states:

- the boundary that was compared;
- what the run does not cover;
- that the agreement is neither the model's scientific fidelity nor a proof.

The [hardware numeric contract](numeric-contract.md) describes the stress
schedule and the fixed-point contract that both sides share.

## Not established by Studio

The Studio report covers only the simulated traces. Its scope excludes

- timing closure, place and route, and behaviour on a board or in silicon,
- equivalence for unbounded runs or for stimuli that were not simulated,
- integrators other than Euler and discrete maps.

For Poisson, the only observed signal is the event bit. The seeded LFSR16
advances even on a silent cycle. The stress run resets it before replaying
the selected input. The Escape Rate profile uses exponential Euler, which
the standalone kernel supports outside this menu.
