<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Release notes 4.3.0 -->

# SC-NeuroCore 4.3.0

These notes are the GitHub Release text for `v4.3.0`. The complete list of changes is the `[4.3.0]` section
of [CHANGELOG.md](https://github.com/anulum/sc-neurocore/blob/main/CHANGELOG.md).

## Highlights

- **Coverage that can only rise.**
  - A coverage exclusion ratchet (`tools/coverage_exclusion_ratchet.py`) runs in the CI test job against a
    trusted base. It fails when a change excludes code the base did not: a new inventory entry, a new pragma or
    pattern match, an added line in an omitted file, or a widened omit glob. Removing an exclusion always passes.
  - The coverage union of the main workflow runs on every run that is not cancelled, so a failed shard can no
    longer hide it. Its 100 % gate reads an owner-approved register of platform exceptions. The register holds
    one line, which runs only on a physical GPU adapter, and binds it to recorded evidence.
  - The Studio frontend's per-file coverage floors are read from the accepted Git history. A change cannot lower
    a floor, and every file below 100 % is classified with its reason.
  - The neuron model files that reach 100 % are measured and held there. The single omission of every model file
    is replaced by the files that a full run measured below 100 %, named one by one.
- **Spike codecs with matching Python and Rust paths.**
  - The ISI raster, AER, streaming, inter-channel delta, predictive, waveform (WFC2) and event and band-power
    codecs read and write the same packets in Python and in the Rust engine. Both sides validate geometry and
    framing before decoding.
  - `sc-neurocore codec` discovers and inspects codecs, encodes NPY, PCM16 WAV or event CSV, verifies packet
    files and decodes to NumPy. The wheel test job qualifies all 18 catalogue variants with the base wheel alone
    and with the engine.
  - Network monitors export spikes through a verified lossless raster codec.
- **More of the compiler under evidence.**
  - Compiler evidence packets cover typed `sc.word` operations and register transactions, `sc.scale`,
    `sc.offset`, `sc.div_const` and `sc.reduce`, packed and temporal bit observations, constant-operand Kuramoto
    and softmax attention graphs, `sc.graph_forward` and composed `sc.dense_forward` graphs. Each is checked
    against an independent reference in Icarus co-simulation and bounded equivalence.
  - `resource-check` gates FPGA builds on real ECP5 or Zynq routes as well as iCE40. It exits with status 1 on a
    violation and 2 when the result is undetermined.
  - The compiler emits clocked circular CORDIC units for sine, cosine, arctangent and two-argument arctangent,
    with a fixed latency, ready/valid handshakes and a signed fixed-point error bound.
  - A `Dense` layer given a 2-D weight matrix emits `sc_dense_matrix_layer`, so each neuron has its own weight
    row and encoders. A 1-D weight vector still emits `sc_dense_layer_core` byte for byte as before.
- **One step per model name.**
  - Nine engine models now take the Python model's step, and new tests compare the engine with Python step by
    step: ArcaneNeuron, AstrocyteModel (the Li-Rinzel reference), NonlinearLIFNeuron, ParametricLIFNeuron,
    SCThreeStatePhantomBurster, SelfReferentialNeuron, SFANeuron, ShermanRinzelKeizerNeuron and SpiNNakerLIFNeuron.
  - TraubMilesNeuron takes the analytic limits at its removable singularities in every lane.
  - `sc_neurocore.neurons` hands out the Rust class only for the 17 models whose Rust constructor takes every
    Python field and whose output matches the Python class step for step.
- **An event-driven SHD core for the XC7Z020.** `hdl/shd_event/` holds an integer speech-recognition core with
  per-layer time wheels, an AXI4-Lite wrapper with an integrity-checked weight and delay loader, formal proofs of
  its admission invariants and bit-exact co-simulation in Icarus Verilog and Verilator. Out-of-context Vivado
  2025.2 implementation at 100 MHz uses 12,605 LUTs, 14,075 flip-flops and no DSP. Timing is not closed: the setup
  slack is −4.901 ns, about 67 MHz estimated from it, and hold is not closed out of context.
- **Behaviour cases for 27 catalogue models.** 27 of the 185 catalogue models now state `[[behaviour]]` cases,
  up from 19 at 4.2.0. Each new case records which sign variants of its model's equations it breaks.

## Behaviour changes

These change results or refuse input that 4.2.0 accepted. In each case the earlier behaviour was a defect.

- **Engine models that took another step.** NonlinearLIFNeuron, SFANeuron, ShermanRinzelKeizerNeuron,
  SpiNNakerLIFNeuron and SCThreeStatePhantomBurster integrated by Euler steps where the Python model takes a
  fourth-order Runge-Kutta step or the exact flow. ParametricLIFNeuron returned the spike of the potential before
  the update, one step late. SelfReferentialNeuron divided its firing rate by the window from the first step.
  ArcaneNeuron ordered its compartments differently. AstrocyteModel used the SERCA half-activation as the ER leak
  and drove calcium instead of IP3. Each now matches the Python model.
- **Last-bit changes in Python models.** ArcaneNeuron sums its predictor norm and novelty mean in a fixed order,
  independent of the host's BLAS. KLIFNeuron, SuperSpikeNeuron, LiquidTimeConstantNeuron and HuberBraunNeuron
  evaluate `exp` and `tanh` through Python's C math library, as the engine does; values can move by 1 ULP.
  SCClippedLogisticBurstingMapNeuron steps a `float32` drive in `float64`, as its other backends do.
- **`sc_neurocore.neurons` resolves 116 names to their Python class.** The facade handed callers the Rust class
  for every name the engine exposes, although many reject the Python keyword arguments or compute another
  recurrence. The Rust classes stay importable from `sc_neurocore_engine`.
- **Input validation in neuron models.** Neuron models across the catalogue, among them the five
  neuromorphic-chip integer models, the eight AI-optimised models and GIFPopulationNeuron, refuse booleans, non-real, non-finite and
  out-of-domain inputs, parameters and state with `TypeError` or `ValueError`. A refused or overflowing step leaves
  the state unchanged. Before, several returned 0 or propagated NaN.
- **Seeds.** HuberBraunNeuron and StochasticIFNeuron take an explicit `seed` and own their generator. GLMNeuron,
  QuantumInspiredLIFNeuron, SCStochasticRateAdaptationNeuron, StochasticLIFNeuron, HuberBraunNeuron and
  StochasticIFNeuron refuse a seed above their declared `SEED_DOMAIN`.
- **TraubMilesNeuron** takes the analytic limits at its three removable rate singularities, where it returned
  6.25, 4 and 2 times the limit.
- **`ExactLIFSolver.next_spike_time`** returns the finite spike time where its ratio underflowed, and refuses a
  steady state that is not finite. The exact-current LIF profile is v2; `from_json` refuses the published v1.
- **Formal equivalence (`nas.equiv`).** `check_equivalence(run=False)` no longer reports `passed=True`, and a run
  now reaches SymbiYosys. `EquivResult` has a required `status` field.
- **FPGA energy estimators** compare block RAM in like units; the folded estimator had accepted designs 8 times
  too large. `estimate()` refuses an unknown `neuron_type`, invalid sizes and a clock that is not finite and
  positive.
- **Synapse precision tuning.** `auto_tune_synapse_precisions` raises `ValueError` when no plan meets the bound.
  Its default target changed from 0.1 % to 6 %, the FPGA preset included.
- **Dense layer emission.** A `Dense` layer emitted on `sc_dense_layer_core` refuses `input_seed_base` and
  `weight_seed_base`, which that core cannot honour.
- **Quantum-annealing bridge.** Booleans and strings are refused wherever a real number is expected. NumPy
  scalars and `Fraction` are accepted.
- **Event-driven simulation** sums all inputs queued for one target at one timestamp before threshold and
  refractory decisions, so simultaneous excitation and inhibition no longer depend on heap order.
- **Implicit integrators.** Implicit Euler and the trapezoidal rule solve by damped Newton steps and raise
  `FloatingPointError` on a singular system or no convergence. Adaptive Dormand-Prince steps refuse non-finite
  state.
- **Learning.** Trace-conditioned STDP applies its learning rate once. CPU analogue learning advances a
  per-layer counter in deterministic mode. ELIGENT weights scale with the reward instead of locking at 1.0.
  Seeded trajectories of these rules change.
- **Backend dispatch.** The polyglot dispatch order reads a table that ships in the package and is written from
  current benchmark records only. No record qualifies today, so every kernel dispatches by its static order until
  it is measured again. Installed packages already used the static order.
- **Streaming inference server (`sc-neurocore serve`).** It requires a token on a non-loopback bind, bounds the
  request body (1 MiB by default), refuses cross-origin mutating requests and answers faults without exception
  text.
- **A panic in the engine** no longer ends the Python process. The wheels' release profile unwinds, so a panic
  reaches Python as `PanicException`. Integer overflow still wraps in release builds.

## Changes that can need an edit in calling code

4.3.0 is a minor release, and these changes can still need an edit in code written against 4.2.0:

- **`FPGATarget(total_bram_kb=...)` raises `TypeError`.** The field is `total_bram_kbits`.
  `FPGATarget.total_bram_kb` is now a read-only property in kilobytes, one eighth of the old value. The
  power and thermal JSON is `sc-neurocore.fpga.power-thermal.v2`; a v1 reader must not take its
  `total_bram_kb` as kilobits.
- **`nas.equiv`.** Code that builds `EquivResult` passes `status`. `check_equivalence` takes `data_width`,
  `fraction`, `timeout_s`, `dut_dir` and `ref_dir` as keywords only. Code that read `passed=True` from a check
  without `run=True` as a proof must run it.
- **Exact-current LIF profile v1** files are refused by `from_json`; they stay valid records of the source they
  were produced from.
- **`sc_neurocore.neurons`.** Code that relied on receiving the Rust class for one of the 116 names imports it
  from `sc_neurocore_engine`.
- **Studio network ids** must be a letter followed by at most 63 letters, digits or underscores, and not a C or
  Verilog reserved word. An imported NIR file or older graph envelope with other names imports under generated
  ids, with each original name kept as its label. A saved project holding such an id opens but is refused when it
  runs; importing its network again gives it generated ids.

Modules that held two responsibilities were split (`safety_cert.evidence_packet`, `bridges.dna_io`,
`studio.synthesis`, `studio.hardware_path`, `studio.project`). Each old module re-exports the moved names as the
same objects, so imports and pickles keep working. The Rust crate `sc_neurocore_engine` passes
`cargo semver-checks` against the published 4.2.0.

## SNN Studio: development preview

SNN Studio remains a **development preview**, labelled experimental. Changes in this release:

- **Projects and custody.**
  - Workspace names, recovery tokens and locks are confined to the project root; symlinks are never followed.
  - Authenticated project routes record the creating principal and allow only the owner or an administrator.
  - A save that loses to a competing edit keeps the submitted project, and the editor can branch it under
    another name. Resolved save notices are dismissed; the busy response states the configured lock timeout.
- **Jobs and storage.** Job storage recovers after an outage without losing the original record, and the
  server drains its workers before it deletes scratch. Training jobs record their owner, and each live stream
  gets its own complete event sequence. The Julia DVS reader for event training compiles less at start-up and
  writes events in bounded blocks, keeping the recording format and its read deadline.
- **Recordings.** A Recordings panel inspects and compresses NumPy recordings, PCM16 WAV, sorted event CSV and
  legacy BCI RLE, verifies frames and exports decoded NPZ.
- **Compiler and hardware.** Compiler evidence keeps the exact submitted request, so catalogue parameters and
  hardware seeds survive replay. Guided actions wait for workspace runs and keep a compiler refusal with the
  configuration it belongs to. Place-and-route reads only netlists below the jobs root. NIR compilation runs in
  an isolated worker.
- **Analysis.** Frequency responses measure phase against the signed drive and flag undersampled points.
  Heatmaps use one rate grid over HTTP, WebSocket and jobs. Characterisation keeps the selected drive and no
  longer reruns by itself after a lost connection. SVG exports plot recorded spike times.
- **Workbench.** Shortcuts leave command combinations, composed text and focused editors to their owners. Share
  links are validated against the loaded catalogue before they restore inputs. Evidence downloads belong to the
  current workspace. Operator snapshots end with the browser session.
- **Accessibility.** The browser tests scan the built workbench views and dialogues against a recorded baseline.
  Selections use their visible labels for voice control, the ODE template selector has a name and pointer
  targets are larger.
- **Security.** `/ws/progress` bounds its opening frame and payloads. Login throttling is bounded per client.
  The production profile strips cleartext loopback WebSocket sources from its content security policy. Federated
  `postMessage` bridges require a concrete host origin. Tutorial notebooks escape graph text written into
  comments.

## README and brand

- The README has a new header built from the new SC NeuroCore emblem and the SC Neuromorphic Computing Systems
  logo. `docs/assets/brand` holds the brand masters and a wide logo in a light and a dark version, and
  `scripts/generate_header.py` writes the header and the wide logo as SVG and PNG with their title, rights and
  licence.
- The README carries the Zenodo DOI badge of the software record series (10.5281/zenodo.18881374). From
  4.3.0 on, Zenodo archives each GitHub release as a version of that record.

## Supply chain and security

- The hardware-in-the-loop debugger binds to loopback by default, refuses a non-loopback bind without a token,
  checks `Host` headers and WebSocket origins and caps client frames. Its Go module takes the fixing commit of
  `gorilla/websocket` for GO-2026-6278.
- `publish.yml` gates every PyPI and crates.io job on a read-only security sweep, builds against hash-locked
  requirements and publishes crates with `--locked`. `release.yml` separates a read-only build from a minimal
  privileged release job that verifies `SHA256SUMS` before attestation.
- The compiler intelligence helpers no longer claim a post-quantum signature, a certification coverage or SBOM
  conformance that they do not provide.
- CodeQL covers JavaScript and TypeScript, GitHub Actions and all five Go modules.
- The GPU container installs CuPy 13.6.0 from a hash-locked profile. Its unhashed CuPy 13.4.1 install had replaced
  the runtime lock's NumPy 2.5.4 with an older NumPy that no lock names.
- The `studio` and `full` extras bound `opentelemetry-api` below 1.46: opentelemetry-api 1.46.0 made keyword-only
  the logger arguments that FastAPI 0.165.1 passes positionally, so every Studio HTTP request failed.
- The engine takes z3 0.25 with bundled Z3 for its formal supervisor.
- Every Cargo.lock that resolves serde_json (the engine workspace, six crates under `crates/` and the rustdoc
  symbol producer) takes serde_json 1.0.157 for RUSTSEC-2026-0649 (a RawValue deserialized from a Map skipped
  JSON validation) and RUSTSEC-2026-0650 (untrusted input could overflow the stack), both reported on 2026-12-06.
- CI and release toolchains move to Rust 1.100.1 (nightly-2026-12-06 for rustdoc and fuzzing), Node 26.14.0 LTS,
  npm 12.2.3, pixi 0.86.0 and Playwright 1.65.2; Python and uv keep their pins. A job that runs the Rust
  documentation ratchet installs the toolchain its baseline revision pins, so a change of the pin can be measured.
- Thirteen hash-locked profiles take filelock 4.3.0, and the Studio frontend's development tools minimatch 11.0.10,
  for the advisories GitHub reported against filelock 4.2.10 and minimatch 11.0.8 on 2026-12-05.
- python-semver 3.1.3 in the workstation and optics CI locks (GHSA-3qgw-g8j9-rcg4) and wcmatch 11.2 in the
  release-only Semgrep environment (GHSA-53pm-wgxf-c6qf). The Studio frontend bundles DOMPurify 3.5.0; its
  development tools take `ws` 8.23.1 (GHSA-37g9-w4hg-h9qr) and `cross-spawn` 7.1.2 (GHSA-ghv9-86vm-4v8m).

## Removed

- `crates/neuro_symbolic/` drops seven Python files: an older copy of
  `sc_neurocore.neuro_symbolic.predictive_coding`, its support module and five test files pytest never collected.
- The accelerated lanes drop 120 transcripts of application code (54 Mojo and 66 Julia files) that no loader
  read. The stub triage and the lane inventories list the 610 transcripts that remain: 608 of compute kernels and
  2 of one original that is still unclassified.

## Known limits

- The Mojo build environment's locked conda-forge Python 3.15.2 carries eight CPython advisories as reviewed
  exceptions while no 3.15 release carries the fixes. Each binds the installed file byte for byte and lapses on
  2026-12-15, once Grype stops reporting it, or when the channel lists a newer final release.
- Linux engine wheels are tagged `manylinux_2_39`. Systems with an older glibc (for example Ubuntu 22.04,
  Debian 12 or RHEL 9) get no prebuilt engine wheel; build the engine locally with the Rust toolchain
  (`python -m maturin develop --release` in `bridge/`).
- Coverage below 100 % is fenced, not finished. Python files that the coverage omit list names, and Studio
  frontend files with classified floors below 100 %, remain until real tests close them; both lists can only
  shrink.
- The conda recipe in `conda/` is a draft. Its source digest is filled in only after the sdist is published.
- Benchmark timings are recorded on named hosts and dates and are not portable speed claims.

## Artifacts

The SHA-256 of every file attached to this release follows below, written by the release workflow.
