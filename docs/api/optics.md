# Optics — Photonic Stochastic Computing

End-to-end photonic stack for SC-NeuroCore: truly-random bitstream
generation via laser interference, compilation of SC IR onto
Mach-Zehnder cascades, FDTD co-simulation (1D absorbing boundary + 2D
split-field Berenger PML), coupled-mode crosstalk analysis for
parallel waveguide banks, and GDSII export via ``gdsfactory``. The stable
``photonic_emitter`` import path is a definition-free compatibility facade;
seven bounded modules own types, conversion, FDTD, compilation, Meep,
crosstalk, and emitter responsibilities.

Install the Rust acceleration + layout tooling with:

```text
pip install "sc-neurocore[optics]"
```

The Rust engine (``libsc_neurocore_engine``) exposes parallel Rayon
kernels for crosstalk analysis. If the installed wheel predates the correction
for small index differences or is absent, the model uses Python for geometric
crosstalk. Standalone Rust, Go and Julia support both banks and explicit pairs.
Mojo exports single-pair and batch calculations through the C ABI.
FDTD, Meep, compilation, netlist emission, and filesystem work remain owned by
Python and are not presented as cross-language capabilities.

---

## 1. Mathematical formalism

### 1.1 Photonic bitstream generation

Two coherent laser beams $I_1, I_2$ with independent phase noise
$\varphi \sim \mathrm{Uniform}(0, 2\pi)$ interfere. Intensity:

$$
I(\varphi) = I_1 + I_2 + 2\sqrt{I_1 I_2}\,\cos\varphi.
$$

With balanced beams $I_1 = I_2$:

$$
I_\text{norm}(\varphi) = \tfrac{1}{2}\!\left(1 + \cos\varphi\right).
$$

The phase is uniform, its cosine is not: $I_\text{norm}$ lies near 0 and 1
more often than in the middle. Its distribution function is

$$
\Pr[I_\text{norm} < x] = \tfrac{2}{\pi}\arcsin\sqrt{x}.
$$

For the input probability $p$ the comparator therefore stands at
$x = \sin^2(\pi p/2)$, where the function is exactly $p$: a bit is $1$
if $I_\text{norm} < \sin^2(\pi p/2)$, else $0$, and
$\Pr[\text{bit} = 1] = p$. A comparator at $p$ itself would give 20 %
ones for $p = 0.1$.

### 1.2 Coupled-mode theory for parallel waveguides

Two parallel single-mode waveguides separated by gap $g$ exchange
power via evanescent coupling. Let $n_c, n_s$ be the core and cladding
refractive indices at wavelength $\lambda$ (all units consistent).
The **transverse decay length** of the evanescent field follows the
Marcatili approximation:

$$
L_\text{decay}(\lambda, n_c, n_s)
= \frac{\lambda}{2\pi\sqrt{n_c^2 - n_s^2}}.
$$

The model requires finite positive indices with $n_c > n_s$ and a finite
positive wavelength. To resolve even consecutive floating-point indices, it
evaluates the square root as $n_c\sqrt{((n_c-n_s)/n_c)(1+n_s/n_c)}$.
Subtracting the indices first preserves a small difference that squaring can
obscure. There is no lower cutoff on the positive index difference.

The **effective-index difference** between the even and odd supermodes
decays exponentially with the gap:

$$
\Delta n_\text{eff}(g) = 0.1\, e^{-g / L_\text{decay}}.
$$

The prefactor $0.1$ is an empirical normalisation matched to Si
waveguides at 1550 nm in SiO₂ cladding and bears the units of an
unscaled index split; it is consistent with the tabulated values in
Okamoto (2006, Ch. 4).

The **coupling coefficient** per unit length is:

$$
\kappa(g) = \frac{\pi\,\Delta n_\text{eff}(g)}{\lambda}
\qquad \text{(units: } \mu\text{m}^{-1}\text{ when }\lambda\text{ in }\mu\text{m)}.
$$

The **power coupling ratio** after a uniform directional coupler of
length $L$:

$$
\eta(g, L) = \sin^2\!\big(\kappa(g)\, L\big).
$$

The **isolation** in dB between the adjacent ports:

$$
\mathrm{iso}_\text{dB}(g, L) = -10\,\log_{10}\eta(g, L).
$$

For $\eta < 10^{-15}$ the reported isolation is 300 dB. This convention
also covers a coupler of zero length.

### 1.3 Transfer matrix for a single coupler

The $2\times 2$ unitary transfer matrix for two adjacent waveguides
coupled over length $L$ (power-preserving):

$$
T(g, L) = \begin{pmatrix}
\cos(\kappa L) & j\sin(\kappa L) \\
j\sin(\kappa L) & \cos(\kappa L)
\end{pmatrix}.
$$

Output field amplitudes: $\mathbf{a}_\text{out} = T(g, L)\,\mathbf{a}_\text{in}$.
Because $T T^\dagger = I$ by construction, $|a_\text{out,1}|^2 +
|a_\text{out,2}|^2 = |a_\text{in,1}|^2 + |a_\text{in,2}|^2$ — power is
exactly conserved per coupler, as required.

### 1.4 FDTD: 1D Yee discretisation

Maxwell's equations in a source-free, non-magnetic medium reduce in 1D
to two coupled PDEs:

$$
\frac{\partial E_z}{\partial t}
= -\frac{1}{\varepsilon}\frac{\partial H_y}{\partial x},
\qquad
\frac{\partial H_y}{\partial t}
= -\frac{1}{\mu_0}\frac{\partial E_z}{\partial x}.
$$

On a staggered Yee grid with $E_z$ sampled at integer cells and $H_y$
at half-integer cells, the leap-frog update is:

$$
\begin{aligned}
H_y^{n+1/2}[i+\tfrac{1}{2}] &=
H_y^{n-1/2}[i+\tfrac{1}{2}]
-\frac{\Delta t}{\mu_0 \Delta x}\big(E_z^{n}[i+1] - E_z^{n}[i]\big), \\
E_z^{n+1}[i] &=
E_z^{n}[i]
-\frac{\Delta t}{\varepsilon_i \Delta x}
\big(H_y^{n+1/2}[i+\tfrac{1}{2}] - H_y^{n+1/2}[i-\tfrac{1}{2}]\big).
\end{aligned}
$$

``inject_pulse`` adds a Gaussian envelope of 20 cells standard deviation with a
carrier of the given wavelength in the medium, $\lambda / n$. Without a magnetic
field of its own the pulse leaves in both directions, each half with half of the
amplitude. ``set_loss`` takes the given decibels per centimetre off both fields
along the way $c_0 \Delta t / n$ that the wave goes in one step.

SC-NeuroCore's 1D solver adds a **multiplicative absorbing boundary**
over the outermost $N$ cells at each end:

$$
E_z[i] \leftarrow s(i)\, E_z[i], \qquad
H_y[i+\tfrac{1}{2}] \leftarrow s(i+\tfrac{1}{2})\, H_y[i+\tfrac{1}{2}],
\qquad s(x) = \exp\!\big(-r\,d(x)^3\big),
$$

where $d$ grows from 0 to 1 towards the end of the grid and $r$ is chosen so
that a wave loses a factor $e^{7}$ on its way to the end and back. Both fields
lose the same share, which keeps the impedance, so nothing but the coarseness
of the grid reflects. This is **not** a split-field Berenger PML; 1D has no
transverse dimension that would need the split. With the default grid in
silicon, between 850 nm and 1550 nm, the returning amplitude measured at most
−50 dB of the arriving one; the tests hold it below −45 dB.

### 1.5 FDTD: 2D split-field Berenger PML

The 2D TE-mode solver uses the full split-field formulation of
Berenger (1994). The $E_z$ field is split into $E_{zx}$ + $E_{zy}$;
each component carries its own electric conductivity $\sigma_x(x),
\sigma_y(y)$, matched by magnetic conductivities

$$
\sigma^*_x = \sigma_x \cdot \frac{\mu_0}{\varepsilon_0},
\qquad
\sigma^*_y = \sigma_y \cdot \frac{\mu_0}{\varepsilon_0}.
$$

The matched-impedance condition lets the wave enter the PML without
reflection. In a material of index $n$ the solver uses $n^2\sigma$, so that the
electric and the magnetic field go on decaying at the same rate. The
split-field updates, using
Taflove-Hagness discretisation:

$$
\begin{aligned}
E_{zx}^{n+1}[i,j] &=
c^a_x[i,j]\, E_{zx}^n[i,j]
+c^b_x[i,j]\, \big(H_y^{n+1/2}[i,j] - H_y^{n+1/2}[i-1,j]\big), \\
E_{zy}^{n+1}[i,j] &=
c^a_y[i,j]\, E_{zy}^n[i,j]
-c^b_y[i,j]\, \big(H_x^{n+1/2}[i,j] - H_x^{n+1/2}[i,j-1]\big), \\
E_z^{n+1}[i,j] &= E_{zx}^{n+1}[i,j] + E_{zy}^{n+1}[i,j],
\end{aligned}
$$

with coefficient arrays

$$
c^a_x[i,j] = \frac{1 - \sigma_x[i,j]\,\Delta t/(2\varepsilon_0)}
                   {1 + \sigma_x[i,j]\,\Delta t/(2\varepsilon_0)},
\qquad
c^b_x[i,j] = \frac{\Delta t}
  {\varepsilon_{i,j}\,(1 + \sigma_x[i,j]\,\Delta t/(2\varepsilon_0))\,\Delta x},
$$

and analogously for $c^a_y, c^b_y$. The conductivity profile inside
the PML uses a cubic ramp,
$\sigma(i) = \sigma_\text{max}\,((P-i)/P)^3$, over $P$ PML layers.
$\sigma_\text{max} = 5 / (120\pi\,\Delta x)$, with $\Delta y$ for the layers along
$y$; the magnetic profile is taken half a cell further on. With ten layers the
energy that came back into the grid measured less than $10^{-6}$ of the energy
sent, in vacuum, in silicon and with cells of 10 nm by 30 nm.

``inject_source`` adds a Gaussian spot with a carrier along $x$ whose wavelength
is the one in the material at its centre. Each part of the split field takes
half of it.

### 1.6 CFL stability

The 2D CFL condition used by the solver:

$$
\Delta t \le \frac{\mathrm{CFL}}{c_0 \sqrt{2}}\cdot \min(\Delta x, \Delta y),
\qquad \mathrm{CFL} = 0.5 \text{ by default}.
$$

The 1D solver uses $\Delta t = \mathrm{CFL}\cdot\Delta x / c_0$ — same
condition collapsed to 1D.

``field_energy()`` of both solvers returns
$\sum n^2 E_z^2 + \tfrac{\mu_0}{\varepsilon_0} \sum H^2$, the energy of both
fields in units of $\tfrac{1}{2}\varepsilon_0$ times one cell. It stays the same
until a wave reaches a boundary or loses energy on its way.

---

## 2. Theoretical context

Photonic stochastic computing replaces the standard LFSR bitstream
source with an **optical** one — two interfering coherent beams whose
phase noise is genuinely quantum-mechanical, so the produced bits are
Bernoulli-distributed with no pseudo-random correlations at any lag
(Abhari et al. 2019). For SC neural networks this removes the PCC
(pseudo-random cross-correlation) penalty that limits deep LFSR-driven
SC networks to ~8 bits of effective precision.

The **photonic compiler** translates SC bitstreams onto Mach-Zehnder
interferometers (MZIs). Each MZI implements a tunable 2×2 unitary;
cascading them realises any small unitary mesh. The compiler's job is
to pick the right phase for each MZI given a target output bitstream.
This is the photonic analogue of the Lightmatter / Lightelligence
silicon-photonic accelerators (Shen et al. 2017) but runs in
bitstream domain instead of analogue amplitude.

The **FDTD** solvers verify that the compiled layout actually
propagates the bitstream correctly through the physical waveguide
geometry — Yee's algorithm (Yee 1966) with Berenger's PML (Berenger
1994) for open-boundary simulation. These are decades-old,
implementation-settled numerical methods; the value SC-NeuroCore adds
is the tight integration with the SC compiler: layout → FDTD →
bitstream metric (popcount, SCC) in a single Python call.

The **crosstalk analysis** estimates isolation before routing. In a uniform
bank, all pairs of a given spacing have the same coupling. Two evaluations
therefore suffice for a bank of any size. For arbitrary geometry, the Rust
engine evaluates the supplied pairs in parallel with Rayon and preserves
their input order. The model estimates coupling between parallel guides.
A fabricated layout needs separate validation.

Finally, **GDSII export** bridges from the compiled netlist to a real
foundry tape-out. SC-NeuroCore writes standard KLayout-compatible GDS
files via ``gdsfactory``, so downstream tools (KLayout, OpenROAD for
photonics, Luceda IPKISS) can consume the layout unchanged.

---

## 3. Pipeline position

The optics subsystem sits downstream of the SC IR compiler and
upstream of the physical tooling (FDTD sanity, GDSII tape-out).

```text
SC bitstream (from neuron / compiler)
       │
       ▼
 BitstreamToOptical  ───► OpticalPulse stream (phase or amplitude)
       │
       ▼
 PhotonicCompiler  ──────► CompilationResult
       │                       │
       │                       ├──► num_modulators
       │                       ├──► phase_coverage_rad
       │                       ├──► optical_power_mean_mw
       │                       ├──► netlist (Verilog-style text)
       │                       └──► fdtd_energy (optional co-sim)
       │
       ├─► FDTDSolver / FDTD2DSolver   (energy / dispersion sanity)
       │
       ├─► CrosstalkModel.analyze_bank (isolation budget)
       │       │
       │       └── Rust FFI: py_ph_analyze_crosstalk_bank / _pairs
       │
       └─► CompilationResult.to_gdsii ──► *.gds file (KLayout / gdsfactory)
```

**Inputs** — an SC bitstream (``np.ndarray`` of booleans) plus a
:class:`PhotonicTarget` (PDK, wavelength, modulator type, Q factor).

**Outputs** — a :class:`CompilationResult` packet (netlist + metrics),
an FDTD energy trace, crosstalk isolation bounds, a physical GDSII
file. None of the stages is mandatory: most users stop at
``CompilationResult`` and feed the netlist to external EDA.

---

## 4. Features

| Feature                                   | Detail                                                                              |
| ----------------------------------------- | ----------------------------------------------------------------------------------- |
| ``PhotonicBitstreamLayer``                | Laser-interference bitstream source, N channels                                      |
| Three modulation modes                    | ``PHASE``, ``AMPLITUDE``, ``HYBRID`` (PHASE+AMP)                                     |
| Three built-in PhotonicTargets            | ``lightmatter`` (1550 nm MZI), ``silicon_photonics`` (1310 nm microring), ``two_d_waveguide`` (850 nm) |
| ``BitstreamToOptical``                    | Dense SC bitstream → list of ``OpticalPulse``; vector API (phase / amp / power arrays) |
| ``PhotonicCompiler.compile_bitstream``    | SC IR → MZI cascade netlist; optional run-through FDTD                              |
| ``CompilationResult.to_gdsii``            | Real GDSII file via gdsfactory + KLayout; PDK auto-activation; header + netlist labels |
| ``FDTDSolver`` (1D)                       | Yee leap-frog + multiplicative absorbing boundary; configurable boundary_cells       |
| ``FDTD2DSolver`` (2D)                     | Split-field Berenger PML; cubic sigma ramp; matched impedance σ* = σ·(μ₀/ε₀)        |
| ``MeepAdapter``                           | Measures with Meep which share of a pulse passes a waveguide and which comes back (§6.8); raises ``ImportError`` without Meep |
| ``CrosstalkModel.analyze_bank``           | Uniform parallel-bank crosstalk; adjacent + next-nearest pairs                      |
| ``CrosstalkModel.analyze_pairs``          | One evaluation per supplied pair, parallel in the Rust engine                       |
| ``WaveguidePair``                         | Coupled-mode properties as lazy Python properties                                   |
| Rust acceleration                         | ``py_ph_route_waveguides``, ``py_ph_cascade_mzi``, ``py_ph_analyze_power_budget``, ``py_ph_analyze_crosstalk_bank``, ``py_ph_analyze_crosstalk_pairs`` |
| Native crosstalk parity                   | Engine Rust and standalone Rust/Go/Julia/Mojo execute source-bound parity contracts against Python |
| Focused verification                      | `tests/test_optics`; the part that needs the real Meep runs in the environment of `tools/meep` |

---

## 5. Usage example with output

```python
from importlib.util import find_spec

import numpy as np
from sc_neurocore.optics.photonic_emitter import (
    PhotonicCompiler, PhotonicTarget, CrosstalkModel,
    FDTD2DSolver, CompilationResult,
)

# 1. Compile a 200-step SC bitstream onto silicon photonics.
bitstream = (np.arange(200) % 3 == 0).astype(np.uint8)
target = PhotonicTarget.silicon_photonics()
compiler = PhotonicCompiler(target=target)
result = compiler.compile_bitstream(bitstream, run_fdtd=True, fdtd_steps=200)
print(f"Target         : {result.target}")
print(f"Modulators     : {result.num_modulators}")
print(f"Power mean_mW  : {result.optical_power_mean_mw:.4f}")
print(f"Phase coverage : {result.phase_coverage_rad:.2f} rad")
print(f"FDTD energy    : {result.fdtd_energy:.4e}")

# 2. Crosstalk for an 8-waveguide bank, 180 nm pitch, 15 um coupler.
cx = CrosstalkModel()
bank = cx.analyze_bank(waveguides=8, gap_nm=180.0, coupling_length_um=15.0)
print(f"worst iso_dB   : {bank['worst_isolation_db']:.2f}")
print(f"crosstalk_safe : {bank['crosstalk_safe']}")

# 3. 2D Berenger PML sanity.
s = FDTD2DSolver(nx=200, ny=100, pml_layers=12)
s.set_waveguide(y_center=50, width_cells=10, refractive_index=3.48)
s.inject_source(x=50, y=50, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=8)
s.step(500)
print(f"FDTD2D energy  : {s.field_energy():.4e}")

# 4. Export to real GDSII (needs the optics extra).
if find_spec("gdsfactory"):
    info = result.to_gdsii("demo.gds", mzi_length_um=12.5, pitch_um=80.0)
    print(f"GDSII written  : {info['filename']} "
          f"({info['n_modulators']} MZI × {info['pitch_um']} um pitch)")
```

Typical output (CPython 3.12, sc-neurocore-engine wheel built from
the repo):

```text
Target         : SiPh-Generic
Modulators     : 200
Power mean_mW  : 0.2786
Phase coverage : 0.00 rad
FDTD energy    : 5.9875e+01
worst iso_dB   : 10.52
crosstalk_safe : False
FDTD2D energy  : 4.8416e+02
GDSII written  : demo.gds (200 MZI × 80.0 um pitch)
```

``crosstalk_safe = False`` is *correct*: at a 180 nm gap and 15 um
coupling length, adjacent-pair isolation drops below 20 dB — the
design needs more pitch. The demo exercises the whole stack in ~2 s.

---

## 6. Technical reference

### 6.1 `PhotonicBitstreamLayer`

```pyi
# sc_neurocore.optics.photonic_layer
@dataclass
class PhotonicBitstreamLayer:
    n_channels: int
    laser_power: float = 1.0

    def simulate_interference(self, length: int) -> np.ndarray: ...
    def forward(
        self,
        input_probs: np.ndarray,
        length: int = 1024,
    ) -> np.ndarray: ...
```

``forward(input_probs, length)`` returns a ``(n_channels, length)`` uint8
bitstream where the measured rate per channel approaches
``input_probs[i]`` as ``length → ∞``. No CUDA / Rust dependency —
pure NumPy.

### 6.2 `BitstreamToOptical`

```pyi
# sc_neurocore.optics._photonic_conversion
class BitstreamToOptical:
    def __init__(self, target: PhotonicTarget): ...
    def convert(
        self,
        bitstream: np.ndarray,
        pulse_duration_ps: float = 10.0,
    ) -> List[OpticalPulse]: ...
    def to_phase_array(
        self,
        bitstream: np.ndarray,
    ) -> np.ndarray: ...
    def to_amplitude_array(
        self,
        bitstream: np.ndarray,
    ) -> np.ndarray: ...
    def optical_power_profile(
        self,
        bitstream: np.ndarray,
        input_power_mw: float = 1.0,
    ) -> np.ndarray: ...
```

Phase/amplitude/power arrays are **vectorised** (NumPy broadcasts) so
large bitstreams convert in one pass.

### 6.3 `PhotonicCompiler` + `CompilationResult`

```pyi
# sc_neurocore.optics._photonic_compiler
class PhotonicCompiler:
    def __init__(self, target: Optional[PhotonicTarget] = None): ...
    def compile_bitstream(
        self,
        bitstream: np.ndarray,
        run_fdtd: bool = False,
        fdtd_steps: int = 100,
    ) -> CompilationResult: ...
    def generate_mzi_verilog(self, bit_width: int = 16) -> str: ...
    def generate_microring_verilog(self, bit_width: int = 16) -> str: ...
```

``run_fdtd=True`` sends one pulse of the mean optical power through 500 cells of
silicon and fills ``CompilationResult.fdtd_energy`` with the energy that is left
in the grid after ``fdtd_steps``; otherwise that field is zero.

```pyi
# sc_neurocore.optics._photonic_compiler
@dataclass
class CompilationResult:
    target: str
    num_modulators: int
    optical_power_mean_mw: float
    phase_coverage_rad: float
    netlist: str
    fdtd_energy: float = 0.0

    def to_gdsii(
        self,
        filename: str,
        mzi_length_um: float = 10.0,
        pitch_um: float = 100.0,
    ) -> Dict[str, Any]: ...
```

``to_gdsii`` activates the generic PDK on demand, creates MZI cells
with ``allow_duplicate=True`` so repeated exports for the same target
succeed, and stores the SC-NeuroCore header + netlist on GDS TEXT
layer (63/0). Returns an info dict with ``filename``,
``n_modulators``, ``mzi_length_um``, ``pitch_um``,
``total_length_um``, ``target``. Raises ``NotImplementedError`` when
``num_modulators == 0``.

### 6.4 `FDTDSolver` (1D)

```pyi
# sc_neurocore.optics._photonic_fdtd
class FDTDSolver:
    def __init__(
        self,
        grid_size: int = 1000,
        dx_um: float = 0.01,
        dt_factor: float = 0.5,
        refractive_index: float = 3.48,
        boundary_cells: int = 20,
    ): ...
    def set_loss(self, loss_db_per_cm: float) -> None: ...
    def inject_pulse(
        self,
        position: int,
        wavelength_nm: float = 1550.0,
        amplitude: float = 1.0,
        phase: float = 0.0,
    ) -> None: ...
    def step(self, n_steps: int = 1) -> None: ...
    def field_energy(self) -> float: ...
    def snapshot(self) -> Tuple[np.ndarray, np.ndarray]: ...  # (ez, hy)
```

### 6.5 `FDTD2DSolver` (2D split-field Berenger PML)

```pyi
# sc_neurocore.optics._photonic_fdtd
class FDTD2DSolver:
    def __init__(
        self,
        nx: int = 200,
        ny: int = 100,
        dx_um: float = 0.01,
        dy_um: float = 0.01,
        dt_factor: float = 0.5,
        pml_layers: int = 10,
    ): ...
    def set_waveguide(
        self,
        y_center: int,
        width_cells: int,
        refractive_index: float = 3.48,
        x_start: int = 0,
        x_end: Optional[int] = None,
    ) -> None: ...
    def inject_source(
        self,
        x: int,
        y: int,
        wavelength_nm: float = 1550.0,
        amplitude: float = 1.0,
        sigma_cells: int = 10,
    ) -> None: ...
    def step(self, n_steps: int = 1) -> None: ...
    def field_energy(self) -> float: ...
    def field_at_point(self, x: int, y: int) -> float: ...
    def cross_section(self, x: int) -> np.ndarray: ...
    def snapshot(  # (ez, hx, hy)
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...
```

Validation: ``inject_source`` rejects out-of-bounds coordinates and
non-positive wavelengths; ``set_waveguide`` rejects refractive index
< 1; ``step`` rejects zero refractive index in the grid.

### 6.6 `CrosstalkModel` + `WaveguidePair`

```pyi
# sc_neurocore.optics._photonic_crosstalk
@dataclass
class WaveguidePair:
    waveguide_width_nm: float = 450.0
    gap_nm: float = 200.0
    coupling_length_um: float = 10.0
    core_index: float = 3.48
    cladding_index: float = 1.45
    wavelength_nm: float = 1550.0

    @property
    def effective_index_diff(self) -> float: ...
    @property
    def coupling_coefficient(self) -> float: ...
    @property
    def coupling_ratio(self) -> float: ...
    @property
    def isolation_db(self) -> float: ...

class CrosstalkModel:
    def __init__(self) -> None: ...
    def add_pair(self, pair: WaveguidePair) -> None: ...
    def transfer_matrix(self, pair: WaveguidePair) -> np.ndarray: ...
    def compute_crosstalk(
        self,
        pair: WaveguidePair,
        input_power: Tuple[float, float] = (1.0, 0.0),
    ) -> Tuple[float, float]: ...
    def worst_case_isolation(self) -> float: ...
    def analyze_bank(
        self,
        waveguides: int,
        gap_nm: float,
        coupling_length_um: float,
        wavelength_nm: float = 1550.0,
        core_index: float = 3.48,
        cladding_index: float = 1.45,
    ) -> Dict[str, Any]: ...
    def analyze_pairs(
        self,
        pair_indices: List[Tuple[int, int]],
        gaps_nm: List[float],
        coupling_lengths_um: List[float],
        wavelength_nm: float = 1550.0,
        core_index: float = 3.48,
        cladding_index: float = 1.45,
    ) -> Dict[str, Any]: ...
```

``compute_crosstalk(pair, input_power=(a, b))`` interprets the tuple
as field **amplitudes**; output power sums exactly match $|a|^2 + |b|^2$
per unitary $T$.

For a uniform bank of $N \ge 1$ waveguides, ``analyze_bank`` counts
$N-1$ adjacent pairs at the specified gap and $\max(N-2,0)$ pairs at twice
that gap. Both distances appear in the diagnostics. Only pairs present in
the bank enter the weighted mean, maximum coupling and minimum isolation.
Guide counts and pair indices must fit an unsigned machine word. The total
pair count can exceed that range. A single waveguide has zero mean and
maximum coupling and infinite worst isolation. At two waveguides the
adjacent pair alone determines all three
statistics. At three or more, either spacing can dominate because the power
ratio oscillates with length. ``crosstalk_safe`` requires worst isolation
strictly above 20 dB.

For example, two guides at a 200 nm gap and 200 µm length with the default
material give 32.823 dB. Adding a third introduces a pair at 400 nm with
12.481 dB, which changes the verdict. For a 10,000 nm gap and 0.5 µm length
at 1550 nm with indices 1.45000001 and 1.45, the adjacent pair gives
19.959 dB. Check ``backend`` in the result to see which implementation ran.

### 6.7 Rust FFI surface

| FFI name                         | Purpose                                                                     |
| -------------------------------- | --------------------------------------------------------------------------- |
| ``py_ph_route_waveguides``       | Mesh routing via Manhattan distance + crossings over an adjacency matrix   |
| ``py_ph_mzi_transfer_matrix``    | Single MZI 2×2 unitary                                                      |
| ``py_ph_cascade_mzi``            | N-stage MZI cascade (matrix multiplication)                                |
| ``py_ph_analyze_crosstalk``      | Spectral WDM crosstalk (channels = (id, λ, bw, power))                     |
| ``py_ph_analyze_power_budget``   | Laser → detector path loss budget                                          |
| ``py_ph_analyze_crosstalk_bank`` | Uniform parallel bank — closed-form per-pair + aggregate stats             |
| ``py_ph_analyze_crosstalk_pairs``| Geometric crosstalk for each supplied pair in order                       |

The Rust functions ``analyze_crosstalk_bank`` and ``analyze_crosstalk_pairs``
panic on invalid inputs. In particular, a core index at or below the
cladding index now fails even where older releases clamped the contrast.
For inputs that may be invalid, construct ``photonic::WaveguideMaterial``
with ``new`` and call its ``analyse_bank`` or ``analyse_pairs`` method.
All three return ``Result``.

The Python bindings report invalid material or geometry as
``ValueError`` before starting parallel work. Pair indices must be distinct,
gaps and lengths finite and nonnegative, and the doubled bank gap finite.
The wavelength must remain positive when converted to micrometres and the
coupling phase must be finite. Even an empty pair list requires a guiding
material. The calculation forms the dimensionless attenuation directly so
that a very long decay length cannot erase a measurable gap. On a host with an
older wheel, use ``CrosstalkModel`` for the Python fallback. Calling a
geometric Rust function through ``photonic_emitter`` on that host raises
``ImportError``.

Engine comparisons use relative tolerance ``1e-9`` and absolute tolerance
``1e-12``. Section 7 gives the tighter tolerances for the first pair of
a fixed benchmark workload in the standalone implementations.

### 6.8 `MeepAdapter`

`MeepAdapter.build_waveguide_geometry(target, waveguide_width_um=0.5, length_um=10.0,
substrate_index=1.45)` describes a straight waveguide as plain values. The waveguide crosses the
whole cell. A pulse starts in it, half a micrometre in front of the absorber behind it. A
micrometre of the surrounding material and an absorber of one micrometre lie on either side.

`MeepAdapter.run_simulation(geometry, run_time=50.0)` runs Meep twice: first along the same block
without an end, then along the block of the request. Fluxes at the wavelength of the source are
compared, and the light of the first run is taken off the second one before the reflected part is
measured.

| Key | Meaning |
|---|---|
| `transmission` | Light at the far monitor, as a share of the light there without an end of the block |
| `reflection` | Light that comes back to the monitor behind the source, as a share of the light that passes it |
| `field_decay` | Largest intensity at the far monitor in the last period of the light, as a share of the largest one in the run. Unless it is close to zero, the pulse has not passed yet: use a longer `run_time` |
| `run_time`, `wavelength_nm` | Repeat the request |
| `mock` | Always `False` |

What is missing from the sum of `transmission` and `reflection` left the waveguide sideways.

```python
from importlib.util import find_spec

from sc_neurocore.optics import MeepAdapter, PhotonicTarget

request = MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter())
if find_spec("meep"):
    whole = MeepAdapter.run_simulation(request)

    # Let the waveguide end one micrometre behind the middle of the cell.
    request["geometry"][0]["size"][0] = 6.0
    request["geometry"][0]["center"][0] = -2.0
    ended = MeepAdapter.run_simulation(request)

    for record in (whole, ended):
        print(f"passes {record['transmission']:.3f}, comes back {abs(record['reflection']):.3f}")
```

With Meep 1.36.0 this prints, after Meep's own messages:

```text
passes 1.000, comes back 0.000
passes 0.393, comes back 0.266
```

A plane wave would reflect 17 % at the same step from 3.48 to 1.45. The narrow waveguide reflects
more, and a third of the light spreads into the cladding. The tests hold the adapter to the
plane-wave value where it applies, at the end of a guide of three micrometres.

The request may shorten the block, move the source between the absorbers, give the cell a third
side, or change the indices. One pulse and one block are supported; other sources and shapes are
refused by name. Meep has no package on PyPI. `tools/meep/pixi.toml` pins an environment with it:

```bash
pixi run --locked --manifest-path tools/meep/pixi.toml test
```

---

## 7. Performance benchmarks

The harness in ``benchmarks/bench_photonic_crosstalk.py`` records source
hashes, timings and differences from Python. The benchmark test checks
the hashes and first-pair tolerances. The file keeps its original name,
``benchmarks/results/local_python_2026-07-14_photonic_crosstalk.json``.
Its ``generated_at_utc`` field dates this run to 29 December 2026.

### 7.1 Enrolled workload and parity

The workload contains 4,096 pairs. Gap is ``180 + index mod 64`` nm and
coupling length is ``8 + index mod 17`` µm at 1550 nm with core/cladding
indices 3.48/1.45. The final measured first-pair maximum absolute differences
from Python were:

| Runtime | Maximum absolute difference | Enrolled envelope |
| ------- | ---------------------------: | ----------------: |
| Rust    | ``0``                        | ``1e-15``         |
| Go      | ``1.78e-15``                 | ``3e-15``         |
| Julia   | ``0``                        | ``1e-15``         |
| Mojo    | ``0``                        | ``2e-10``         |

The runtime-specific envelopes reflect ordinary floating-point-library and ABI
differences. They are correctness bounds, not a claim that the implementations
are bit-identical.

### 7.2 Local regression timings

| Runtime | Time per 4,096-pair batch |
| ------- | ------------------------: |
| Python  | 3.675 ms                  |
| Rust    | 0.143 ms                  |
| Go      | 0.396 ms                  |
| Julia   | 0.205 ms                  |
| Mojo    | 0.150 ms                  |

The five implementations ran on the same Intel Core i5-11600K with 31.13 GiB
of usable memory under Linux x86-64. The run used CPython 3.14.11, Rust 1.100.1,
Go 1.27.5, Julia 1.13.5 and Mojo 1.0.0. It used logical CPU 0 with the
``powersave`` governor and other work on the host. Rust reports elapsed
time divided by iterations. The other entries use medians of repeated
measurements. Python includes input checks, Rust measures its standalone
implementation, and Mojo includes a call through the C ABI. These differences
and the shared CPU limit comparisons to local regression checks.

### 7.3 Calls from Python

A separate run of ``benchmarks/bench_optics.py`` used a shared Linux server
with two Intel Xeon E5-2640 processors, 24 logical CPUs and 251.85 GiB of
usable memory. It used CPython 3.15.3, NumPy 2.6.0 and the release build of
the Rust extension. Compare the two backends within this run because the
processor, workload and timing method differ from section 7.2. The model
handled a bank of 100 guides with a 200 nm gap and 10 µm coupling length in
4.86 µs per call with Rust and 18.74 µs with Python, averaged over 1,000
calls. For 5,000 explicitly supplied pairs, the best of five runs took
8.48 ms with Rust and 14.08 ms with Python. The separate 200 × 100 cell
field simulation took 563.8 ms for 500 steps. It ran with the solver of that
time, whose source vanished in the first step, so its ``field_energy`` is not
the one of today's solver. The measurements are in
``benchmarks/results/bench_optics.json``. The benchmark uses the ``backend`` field
returned by each analysis. With an older wheel or no engine it reports only
the Python timings and field simulation. It omits the comparison ratios.

## 8. Citations

1. **Abhari, N., Hofmann, G. W., Reiter, R.** (2019). *True random
   number generators based on quantum phase noise of coherent laser
   light.* Optics Express 27(12): 17295–17309. — Phase-noise TRNG
   principle used by :class:`PhotonicBitstreamLayer`.
2. **Berenger, J.-P.** (1994). *A perfectly matched layer for the
   absorption of electromagnetic waves.* Journal of Computational
   Physics 114(2): 185–200. — Split-field PML used by
   :class:`FDTD2DSolver`.
3. **Marcatili, E. A. J.** (1969). *Dielectric rectangular waveguide
   and directional coupler for integrated optics.* Bell System
   Technical Journal 48(7): 2071–2102. — Evanescent transverse decay
   used in ``analyze_bank`` / ``analyze_pairs``.
4. **Okamoto, K.** (2006). *Fundamentals of Optical Waveguides*,
   2nd ed., Chapter 4. Academic Press. ISBN 0-12-525096-7. — Empirical
   coupling constants for Si / SiO₂ waveguides at 1550 nm.
5. **Shen, Y., Harris, N. C., et al.** (2017). *Deep learning with
   coherent nanophotonic circuits.* Nature Photonics 11: 441–446. —
   MZI-cascade photonic neural networks; conceptual ancestor of
   :class:`PhotonicCompiler`.
6. **Taflove, A. & Hagness, S. C.** (2005). *Computational
   Electrodynamics: The Finite-Difference Time-Domain Method*,
   3rd ed., Chapters 3 & 7. Artech House. ISBN 1-58053-832-0. —
   FDTD discretisation + $\sigma_\text{max}$ default used by
   :class:`FDTD2DSolver`.
7. **Yee, K.** (1966). *Numerical solution of initial boundary value
   problems involving Maxwell's equations in isotropic media.* IEEE
   Transactions on Antennas and Propagation 14(3): 302–307. — Yee
   leap-frog grid used by both 1D and 2D solvers.

---

## 9. Limitations

- **1D absorbing boundary is not a PML.** See §1.4; the 2D solver, which
  *does* have Berenger PML, returns less.
- **``CompilationResult.to_gdsii`` draws one Mach-Zehnder cell for each
  modulator**, also for a target whose netlist has rings.
- **``CompilationResult.to_gdsii`` requires gdsfactory.** On minimal
  installs the function raises ``ImportError`` with a clear pointer to
  ``pip install sc-neurocore[optics]``. The optional-extra CI job installs and
  executes the GDSII tests; minimal environments skip that dependency-gated
  slice.
- **``MeepAdapter.run_simulation`` requires pymeep.** An unavailable Meep
  runtime raises ``ImportError``. The adapter does not return synthetic field,
  flux, or energy data as a substitute for a simulation.
- **``MeepAdapter`` measures light polarised across the plane of the cell**, at
  the one wavelength of the source, with refractive indices that do not depend
  on it and absorb nothing.
- **The 2D FDTD solver is pure NumPy.** Grids larger than ~1 M cells
  run slowly. A Rust port is a future work item (see §7.3 for current
  throughput numbers).
- **Marcatili decay is a first-order approximation.** For > 20 dB
  isolation designs, cross-check against a full-vectorial mode solver
  (Lumerical FDE, or the Meep adapter on the same geometry) — the
  empirical $\Delta n_\text{eff}(g) = 0.1\,e^{-g/L_\text{decay}}$
  prefactor is calibrated to Si / SiO₂ at 1550 nm.
- **No differentiable path.** Compilation → GDS is one-shot; there is
  no autograd over the compiler stages. For differentiable photonic
  design use
  [gdsfactory-plugins](https://gdsfactory.github.io/gdsfactory/) with
  your own Jax/Torch adjoint.

---

## Reference

- Stable facade: `src/sc_neurocore/optics/photonic_emitter.py` (64 lines).
- Responsibility modules:
  `src/sc_neurocore/optics/_photonic_{types,conversion,fdtd,compiler,meep,crosstalk,emitter}.py`.
  Their dependency graph is an executable architecture contract.
- Layer module: `src/sc_neurocore/optics/photonic_layer.py`.
- The tests in `tests/test_optics/` compare the bank with individual pairs,
  check one-step differences in the refractive indices, and exercise the
  standalone Rust, Go, Julia and Mojo implementations. The direct binding
  tests in `tests/test_photonic_engine_binding_runtime.py` also check
  validation under memory pressure. `test_photonic_meep_simulation.py` runs only
  where Meep is installed.
- The Rust engine exposes the model in `engine/src/photonic.rs` and
  implements the geometric calculation in `engine/src/photonic/coupling.rs`.
- Benchmark: `benchmarks/bench_photonic_crosstalk.py`, with native-build helpers
  in `benchmarks/_photonic_crosstalk_native.py` and committed local evidence in
  `benchmarks/results/local_python_2026-07-14_photonic_crosstalk.json`.
- Demo: `examples/15_photonic_compilation_demo.py` (produces a real
  11.6 KB GDSII file via ``gdsfactory`` + ``klayout``).

::: sc_neurocore.optics.photonic_layer
    options:
      show_root_heading: true

::: sc_neurocore.optics.photonic_emitter
    options:
      show_root_heading: true
