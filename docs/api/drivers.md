# Hardware Drivers

**Module:** `sc_neurocore.drivers`
**Source:** `src/sc_neurocore/drivers/`

A research-tier package (`__tier__ = "research"`): its interface may change. The PYNQ-Z2
driver writes layer parameters to a loaded overlay; it has no data path to the FPGA (§2.2).
Without a board, use the emulation modes.

---

## 1. Public surface

`sc_neurocore.drivers` re-exports three symbols:

| Symbol | Source file | Role |
|--------|-------------|------|
| `SC_NeuroCore_Driver` | `sc_neurocore_driver.py` | PYNQ-Z2 FPGA overlay + AXI-Lite register access |
| `PhysicalTwinBridge` | `physical_twin.py` | Deterministic emulation bridge or explicit TCP hardware-twin client |
| `verify_link` | `verify_hardware_link.py` | Diagnostic CLI that probes FPGA, Evo 2, Opentrons OT-2 |

`RealityHardwareError` (§5) is imported from `sc_neurocore.drivers.sc_neurocore_driver`.

---

## 2. `SC_NeuroCore_Driver`

```pyi
# sc_neurocore.drivers.sc_neurocore_driver
class SC_NeuroCore_Driver:
    def __init__(
        self,
        bitstream_path: str = "sc_neurocore.bit",
        mode: str = "HARDWARE",
        seed: int = 42,
    ) -> None: ...
```

Driver for the sc-neurocore FPGA overlay on PYNQ-Z2. Two modes:

- `mode="HARDWARE"` (default) — imports `pynq.Overlay`, loads the
  `.bit` file, and verifies the bitstream contains the
  `scpn_layer_1_0` IP block. Raises `RealityHardwareError` on any of:
  - PYNQ Python library missing
  - bitstream file not at the given path or at
    `/usr/local/lib/pynq/overlays/sc_neurocore/<bitstream>`
  - loaded overlay does not have the expected `scpn_layer_1_0` IP
    (wrapped as `RealityHardwareError`)
- `mode="EMULATION"` — logs a warning and continues without touching
  any hardware. Used for development on x86 workstations.

Any other `mode` raises `ValueError`.

### 2.1 `write_layer_params(layer_id, params)`

Writes `gain` and/or `threshold` parameters to the named layer's
AXI-Lite registers in fixed-point Q16.16:

| Parameter | Register offset | Encoding |
|-----------|-----------------|----------|
| `gain` | `0x10` | `int(value * 65536)` |
| `threshold` | `0x14` | `int(value * 65536)` |

In EMULATION mode the call is a `logger.debug` no-op. In HARDWARE
mode it walks the overlay attribute namespace via
`getattr(overlay, f"scpn_layer_{layer_id}_0")` and raises
`ValueError` if the IP block is absent.

The compiler's default format is Q8.8, so a value written here is not
the word that a compiled module expects (§6).

### 2.2 `run_step(input_vector)`

HARDWARE mode raises `NotImplementedError`: no transfer to the FPGA is
implemented.

EMULATION mode ignores the input and returns 16 pseudo-random numbers
from the driver's own generator. Two drivers with the same `seed` return
the same sequence. It is a placeholder for the interface, not a simulation of a
layer.

### 2.3 Run as a module

`python -m sc_neurocore.drivers.sc_neurocore_driver` builds the driver in
HARDWARE mode and prints whether the board answered. Without a board it prints
`No connection to the hardware.` and the reason. `connect(mode)` of the same
module prints this text and returns the driver, or `None` when there is no connection.

---

## 3. `PhysicalTwinBridge`

`PhysicalTwinBridge` has two modes:

- `mode="EMULATION"` (default) — deterministic local development mode.
  It uses a per-instance `numpy.random.default_rng(seed)` noise source,
  sets `connected=True` only for the local emulation backend, and writes
  no stdout on construction or divergence.
- `mode="TCP"` — client of a hardware-twin service. Each `sync_step(...)`
  opens a bounded TCP connection to `(ip, port)`, sends one compact
  JSON-line request, and requires a JSON-line reply containing numeric
  `v_mem`.

Constructor:

```pyi
# sc_neurocore.drivers.physical_twin
class PhysicalTwinBridge:
    def __init__(
        self,
        ip: str = "192.168.2.99",
        port: int = 5000,
        *,
        mode: str = "EMULATION",
        timeout_s: float = 1.0,
        seed: int = 42,
        noise_sigma: float = 0.01,
        divergence_threshold: float = 0.1,
    ) -> None: ...
```

TCP request payload:

```python
{"spike":1,"v_mem":0.5}
```

TCP reply payload:

```python
{"v_mem": 0.875}
```

Malformed replies raise `ValueError`. Connection failures raise
`ConnectionError`. Divergence warnings go through module logging, not
stdout, so library callers can silence or route them.

---

## 4. `verify_link` — diagnostic command

`verify_hardware_link.py` exposes a single function `verify_link()`
that runs three sequential checks:

| Step | Target | Mechanism | Failure mode |
|------|--------|-----------|--------------|
| 1/3 | PYNQ-Z2 / FPGA bitstream | `SC_NeuroCore_Driver(mode="HARDWARE")` | `RealityHardwareError` → "Simulation Mode" message |
| 2/3 | Evo 2 genomic interface | `from scpn_evo2_real_interface import Evo2RealInterface` then `evo.connect()` | `ImportError` → "module not found"; `OSError`/`ConnectionError` → "Server unreachable" |
| 3/3 | Opentrons OT-2 robot | `from scpn_opentrions_verify import OpentronsVerifier` then `ot2.ping()` | `ImportError` → "module not found"; `OSError` → "ERROR" |

### 4.1 Optional probes

The probes of steps 2 and 3 import `scpn_evo2_real_interface` and
`scpn_opentrions_verify`, two modules that are not part of this package. When they are not on
`PYTHONPATH`, the step reports that and goes on. `verify_link(extras=False)` checks only the
FPGA.

### 4.2 Run as a module

`python -m sc_neurocore.drivers.verify_hardware_link` prints the same report.

---

## 5. `RealityHardwareError`

```pyi
# sc_neurocore.drivers.sc_neurocore_driver
class RealityHardwareError(ImportError):
    ...
```

Subclass of `ImportError`, raised by `_connect_to_fpga` when:

- PYNQ Python library not importable, or
- bitstream file not found at given path or fallback path, or
- bitstream loaded but lacks the expected IP block, or
- any `OSError` / `RuntimeError` during overlay construction.

Catch it to detect a host without an FPGA and to continue in EMULATION mode.

---

## 6. Number format of the registers

The driver writes `gain` and `threshold` as `int(value * 65536)`, Q16.16. The compiler
writes Q8.8 unless another format is chosen. The register block that reads offsets `0x10`
and `0x14` has to use Q16.16.

## 7. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_pynq_driver*.py -q
```

- `test_pynq_driver_free_tests.py` — both modes, the Q16.16 register words, the installed
  bitstream as a fallback and each refusal of §5
- `test_pynq_driver_run_step_determinism.py` — equal seeds, different seeds, no effect of
  the global NumPy generator
- `test_pynq_driver_hardware_step_refusal.py` — `run_step` in HARDWARE mode
- `test_pynq_driver_physical_twin_bridge.py` — emulation, the JSON lines, malformed replies
- `test_pynq_driver_verify_hardware_link.py` — the report of each probe

No test runs on a board: the HARDWARE cases use a substitute for the PYNQ overlay.

---

## 8. References

- Xilinx PYNQ — [pynq.io](https://www.pynq.io/) — Python overlay
  framework for Zynq-class FPGAs.
- TUL PYNQ-Z2 board — board spec the FPGA driver is written against.
- AXI-Lite specification — [Arm IHI 0022](https://developer.arm.com/documentation/ihi0022/latest/) — register-mapped peripheral protocol used for `write_layer_params`.

Internal:

- Compiler and its number formats: [`api/compiler.md`](compiler.md)
- Exception hierarchy (`SCHardwareError`): [`api/exceptions.md`](exceptions.md)

---

## 9. Auto-rendered API

::: sc_neurocore.drivers
    options:
      show_root_heading: true
      show_source: true
      members:
        - SC_NeuroCore_Driver
        - PhysicalTwinBridge
        - verify_link
