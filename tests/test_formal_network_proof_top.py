# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — proofs of network monitors that are compiled from Python

"""The proof top of a network joins the network and its monitors for the installed tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.compiler.sby_formal import generate_sby_script
from sc_neurocore.formal import (
    DenseLIFNetworkSpec,
    NetworkContract,
    NetworkPopulationCoactivationCap,
    NetworkRateBound,
    NetworkRefractoryInvariant,
    compile_dense_lif_fixture_rtl,
    compile_network_population_coactivation_sva,
    compile_network_proof_top,
    compile_network_rate_bound_sva,
    compile_network_refractory_sva,
)
from tests.formal_proof_tools import needs_proofs, proof_run

#: A network whose signals have none of the default names.
_NETWORK = DenseLIFNetworkSpec(
    name="retina",
    input_width=2,
    output_width=3,
    state_width=12,
    timestep_name="frame",
    output_signal="fired",
    clock_name="aclk",
    reset_name="aresetn",
)


def _bundle(*contracts: NetworkContract) -> str:
    """Compile the network, the monitors of the contracts and the proof top into one text."""
    monitors = []
    for contract in contracts:
        if isinstance(contract, NetworkRateBound):
            monitors.append(compile_network_rate_bound_sva(_NETWORK, contract))
        elif isinstance(contract, NetworkRefractoryInvariant):
            monitors.append(compile_network_refractory_sva(_NETWORK, contract))
        else:
            assert isinstance(contract, NetworkPopulationCoactivationCap)
            monitors.append(compile_network_population_coactivation_sva(_NETWORK, contract))
    return "\n".join([*monitors, compile_network_proof_top(_NETWORK, contracts)])


@needs_proofs
@pytest.mark.parametrize("engine", ["yices", "z3"])
@pytest.mark.parametrize(("cycles", "verdict"), [(1, "PASS"), (2, "FAIL")], ids=["kept", "broken"])
def test_a_network_with_its_own_signal_names_is_checked(
    engine: str, cycles: int, verdict: str, tmp_path: Path
) -> None:
    """The third output spikes in every second frame at most, with both solvers."""
    contracts: list[NetworkContract] = [
        NetworkRefractoryInvariant("third_rests", 2, cycles),
        NetworkPopulationCoactivationCap("all_may_fire", 3),
    ]
    (tmp_path / "retina.v").write_text(compile_dense_lif_fixture_rtl(_NETWORK), encoding="utf-8")
    (tmp_path / "bundle.sv").write_text(_bundle(*contracts), encoding="utf-8")
    job = generate_sby_script(
        "retina",
        sva_file="bundle.sv",
        depth=10,
        engine=engine,
        top="retina_proof",
        systemverilog=True,
        assertions=len(contracts),
    )
    (tmp_path / "retina.sby").write_text(job, encoding="utf-8")
    output = proof_run(tmp_path, "retina.sby")
    assert f"DONE ({verdict}, " in output
    assert ("retina_refractory_sva_i.a_third_rests at " in output) is (verdict == "FAIL")
    assert "a_all_may_fire at " not in output


@needs_proofs
def test_the_reset_is_assumed_in_the_first_cycle_only(tmp_path: Path) -> None:
    """Without the assumption the solver starts from a state that the network never reaches."""
    bundle = _bundle(
        NetworkRateBound("two_in_four", 0, 4, 2), NetworkRefractoryInvariant("rest", 0, 1)
    )
    assumption = "    always_comb if (!scnc_started) assume (!aresetn);\n"
    assert bundle.count(assumption) == 1
    job = generate_sby_script(
        "retina",
        sva_file="bundle.sv",
        depth=8,
        engine="yices",
        top="retina_proof",
        systemverilog=True,
        assertions=2,
    )
    verdicts = {}
    for name, text in (("assumed", bundle), ("free", bundle.replace(assumption, ""))):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "retina.v").write_text(compile_dense_lif_fixture_rtl(_NETWORK), encoding="utf-8")
        (folder / "bundle.sv").write_text(text, encoding="utf-8")
        (folder / "retina.sby").write_text(job, encoding="utf-8")
        verdicts[name] = "DONE (PASS, " in proof_run(folder, "retina.sby")
    assert verdicts == {"assumed": True, "free": False}


def test_other_tools_still_find_the_bind_statement() -> None:
    """Yosys has no use for ``bind``: version 0.33 ignores it and version 0.70 refuses it."""
    text = compile_network_refractory_sva(_NETWORK, NetworkRefractoryInvariant("rest", 0, 1))
    module = "retina_refractory_sva"
    ports = ".aclk(aclk), .aresetn(aresetn), .frame(frame), .fired(fired)"
    assert text.endswith(
        f"endmodule\n\n`ifndef YOSYS\nbind retina {module} {module}_i ({ports});\n`endif\n"
    )


def test_two_contracts_of_one_kind_are_refused() -> None:
    """Both monitors would be modules of the same name."""
    contracts = [NetworkRefractoryInvariant("a", 0, 1), NetworkRefractoryInvariant("b", 1, 1)]
    with pytest.raises(ValueError, match="at most one contract of each kind"):
        compile_network_proof_top(_NETWORK, contracts)
