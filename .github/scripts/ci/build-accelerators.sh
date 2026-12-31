#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Build accelerator backends (Go + Mojo)

set -eo pipefail

MOJO_BIN="$RUNNER_TEMP/sc-neurocore-mojo-bin/mojo"
test -x "$MOJO_BIN"
"$MOJO_BIN" --version
# Build a Go c-shared library in a temporary folder and copy only the library
# beside its source: cgo also writes a C header beside its output, and the
# tracked header beside the source is a committed ABI that tests pin byte for byte.
go_cshared() {
  local dir="$1" lib="$2" out
  shift 2
  out="$(mktemp -d)"
  ( cd "$dir" && go build -buildmode=c-shared -o "$out/$lib" "$@" )
  cp "$out/$lib" "$dir/$lib"
  rm -rf "$out"
}
REQUIRED=theta,dpi_neuron,quadratic_if,perfect_integrator,lapicque,expif,adex,sigmoid_rate,mcculloch_pitts,iqif,coba_lif,poisson,escape_rate,lgssm,ermentrout_kopell_pop,ermentrout_kopell_map,izhikevich2007,resonate_and_fire,adaptive_threshold_if,alpha,aihara_map,sc_chaotic_map,nagumo_sato_map,sc_adaptive_threshold_map,mat,sc_resetting_mat,benda_herz,sc_stochastic_rate_adaptation,rulkov_map,sc_upward_crossing_rulkov_map,wilson_cowan,wong_wang,jansen_rit,rk4_neurons,adc_to_spike,mixed_dense,dcls_tent,amari_field,brunel_wang,compte_wm,energy_lif,sc_normalized_energy_lif,non_resetting_lif,sc_non_resetting_adaptive_lif,sigma_delta,sc_sigma_delta_accumulator,mckean,cortical_column
python tools/build_accel_backends.py --language go --require "$REQUIRED"
python tools/build_accel_backends.py --language mojo --require "$REQUIRED" --mojo-command "$MOJO_BIN"

# Self-contained backends live in accel/<lang>/<model>/ and locate their
# library with a Path(__file__).resolve().parent / "lib<model>.so" loader.
# build_accel_backends.py recognises _ACCEL_ROOT-anchored loaders, direct
# ctypes.CDLL(Path(__file__).with_name(...)) calls and open_native_kernel(...),
# but not a loader that keeps the path in a variable. Those are named here.
# partition is built too: without libpartition.so the chiplet Go/Mojo KL-refine
# load paths never execute and the "Chiplet hierarchical partitioner exact
# coverage" step (--fail-under=100 on chiplet/hierarchical*.py) drops to 94%.
for model in partition; do
  go_cshared "src/sc_neurocore/accel/go/${model}" "lib${model}.so" .
  # --target-cpu x86-64-v3 keeps this explicit build within the same portable ISA
  # baseline as tools/build_accel_backends.py, so it cannot emit AVX-512 that SIGILLs
  # on a runner without AVX-512F. The drift gate below enforces this on every library.
  ( cd "src/sc_neurocore/accel/mojo/${model}" \
      && "$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 -o "lib${model}.so" "${model}.mojo" )
done
go_cshared src/sc_neurocore/accel/go/neurons/mckean libsc_triangular_mckean.so mckean.go
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/neurons/libsc_triangular_mckean.so \
  src/sc_neurocore/accel/mojo/neurons/sc_triangular_mckean.mojo
go_cshared src/sc_neurocore/accel/go/neurons/wilson_hr libwilsonhr.so wilson_hr.go
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/neurons/libwilsonhr.so \
  src/sc_neurocore/accel/mojo/neurons/wilson_hr.mojo
go_cshared src/sc_neurocore/accel/go/neurons/cazelles_map libcazelles.so cazelles_map.go
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/neurons/libcazelles.so \
  src/sc_neurocore/accel/mojo/neurons/cazelles_map.mojo
go_cshared src/sc_neurocore/accel/go/neurons/sc_resetting_wilson_hr \
  libsc_resetting_wilson_hr.so sc_resetting_wilson_hr.go
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/neurons/libsc_resetting_wilson_hr.so \
  src/sc_neurocore/accel/mojo/neurons/sc_resetting_wilson_hr.mojo
( cd src/sc_neurocore/accel/mojo/sc_compte_wm_network \
    && "$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
      -o libsc_compte_wm_network.so sc_compte_wm_network.mojo )

# Analysis and network parity suites are part of the aggregate coverage
# authority. Build their real C-ABI lanes so those suites exercise native
# dispatch instead of silently collecting as optional skips.
for model in gamma_oscillation phi dimensionality gpfa sorting_quality topology; do
  go_cshared "src/sc_neurocore/accel/go/${model}" "lib${model}.so" "${model}.go"
done
for kernel in gamma_oscillation dimensionality gpfa sorting_quality; do
  "$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
    -o "src/sc_neurocore/accel/mojo/kernels/lib${kernel}.so" \
    "src/sc_neurocore/accel/mojo/kernels/${kernel}.mojo"
done
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/kernels/libphi.so \
  src/sc_neurocore/accel/mojo/kernels/phi_estimation.mojo
"$MOJO_BIN" build --emit shared-lib --target-cpu x86-64-v3 \
  -o src/sc_neurocore/accel/mojo/math/libtopology.so \
  src/sc_neurocore/accel/mojo/math/topology.mojo
