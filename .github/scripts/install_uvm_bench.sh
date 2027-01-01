#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Put Verilator and the UVM library into a folder, each checked before use
#
# usage: install_uvm_bench.sh TARGET
# Verilator is the build of conda-forge, held to its SHA-256; the library is one commit of
# Accellera's repository. The workflow uvm-bench.yml states both, and
# tools/toolchain_manifest.toml holds the same answers.
set -euo pipefail

target=$1
: "${UVM_VERILATOR_BUILD:?}" "${UVM_VERILATOR_SHA256:?}" "${UVM_LIBRARY_COMMIT:?}"
mkdir -p "$target"

archive=$target/verilator.conda
curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --retry-all-errors \
  "https://conda.anaconda.org/conda-forge/linux-64/$UVM_VERILATOR_BUILD.conda" -o "$archive"
echo "$UVM_VERILATOR_SHA256  $archive" | sha256sum --check --strict
python3 -I -m zipfile -e "$archive" "$target/parts"
mkdir "$target/verilator"
zstd -dc "$target/parts/pkg-$UVM_VERILATOR_BUILD.tar.zst" | tar -xf - -C "$target/verilator"
# The build names the compiler of a conda environment; take the one of this system.
sed -i -E 's/^(CXX|LINK) = .*/\1 = g++/; s/^AR = .*/AR = ar/' \
  "$target/verilator/share/verilator/include/verilated.mk"

git init -q "$target/uvm"
git -C "$target/uvm" fetch -q --depth 1 https://github.com/accellera-official/uvm-core \
  "$UVM_LIBRARY_COMMIT"
git -C "$target/uvm" -c advice.detachedHead=false checkout -q FETCH_HEAD
test "$(git -C "$target/uvm" rev-parse HEAD)" = "$UVM_LIBRARY_COMMIT"
