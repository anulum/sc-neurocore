#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust for the containers that build the engine

# cibuildwheel runs this once in each container, before the first build (tools/cibuildwheel.toml). The
# container images (deploy/Dockerfile, deploy/Dockerfile.gpu) and the UpCloud benchmark scripts use it too.
# rustup counts only if it is the reviewed file; it then checks what it installs itself. The Rust
# version is the one that tools/toolchain_manifest.toml sets for every workflow.
set -euo pipefail

project=${1:?usage: install_container_rust.sh PROJECT}
rustup=1.29.4
machine=$(uname -m)
case "$machine" in
  x86_64) digest=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13 ;;
  aarch64) digest=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125 ;;
  *)
    echo "no reviewed rustup for $machine" >&2
    exit 1
    ;;
esac
stable=$(sed -n '/^\[rust\]$/,/^\[/s/^stable = "\([0-9.]*\)"$/\1/p' "$project/tools/toolchain_manifest.toml")
[ -n "$stable" ] || {
  echo "tools/toolchain_manifest.toml sets no stable Rust" >&2
  exit 1
}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location --retry 3 \
  --connect-timeout 20 --max-time 120 --output "$work/rustup-init" \
  "https://static.rust-lang.org/rustup/archive/$rustup/$machine-unknown-linux-gnu/rustup-init"
echo "$digest  $work/rustup-init" | sha256sum --check --strict
chmod +x "$work/rustup-init"
"$work/rustup-init" -y --no-modify-path --profile minimal --default-toolchain "$stable"
"$HOME/.cargo/bin/rustc" --version
