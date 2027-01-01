#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Checksum-pinned Linux Conda audit scanners

set -euo pipefail
test "$(uname -s)" = Linux
test "$(uname -m)" = x86_64
audit_scanner_bin="${1:?Provide the scanner binary directory}"
audit_download_dir=$(mktemp -d "${TMPDIR:?Set TMPDIR to an owned directory}/conda-audit-scanners.XXXXXX")
trap 'rm -rf -- "$audit_download_dir"' EXIT
mkdir -p "$audit_scanner_bin"
# GitHub's release storage sometimes answers a hosted runner with a transient 403, which
# curl's plain --retry treats as final. Every failed answer is therefore retried; the
# pinned SHA-256 below still decides whether a download is accepted.
curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 \
  https://github.com/anchore/syft/releases/download/v1.58.0/syft_1.58.0_linux_amd64.tar.gz \
  -o "$audit_download_dir/syft.tar.gz"
printf '%s  %s\n' 8bf6b1b9f1cd0b9eaca595f8f4b45f5d2815850a5b0f78d31fac0023772d24e8 \
  "$audit_download_dir/syft.tar.gz" | sha256sum --check --status
tar -xzf "$audit_download_dir/syft.tar.gz" -C "$audit_scanner_bin" syft
curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 \
  https://github.com/anchore/grype/releases/download/v0.124.0/grype_0.124.0_linux_amd64.tar.gz \
  -o "$audit_download_dir/grype.tar.gz"
printf '%s  %s\n' eac3d7bfde660dcf286c32da3e470e1dd957fe5fe31bf4b32967587b35fb28fe \
  "$audit_download_dir/grype.tar.gz" | sha256sum --check --status
tar -xzf "$audit_download_dir/grype.tar.gz" -C "$audit_scanner_bin" grype
