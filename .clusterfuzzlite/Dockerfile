# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ClusterFuzzLite builder: the OSS-Fuzz Rust image with the repository's pinned fuzzing nightly

FROM gcr.io/oss-fuzz-base/base-builder-rust@sha256:f60111916a200cfa7ec392ffbb2ae38aabbfa56128882ca3963188e1fae98da3
# The targets are built with the nightly fuzz.yml pins, not the image's own, so a target that builds in one
# fuzzing lane builds in the other.
RUN rustup toolchain install nightly-2026-12-06 --profile minimal
COPY . $SRC/sc-neurocore
WORKDIR $SRC/sc-neurocore
COPY .clusterfuzzlite/build.sh $SRC/
