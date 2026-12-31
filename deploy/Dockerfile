# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CPU container image
# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.14.11

# ── Stage 1: Rust engine build ───────────────────────────────────
FROM python:${PYTHON_VERSION}-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS rust-builder

# A pipeline fails when any of its commands fails, not only the last one.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG BUILD_JOBS

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential cmake clang libclang-dev pkg-config \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

# The script checks rustup against its reviewed SHA-256 and installs the Rust of the manifest.
COPY tools/install_container_rust.sh tools/toolchain_manifest.toml /opt/rust-setup/tools/
RUN bash /opt/rust-setup/tools/install_container_rust.sh /opt/rust-setup
ENV PATH="/root/.cargo/bin:${PATH}"
ENV CMAKE_POLICY_VERSION_MINIMUM=3.5

WORKDIR /build
COPY requirements/maturin.txt ./requirements/maturin.txt
RUN pip install --no-cache-dir --require-hashes -r requirements/maturin.txt

# Root Cargo.toml is a workspace manifest; Cargo.lock pins deps.
# bridge/pyproject.toml references engine/Cargo.toml via manifest-path.
COPY Cargo.toml Cargo.lock ./
COPY engine/ ./engine/
COPY bridge/ ./bridge/
COPY README.md ./README.md

WORKDIR /build/bridge
RUN if [ -n "${BUILD_JOBS:-}" ]; then \
        export CARGO_BUILD_JOBS="${BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}"; \
    fi \
    && maturin build --release --locked --interpreter python3 \
    && ls /build/target/wheels/

# ── Stage 2: Python package build ────────────────────────────────
FROM python:${PYTHON_VERSION}-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS py-builder

ARG INSTALL_EXTRAS=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements/build.txt ./requirements/build.txt
COPY requirements/hdl.txt ./requirements/hdl.txt
COPY requirements/hub.txt ./requirements/hub.txt
COPY requirements/runtime.txt ./requirements/runtime.txt
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
# src/build_support.py packages these into the wheel and refuses to build without them.
COPY docs/api/models/ ./docs/api/models/
COPY benchmarks/bench_ann_to_snn_replay.py benchmarks/_ann_to_snn_replay_profiles.py benchmarks/_ann_to_snn_replay_measurement.py ./benchmarks/

RUN pip install --no-cache-dir --require-hashes -r requirements/build.txt \
    && pip install --no-cache-dir --require-hashes --prefix=/install -r requirements/runtime.txt
RUN case "${INSTALL_EXTRAS}" in \
      ""|"core") true ;; \
      "hdl") pip install --no-cache-dir --require-hashes --prefix=/install -r requirements/hdl.txt ;; \
      "hub"|"studio"|"studio,nir"|"nir,studio") pip install --no-cache-dir --require-hashes --prefix=/install -r requirements/hub.txt ;; \
      *) echo "Unsupported INSTALL_EXTRAS=${INSTALL_EXTRAS}; use core, hdl, hub, studio, or studio,nir" >&2; exit 64 ;; \
    esac
RUN if [ "${INSTALL_EXTRAS}" = "hdl" ]; then \
        python -c "from pathlib import Path; import sys; sys.path.insert(0, 'src'); from sc_neurocore.hdl.resources import list_baseline_primitive_rtl; assert list_baseline_primitive_rtl(); assert Path('src/sc_neurocore/hdl/primitives/sc_bitstream_encoder.v').is_file()"; \
    fi
RUN python -m build --wheel --no-isolation --outdir /tmp/sc-neurocore-wheel \
    && python -m installer --prefix=/install /tmp/sc-neurocore-wheel/*.whl

COPY --from=rust-builder /build/target/wheels/*.whl /tmp/
RUN python -m installer --prefix=/install /tmp/*.whl

# ── Stage 3: Runtime ─────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS runtime

LABEL org.opencontainers.image.title="SC-NeuroCore" \
      org.opencontainers.image.description="Universal Stochastic Computing Framework for Neuromorphic Hardware" \
      org.opencontainers.image.url="https://github.com/anulum/sc-neurocore" \
      org.opencontainers.image.source="https://github.com/anulum/sc-neurocore" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.vendor="ANULUM"

RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

COPY --from=py-builder /install /usr/local

# A numeric user lets a host or an orchestrator verify that the image does not run as root.
RUN groupadd --gid 10001 scnc \
    && useradd --create-home --uid 10001 --gid 10001 --shell /bin/bash scnc
USER 10001:10001
WORKDIR /home/scnc

# Python exits with status 1 when either import fails, which marks the container unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-c", "import sc_neurocore; import sc_neurocore_engine"]

CMD ["python3"]
