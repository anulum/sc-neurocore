# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — development container: the CI toolchain (tools/toolchain_manifest.toml) on the deploy image's base
#
# The versions are those of tools/toolchain_manifest.toml; tests/test_tools/test_devcontainer.py holds them to it.
# Every download is verified against a pinned SHA-256 before it is unpacked or run.

ARG PYTHON_VERSION=3.14.11
FROM python:${PYTHON_VERSION}-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0

# A pipeline fails when any of its commands fails, so a failed download never reaches its checksum.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG RUST_VERSION=1.101.0
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
ARG NODE_VERSION=26.15.1
ARG NODE_SHA256=382e7f8a496c242fcfa2063d23d7904cb5b0629a6cb059e26548f047511e41ae
ARG GO_VERSION=1.27.5
ARG GO_SHA256=174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang cmake curl git libclang-dev pkg-config xz-utils \
    && rm -rf /var/lib/apt/lists/*

# The development user has a fixed numeric identity; devcontainer.json starts the container as it.
RUN groupadd --gid 1000 dev \
    && useradd --create-home --uid 1000 --gid 1000 --shell /bin/bash dev
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
ENV PATH=/usr/local/cargo/bin:/usr/local/go/bin:/usr/local/node/bin:${PATH}

RUN curl --proto '=https' --tlsv1.2 -sSfo /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum --check --strict \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --no-modify-path --profile minimal \
        --default-toolchain "${RUST_VERSION}" --component rustfmt --component clippy \
    && rm /tmp/rustup-init && chmod -R a+rwX "${CARGO_HOME}" "${RUSTUP_HOME}"

RUN curl --proto '=https' --tlsv1.2 -sSfo /tmp/node.tar.xz \
        "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz" \
    && echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum --check --strict \
    && mkdir /usr/local/node && tar -xJf /tmp/node.tar.xz -C /usr/local/node --strip-components=1 \
    && rm /tmp/node.tar.xz

RUN curl --proto '=https' --tlsv1.2 -sSfLo /tmp/go.tar.gz "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" \
    && echo "${GO_SHA256}  /tmp/go.tar.gz" | sha256sum --check --strict \
    && tar -xzf /tmp/go.tar.gz -C /usr/local && rm /tmp/go.tar.gz

USER 1000:1000
WORKDIR /workspaces/sc-neurocore
