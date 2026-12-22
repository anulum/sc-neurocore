#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Install this extracted SNN Studio bundle for the current user

# The bundle carries its own interpreter, so this needs no Python on the host.
set -eu
bundle=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
exec "$bundle/runtime/bin/python3.14" -I -B -m sc_neurocore.studio.desktop.install install "$bundle"
