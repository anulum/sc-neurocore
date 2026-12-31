#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Native Studio application and exact coverage

set -eo pipefail

files=(
  src/sc_neurocore/studio/desktop/{__main__,window,webview,rendering}.py
  studio/desktop/tests/{conftest,native_dialog_controller,test_entry,test_rendering}.py
  studio/desktop/tests/test_{window,webview,downloads,window_downloads,window_cleanup,window_configuration}.py
)
ruff check "${files[@]}"
ruff check --isolated --config 'lint.pydocstyle.convention = "numpy"' \
  --select D,E902 --ignore-noqa --no-cache "${files[@]}"
ruff format --check "${files[@]}"
mypy --strict --explicit-package-bases "${files[@]}"
namespace="$RUNNER_TEMP/studio-native"
mkdir -p "$namespace"/{home,tmp,config,data,state,cache,runtime}
chmod 700 "$namespace/runtime"
export HOME="$namespace/home" TMPDIR="$namespace/tmp"
export XDG_CONFIG_HOME="$namespace/config" XDG_DATA_HOME="$namespace/data"
export XDG_STATE_HOME="$namespace/state" XDG_CACHE_HOME="$namespace/cache"
export XDG_RUNTIME_DIR="$namespace/runtime"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$namespace/runtime/private-bus"
# Start Qt once outside pytest, whose capture loses the message of a Qt abort,
# so a missing platform library or plugin is named in the log before the suite runs.
xcb_plugin="$(python -c 'import pathlib, PySide6
print(pathlib.Path(PySide6.__file__).parent / "Qt/plugins/platforms/libqxcb.so")')"
ldd "$xcb_plugin" | grep 'not found' || true
QT_DEBUG_PLUGINS=1 xvfb-run -a --server-args='-screen 0 1600x1100x24' python -c \
  'import sc_neurocore.studio.desktop.runtime
from PySide6.QtWidgets import QApplication
print("Qt platform:", QApplication([]).platformName())'
tests=(studio/desktop/tests/test_{window,webview,downloads,window_downloads,window_cleanup}.py
  studio/desktop/tests/test_{window_configuration,entry,rendering}.py)
xvfb-run -a --server-args='-screen 0 1600x1100x24' \
  python -m coverage run -m pytest -q "${tests[@]}" --basetemp="$namespace/pytest"
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine --keep "$namespace"
python -m coverage report --show-missing
# The union counts statements under the repository's own configuration, and coverage does
# not combine them with the branch data above, so the short run is repeated.
unset COVERAGE_RCFILE
mkdir -p "$RUNNER_TEMP/studio-window-union"
COVERAGE_FILE="$RUNNER_TEMP/studio-window-union/.coverage.studio-window" \
  SC_NEUROCORE_SOURCE_ROOT="$GITHUB_WORKSPACE" \
  xvfb-run -a --server-args='-screen 0 1600x1100x24' \
  python -m coverage run -m pytest -q "${tests[@]}" --basetemp="$namespace/pytest-union"
