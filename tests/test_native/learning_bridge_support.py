# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning bridges beside real, damaged and incomplete native libraries

"""Give a test the learning bridge beside the native library it chose.

The runtime of the bridge looks for ``libautonomous_learning.so`` in its own folder when it is
imported and keeps what it found for the rest of the process. Each test therefore imports the
maintained modules as a package of its own. The bridge of the running process is never touched, so
nothing stays for later tests.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from struct import unpack_from
from types import ModuleType

from sc_neurocore._native import learning_bridge

NATIVE = Path(learning_bridge.__file__).resolve().parent
LIBRARY = "libautonomous_learning.so"

#: Admits a graphics driver that computes on the processor.
SOFTWARE_VARIABLE = "SC_NEUROCORE_WGPU_SOFTWARE"

#: ELF: the section of the symbols for other programs, and the mark of one that they do not see.
SHT_DYNSYM = 11
STV_HIDDEN = 2

#: Constructors that find no memory, and a state that the library cannot write.
NOTHING = """
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
void *create_rule(uint32_t t, float w, float a, float b) { (void)t; (void)w; (void)a; (void)b; return NULL; }
void *create_learner(float t, float r, float w) { (void)t; (void)r; (void)w; return NULL; }
void *create_online_o1_synapse(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint8_t e, uint32_t w) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)w;
    return NULL;
}
void *create_rule_layer(size_t n, uint32_t t, float w, float a, float b) {
    (void)n; (void)t; (void)w; (void)a; (void)b;
    return NULL;
}
"""
NO_STATE_SIZE = """
#include <stddef.h>
size_t get_rule_layer_state_size(const void *layer) { (void)layer; return 0; }
"""
NO_STATE = """
#include <stdbool.h>
#include <stdint.h>
bool get_rule_layer_state_mem(const void *layer, uint8_t *out) { (void)layer; (void)out; return false; }
"""

NO_WEIGHTS_TAKEN = """
#include <stdbool.h>
#include <stddef.h>
bool set_wgpu_weights(void *layer, const float *weights, size_t count) {
    (void)layer; (void)weights; (void)count;
    return false;
}
"""

#: Every function without a value answers with ``STATUS``, and a rule has no weight.
STATUS_ONLY = """
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
float get_rule_weight(const void *rule) { (void)rule; return NAN; }
uint32_t reset_rule(void *rule) { (void)rule; return STATUS; }
uint32_t step_rule(void *rule, bool pre, bool post, float reward, float dt) {
    (void)rule; (void)pre; (void)post; (void)reward; (void)dt;
    return STATUS;
}
uint32_t step_learner(void *learner, bool fired, bool pre, float reward, float dt) {
    (void)learner; (void)fired; (void)pre; (void)reward; (void)dt;
    return STATUS;
}
uint32_t set_wgpu_layer_seed(void *layer, uint32_t seed) { (void)layer; (void)seed; return STATUS; }
uint32_t step_wgpu_layer(
    void *layer, const float *pre, const float *post, const float *rewards, float dt
) {
    (void)layer; (void)pre; (void)post; (void)rewards; (void)dt;
    return STATUS;
}
uint32_t get_wgpu_weights(void *layer, float *out) { (void)layer; (void)out; return STATUS; }
uint32_t reset_wgpu_layer(void *layer) { (void)layer; return STATUS; }
"""

_numbers = count()


@contextmanager
def _without_library_variable() -> Iterator[None]:
    """Let the runtime look beside itself although the environment names a library."""
    named = os.environ.pop("SC_NEUROCORE_LIB_PATH", None)
    try:
        yield
    finally:
        if named is not None:
            os.environ["SC_NEUROCORE_LIB_PATH"] = named


def learning_beside(folder: Path, library: Path | None) -> ModuleType:
    """Import the maintained learning bridge from a folder that holds one library or none.

    Parameters
    ----------
    folder : Path
        Folder to create for the modules and the library.
    library : Path or None
        What the runtime finds under the name of the library, or ``None`` for nothing.

    Returns
    -------
    ModuleType
        The facade ``learning_bridge`` with the state that its own import gave it.
    """
    folder.mkdir()
    (folder / "__init__.py").touch()
    for module in NATIVE.glob("learning_*.py"):
        (folder / module.name).symlink_to(module)
    if library is not None:
        (folder / LIBRARY).symlink_to(library)
    name = f"learning_bridge_of_a_test_{next(_numbers)}"
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    with _without_library_variable():
        spec.loader.exec_module(package)
        return importlib.import_module(f"{name}.learning_bridge")


def forget(bridge: ModuleType) -> None:
    """Take the modules of a bridge that :func:`learning_beside` imported out of the process.

    Parameters
    ----------
    bridge : ModuleType
        The facade of that bridge.
    """
    package = bridge.__name__.partition(".")[0]
    for name in [entry for entry in sys.modules if entry.partition(".")[0] == package]:
        del sys.modules[name]


def library_without(library: Path, folder: Path, *symbols: str) -> Path:
    """Copy the library and take functions out of what it exports, as an older one lacks them.

    Parameters
    ----------
    library : Path
        The compiled learning library.
    folder : Path
        Folder for the copy.
    *symbols : str
        Names of the functions that the copy does not export.

    Returns
    -------
    Path
        The changed copy.
    """
    content = bytearray(library.read_bytes())
    # The 64-bit ELF header states where the section headers begin, their size and their number.
    (table,), (size, number) = unpack_from("<Q", content, 40), unpack_from("<HH", content, 58)
    sections = [unpack_from("<IIQQQQIIQQ", content, table + size * n) for n in range(number)]
    dynamic_symbols = next(section for section in sections if section[1] == SHT_DYNSYM)
    names = sections[dynamic_symbols[6]][4]
    hidden = set()
    for entry in range(dynamic_symbols[4], sum(dynamic_symbols[4:6]), dynamic_symbols[9]):
        start = names + unpack_from("<I", content, entry)[0]
        name = content[start : content.index(0, start)].decode()
        if name in symbols:
            content[entry + 5] = STV_HIDDEN
            hidden.add(name)
    assert hidden == set(symbols)
    older = folder / "older.so"
    older.write_bytes(content)
    return older


def faulty_library(library: Path, folder: Path, fault: str) -> Path:
    """Build a library that answers some functions wrongly and leaves the rest to the real one.

    Parameters
    ----------
    library : Path
        The compiled learning library that answers every other function.
    folder : Path
        Folder for the source and the result.
    fault : str
        C source of the functions that answer wrongly.

    Returns
    -------
    Path
        The shared library.
    """
    compiler = shutil.which("cc")
    assert compiler is not None, "a C compiler is needed to build the faulty library"
    source, built = folder / "fault.c", folder / "faulty.so"
    source.write_text(fault, encoding="utf-8")
    command = [compiler, "-shared", "-fPIC", "-Wall", "-Werror", "-o", str(built), str(source)]
    command += ["-Wl,--no-as-needed", str(library), f"-Wl,-rpath,{library.parent}"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return built
