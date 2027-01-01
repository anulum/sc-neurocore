# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bridge modules beside a chosen build of the core engine

"""Give a test the core-engine bridge beside the library it chose.

The bridge looks for ``libcore_engine.so`` in its own folder when it is imported and keeps what it
found for the rest of the process. Each test therefore imports the maintained module from a folder
of its own. The bridge of the running process is never touched, so nothing stays for later tests.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

from sc_neurocore._native import core_engine_bridge

#: A handle that could not be allocated.
NULL_HANDLE = """
#include <stddef.h>
#include <stdint.h>
void *lfsr_create(uint16_t seed) { (void)seed; return NULL; }
"""

#: One word more than was asked for, written and owned by the engine itself.
WORD_TOO_MANY = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
typedef uint32_t (*encoder)(void *, uint16_t, size_t, uint64_t **, size_t *);
uint32_t lfsr_encode(void *handle, uint16_t threshold, size_t length, uint64_t **out, size_t *words) {
    return ((encoder)dlsym(RTLD_NEXT, "lfsr_encode"))(handle, threshold, length + 64, out, words);
}
"""

#: The right number of words, but nowhere to read them.
NO_WORDS = """
#include <stddef.h>
#include <stdint.h>
uint32_t lfsr_encode(void *handle, uint16_t threshold, size_t length, uint64_t **out, size_t *words) {
    (void)handle; (void)threshold;
    *out = NULL;
    *words = (length + 63) / 64;
    return 0;
}
"""

#: A quotient that is announced and not there.
NO_QUOTIENT = """
#include <stddef.h>
#include <stdint.h>
uint32_t sc_cordiv_packed(
    const uint64_t *x, const uint64_t *y, size_t words, size_t length, uint64_t **out, size_t *count
) {
    (void)x; (void)y; (void)words; (void)length;
    *out = NULL;
    *count = 0;
    return 0;
}
"""


def bridge_beside(folder: Path, library: Path | None) -> ModuleType:
    """Import the maintained bridge from a folder that holds one library or none.

    Parameters
    ----------
    folder : Path
        Folder to create for the module and its library.
    library : Path or None
        What the bridge finds under the name of the engine, or ``None`` for nothing.

    Returns
    -------
    ModuleType
        The bridge with the state that its own import gave it.
    """
    folder.mkdir()
    module = folder / "core_engine_bridge.py"
    module.symlink_to(Path(core_engine_bridge.__file__).resolve())
    if library is not None:
        (folder / "libcore_engine.so").symlink_to(library)
    spec = importlib.util.spec_from_file_location("core_engine_bridge_of_a_test", module)
    assert spec is not None and spec.loader is not None
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    return bridge


def faulty_engine(folder: Path, engine: Path, fault: str) -> Path:
    """Build a library that answers one function wrongly and leaves the rest to the engine.

    Parameters
    ----------
    folder : Path
        Folder for the source and the library.
    engine : Path
        The compiled core engine that answers every other function.
    fault : str
        C source of the function that answers wrongly.

    Returns
    -------
    Path
        The shared library.
    """
    compiler = shutil.which("cc")
    assert compiler is not None, "a C compiler is needed to build the faulty engine"
    source, library = folder / "fault.c", folder / "faulty_engine.so"
    source.write_text(fault, encoding="utf-8")
    command = [compiler, "-shared", "-fPIC", "-Wall", "-Werror", "-o", str(library), str(source)]
    command += ["-Wl,--no-as-needed", str(engine), f"-Wl,-rpath,{engine.parent}", "-ldl"]
    built = subprocess.run(command, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    return library
