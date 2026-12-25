# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Scripts that check the masks of a design with KLayout

"""Texts of the scripts for the design rules and for the circuit in the masks.

:class:`~sc_neurocore.asic_flow.asic_flow.SignoffGenerator` puts the settings of a process in
front of them. They run beside the products of a flow and need Python and KLayout only.
"""

from __future__ import annotations

#: Beginning of both scripts; the settings of the process follow it.
CHECK_IMPORTS = """\
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from collections import Counter
"""

_HELPERS = """\


def refuse(reason):
    sys.exit("error: " + reason)


def installed(path):
    found = os.path.abspath(path.replace("$PDK_ROOT", os.environ.get("PDK_ROOT", "$PDK_ROOT")))
    if not os.path.isfile(found):
        refuse("there is no file " + found)
    return found


def digest(path):
    with open(path, "rb") as content:
        return hashlib.sha256(content.read()).hexdigest()


def threads():
    asked = os.environ.get("THREADS", "max")
    return str(os.cpu_count()) if asked == "max" else asked


def klayout(script, settings):
    command = ["klayout", "-b", "-r", script]
    for name, value in settings.items():
        command += ["-rd", name + "=" + value]
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL).returncode
    except FileNotFoundError:
        refuse("klayout is not installed")


for old in (DATABASE, REPORT):
    if os.path.exists(old):
        os.remove(old)
"""

#: The design rules: needs TOP, DECK, SETTINGS, the names of the settings, EXPECTED_RULES
#: and LEFT_OUT.
CHECK_RULES = (
    """\
MASKS = TOP + ".gds"
DATABASE = "drc_" + TOP + ".lyrdb"
REPORT = "drc_" + TOP + ".txt"
"""
    + _HELPERS
    + """\


def unit_nm(path):
    # The rules round their limits to the database unit, so a coarse one would hide faults.
    with open(path, "rb") as masks:
        while True:
            head = masks.read(4)
            length, kind = struct.unpack(">HH", head) if len(head) == 4 else (0, 0)
            data = masks.read(length - 4) if length > 4 else b""
            if kind == 0x0305 and len(data) == 16:
                fraction = int.from_bytes(data[9:], "big") / 2.0**56
                return fraction * 16.0 ** ((data[8] & 127) - 64) * 1e9
            if length < 4:
                refuse(path + " is not a GDSII file")


masks, deck = installed(MASKS), installed(DECK)
unit = unit_nm(masks)
if abs(unit - 1.0) > 1e-9:
    refuse("%s is drawn in steps of %g nm, the rules are written for 1 nm" % (MASKS, unit))

SETTINGS[MASKS_SETTING] = masks
SETTINGS[REPORT_SETTING] = os.path.abspath(DATABASE)
SETTINGS[TOP_SETTING] = TOP
SETTINGS[THREADS_SETTING] = threads()
ended = klayout(deck, SETTINGS)
if ended:
    refuse("the rule deck ended with %d, so the masks are not checked" % ended)
if not os.path.isfile(DATABASE):
    refuse("the rule deck wrote no report")
try:
    found = ElementTree.parse(DATABASE).getroot()
except ElementTree.ParseError as fault:
    refuse("the report of the rule deck is damaged: %s" % fault)
if found.findtext("top-cell") != TOP:
    refuse("the rule deck checked the cell %s" % found.findtext("top-cell"))
rules = [name.text for name in found.iterfind("categories/category/name")]
skipped = [name for name in EXPECTED_RULES if name not in rules]
if skipped or not rules:
    refuse("the rule deck did not check " + (", ".join(skipped) or "any rule"))

broken = Counter()
for item in found.iterfind("items/item"):
    broken[item.findtext("category").strip("'")] += int(item.findtext("multiplicity"))
total = sum(broken.values())
lines = ["rules_checked %d" % len(rules), "rules_broken %d" % len(broken)]
lines += ["violations %d" % total]
lines += ["violation %s %d" % entry for entry in sorted(broken.items())]
lines += ["masks_sha256 " + digest(masks), "deck_sha256 " + digest(deck)]
lines += ["left_out " + LEFT_OUT]
with open(REPORT, "w", encoding="utf-8") as report:
    report.write("\\n".join(lines) + "\\n")
print("\\n".join(lines))
if broken:
    refuse("%d violations of %s" % (total, ", ".join(sorted(broken))))
"""
)

#: Reads the result of a comparison deck inside KLayout and writes it as JSON.
READ_COMPARISON = """\
import json

import pya

STATUS = pya.NetlistCrossReference
AGREES = (STATUS.Match, STATUS.MatchWithWarning)


def named(one):
    return one.expanded_name() if hasattr(one, "expanded_name") else one.name if one else None


def differing(pairs):
    return [[named(one.first()), named(one.second())] for one in pairs if one.status() not in AGREES]


comparison = pya.LayoutVsSchematic()
comparison.read(database)
found = comparison.xref()
circuits = list(found.each_circuit_pair())
result = {
    "klayout": pya.Application.instance().version(),
    "compared": [[named(one.first()), named(one.second())] for one in circuits],
    "differing": differing(circuits),
}
for one in circuits:
    if one.second() and one.second().name.upper() == top.upper():
        parts, nets = list(found.each_subcircuit_pair(one)), list(found.each_net_pair(one))
        result["parts"], result["nets"] = len(parts), len(nets)
        result["open_parts"], result["open_nets"] = len(differing(parts)), differing(nets)
        ports = found.each_pin_pair(one)
        result["ports"] = [[named(pin.first()), named(pin.second())] for pin in ports]
with open(output, "w", encoding="utf-8") as written:
    json.dump(result, written)
"""

#: The circuit: needs TOP, DECK, CELLS, DEVICES, UNSEEN, MARKERS, SETTINGS, the names of the settings
#: and LEFT_OUT, and a folder for its own files as argument.
COMPARE_CIRCUITS = (
    """\
MASKS, NETLIST = TOP + ".gds", TOP + "_final.cdl"
DATABASE, REPORT = "lvs_" + TOP + ".lvsdb", "lvs_" + TOP + ".txt"
FOLDER = sys.argv[1]
"""
    + _HELPERS
    + """\


def circuits(path):
    # Each circuit with its ports and its statements. A line that begins with + goes on.
    statements, found, inside = [], {}, None
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("+") and statements:
                statements[-1] += line[1:].split()
            elif line.strip() and not line.startswith("*"):
                statements.append(line.split())
    for words in statements:
        kind = words[0].lower()
        if kind == ".subckt" and len(words) > 1:
            if words[1] in found:
                refuse("%s describes the circuit %s twice" % (path, words[1]))
            inside = []
            found[words[1]] = words[2:], inside
        elif kind == ".ends":
            inside = None
        elif inside is not None:
            inside.append(words)
    if inside is not None:
        refuse(path + " ends inside a circuit")
    return found


def number(cell, text):
    parts = re.fullmatch(r"([-+]?[0-9.]+(?:e[-+]?[0-9]+)?)([a-z]?)", text.lower())
    scale = {"": 1.0, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3}
    if not parts or parts[2] not in scale:
        refuse("the cell %s holds the number %s" % (cell, text))
    return float(parts[1]) * scale[parts[2]]


def device(cell, words):
    # The deck knows a device by another letter, model and unit than the cell library.
    plain = [word for word in words if "=" not in word]
    if plain[-1] not in DEVICES:
        refuse("the process does not describe the device %s of the cell %s" % (plain[-1], cell))
    letter, model, sizes = DEVICES[plain[-1]]
    line = [letter + words[0], *plain[1:-1], model]
    for word in words:
        name, given, value = word.partition("=")
        if given and name not in sizes:
            refuse("the process does not describe %s of the device %s" % (name, plain[-1]))
        if given:
            line.append("%s=%.12g" % (sizes[name][0], number(cell, value) * sizes[name][1]))
    return " ".join(line)


def told_apart(circuit, names):
    # The deck takes capital and small letters for the same.
    known = {}
    for name in names:
        if known.setdefault(name.upper(), name) != name:
            words = (circuit, known[name.upper()], name)
            refuse("the deck would take these nets of %s for one: %s and %s" % words)


def netlist(path):
    # The circuit of the design with those of its cells, as the deck reads them.
    library, written = circuits(installed(CELLS)), circuits(path)
    if TOP not in written:
        refuse("%s holds no circuit %s" % (path, TOP))
    ports, parts = written[TOP]
    told_apart(TOP, [net for words in parts for net in words[1:-1]] + ports)
    lines, used, left_out = [], {}, Counter()
    for words in parts:
        cell, nets = words[-1], words[1:-1]
        if not words[0].upper().startswith("X") or cell not in library:
            refuse("the cell library holds no circuit %s" % cell)
        pins, devices = library[cell]
        devices = [one for one in devices if not set(UNSEEN).intersection(one)]
        if len(pins) != len(nets):
            refuse("%s has %d nets for %d ports of %s" % (words[0], len(nets), len(pins), cell))
        if devices:
            used[cell] = pins, devices
            lines.append(" ".join(words))
        else:
            left_out[cell] += 1
    if not lines:
        refuse(path + " names no cell that the deck could compare")
    text = []
    for cell, (pins, devices) in sorted(used.items()):
        told_apart(cell, pins + [net for words in devices for net in words[1:] if "=" not in net])
        body = [device(cell, words) for words in devices]
        text += [" ".join([".SUBCKT", cell, *pins]), *body, ".ENDS"]
    text += [" ".join([".SUBCKT", TOP, *ports]), *lines, ".ENDS"]
    with open(os.path.join(FOLDER, "netlist.cir"), "w", encoding="utf-8") as output:
        output.write("\\n".join(text) + "\\n")
    return output.name, ports, len(lines), left_out


def numbers(layer, purpose):
    return struct.pack(">HHhHHh", 6, 0x0D02, layer, 6, 0x0E02, purpose)


def drawing(path):
    # The masks as the deck sees them. It joins nets of the same name, so each name of the
    # design stays once: then a net that is drawn in two pieces is found. MARKERS says which
    # marker of the cell library the deck expects on another layer.
    with open(path, "rb") as masks:
        content = masks.read()
    copies = {numbers(*library): numbers(*deck) for library, deck in MARKERS}
    kept, element, design, names, place, kind = [], None, False, set(), 0, 0
    while kind != 0x0400:
        head = content[place : place + 4]
        length, kind = struct.unpack(">HH", head) if len(head) == 4 else (0, 0)
        record, place = content[place : place + length], place + length
        if length < 4 or len(record) < length:
            refuse(MASKS + " is not a GDSII file, or it is cut off")
        if kind == 0x0606:
            design = record[4:].rstrip(b"\\0").decode() == TOP
        if kind in (0x0800, 0x0900, 0x0C00, 0x2D00):
            element = []
        if element is None:
            kept.append(record)
            continue
        element.append(record)
        if kind != 0x1100:
            continue
        name = next((part for part in element if part[2:4] == b"\\x19\\x06"), None)
        if not (design and name in names):
            kept += element
        if design and name:
            names.add(name)
        # The numbers of layer and purpose stand next to each other.
        shape = b"".join(element)
        kept += [shape.replace(old, new) for old, new in copies.items() if old in shape]
        element = None
    with open(os.path.join(FOLDER, "masks.gds"), "wb") as output:
        output.write(b"".join(kept))
    return output.name


masks, circuit, deck = installed(MASKS), installed(NETLIST), installed(DECK)
prepared, ports, parts, left_out = netlist(circuit)
SETTINGS[MASKS_SETTING] = drawing(masks)
SETTINGS[NETLIST_SETTING] = prepared
SETTINGS[REPORT_SETTING] = os.path.abspath(DATABASE)
SETTINGS[TOP_SETTING] = TOP
if THREADS_SETTING:
    SETTINGS[THREADS_SETTING] = threads()
ended = klayout(deck, SETTINGS)
if not os.path.isfile(DATABASE):
    refuse("the comparison deck ended with %d and wrote no result" % ended)
answer = os.path.join(FOLDER, "answer.json")
settings = {"database": os.path.abspath(DATABASE), "top": TOP, "output": answer}
if klayout(os.path.join(FOLDER, "read.py"), settings) or not os.path.isfile(answer):
    refuse("the result of the comparison deck cannot be read")
with open(answer, encoding="utf-8") as content:
    found = json.load(content)
if "parts" not in found:
    refuse("the comparison deck did not compare the circuit " + TOP)

lines = ["difference circuit %s %s" % tuple(pair) for pair in found["differing"]]
lines += ["difference net %s %s" % tuple(pair) for pair in found["open_nets"]]
swapped = [pair for pair in found["ports"] if len({str(name).upper() for name in pair}) > 1]
lines += ["difference port %s %s" % tuple(pair) for pair in swapped]
if not lines:
    if ended:
        refuse("the comparison deck ended with %d, although it states no difference" % ended)
    if (found["parts"], len(found["ports"])) != (parts, len(ports)):
        words = (found["parts"], parts, len(found["ports"]), len(ports))
        refuse("the deck compared %d of %d cells and %d of %d ports" % words)
differences = len(lines) + found["open_parts"]
counts = [("differences", differences), ("circuits_compared", len(found["compared"]))]
counts += [("cells_compared", found["parts"]), ("nets_compared", found["nets"])]
counts += [("ports_compared", len(found["ports"]))]
lines = ["%s %d" % entry for entry in counts] + lines
lines += ["not_compared %s %d" % entry for entry in sorted(left_out.items())]
lines += ["masks_sha256 " + digest(masks), "netlist_sha256 " + digest(circuit)]
lines += ["cells_sha256 " + digest(installed(CELLS)), "deck_sha256 " + digest(deck)]
lines += ["tool " + found["klayout"], "left_out " + LEFT_OUT]
with open(REPORT, "w", encoding="utf-8") as report:
    report.write("\\n".join(lines) + "\\n")
print("\\n".join(lines))
if differences:
    refuse("the masks and the netlist differ (differences: %d)" % differences)
"""
)
