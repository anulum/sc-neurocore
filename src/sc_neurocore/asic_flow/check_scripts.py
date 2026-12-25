# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Scripts that check a design with KLayout and OpenSTA

"""Texts of the scripts for design rules, for the circuit in the masks, and for crossings.

:class:`~sc_neurocore.asic_flow.asic_flow.SignoffGenerator` and
:class:`~sc_neurocore.asic_flow.asic_flow.CDCCheckGenerator` put the settings of a design and
its process in front of them. They run beside the products of a flow. The first two need
Python and KLayout, the last one OpenSTA.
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

#: The crossings between clocks, for OpenSTA. Needs the linked netlist and the variables
#: clocks, gray_coded, held, independent and report.
CHECK_CROSSINGS = """\
proc refuse {reason} {
    puts stderr "error: $reason"
    exit 1
}
proc names {objects} { return [lsort -unique [lmap one $objects {get_full_name $one}]] }
proc cell_of {pin} { return [string range $pin 0 [string last / $pin]-1] }
proc outputs {cell} { return [get_pins -of_objects [get_cells $cell] -filter direction==output] }
# The nets at the outputs of a register say more than the name of its cell. OpenSTA gives NULL
# for an open output.
proc output {register} {
    set nets [get_nets -of_objects [outputs $register]]
    set nets [names [lsearch -all -inline -exact -not $nets NULL]]
    return [expr {[llength $nets] ? [join $nets ,] : $register}]
}
# Only buffers and inverters pass a signal on without a glitch. A cell without an output passes
# nothing on.
proc has_logic {cells} {
    foreach cell $cells {
        set name [get_full_name $cell]
        if {[dict exists $::moment $name] || ![llength [outputs $name]]} { continue }
        set kind [get_property $cell liberty_cell]
        if {![get_property $kind is_buffer] && ![get_property $kind is_inverter]} { return 1 }
    }
    return 0
}
# The register that alone reads this one in the same clock, as data, or nothing
proc only_reader {register} {
    set pin [lindex [dict get $::ends $register] 0]
    if {[llength [dict get $::ends $register]] != 1 || [role $pin] ne "data"} { return "" }
    if {[dict get $::domain [cell_of $pin]] ne [dict get $::domain $register]} { return "" }
    if {[has_logic [get_fanout -from [outputs $register] -flat -only_cells]]} { return "" }
    return [cell_of $pin]
}
# What keeps a register from settling before the next one takes its value, or nothing. A
# latch passes on what it reads until it closes.
proc pair_fault {register next} {
    if {$next in $::latches} { return "a latch follows it" }
    set moments [list [dict get $::moment $register] [dict get $::moment $next]]
    if {$register in $::latches && [lsort $moments] ne {fall rise}} {
        return "it is a latch that can be open when the next register takes its value"
    }
    return ""
}
# What an input does in its cell: data, reset, or switch for one that a clock depends on. A
# port has no role.
proc role {pin} { return [expr {[dict exists $::roles $pin] ? [dict get $::roles $pin] : ""}] }
# The registers and switches of clocks whose output reaches a pin or port
proc sources {pin} {
    return [expr {[dict exists $::reached_from $pin] ? [dict get $::reached_from $pin] : {}}]
}
proc same_clock {from pin} {
    return [expr {[dict get $::domain $from] eq [dict get $::domain [cell_of $pin]]}]
}
proc foreign {pin} {
    return [lmap from [sources $pin] {if {[same_clock $from $pin]} { continue }; set from}]
}
# The register pins and ports where the signal of a pin starts. A constant starts at the pin.
proc starts {pin} {
    set found [names [get_fanin -to [get_pins $pin] -flat -startpoints_only]]
    return [lsearch -all -inline -exact -not $found $pin]
}
proc logic_before {pin} {
    return [has_logic [get_fanin -to [get_pins $pin] -flat -only_cells]]
}
# Whether these registers can pass on a glitch. A latch does while it is open. The tool lets
# a value arrive after that moment, so the half of the cycle makes no difference. What
# switches the clock of a latch is not a value that the latch passes on.
proc can_glitch {registers} {
    set seen {}
    while {[llength $registers]} {
        set registers [lassign $registers register]
        if {$register ni $::latches || $register in $seen} { continue }
        lappend seen $register
        foreach pin [dict get $::pins $register] {
            if {[role $pin] eq "switch"} { continue }
            if {[logic_before $pin]} { return 1 }
            lappend registers {*}[sources $pin]
        }
    }
    return 0
}
# What is wrong with a data pin that another clock reaches, or nothing
proc data_fault {pin} {
    if {[llength [starts $pin]] != 1} { return "more than one signal feeds it" }
    if {[logic_before $pin]} { return "logic lies before it" }
    if {[can_glitch [foreign $pin]]} { return $::glitch }
    set next [only_reader [cell_of $pin]]
    if {$next eq ""} { return "no second register follows it" }
    return [pair_fault [cell_of $pin] $next]
}
# The place of a register in a chain that a reset clears and a constant fills, from 1 on
proc place_in_chain {register reset} {
    set seen {}
    while {$register ni $seen} {
        lappend seen $register
        set data {}
        foreach pin [dict get $::pins $register] {
            switch [role $pin] {
                data { lappend data {*}[starts $pin] }
                reset { if {[foreign $pin] ne $reset} { return 0 } }
            }
        }
        if {![llength $data]} { return [llength $seen] }
        set before [cell_of [lindex $data 0]]
        if {[llength $data] != 1 || ![dict exists $::moment $before]} { return 0 }
        if {[pair_fault $before $register] ne ""} { return 0 }
        set register $before
    }
    return 0
}
proc reset_fault {pin} {
    if {[logic_before $pin]} { return "logic lies before its reset" }
    if {[can_glitch [foreign $pin]]} { return $::glitch }
    set register [cell_of $pin]
    set reset [foreign $pin]
    set place [place_in_chain $register $reset]
    set next [only_reader $register]
    if {$place > 1} { return "" }
    if {$place == 1 && $next ne "" && [place_in_chain $next $reset] == 2} { return "" }
    return "its reset is released by another clock"
}
# The patterns of this kind that fit the outputs of the registers before a crossing, the first
# one for each register, or nothing when no pattern fits one of them
proc stated {kind registers} {
    set found {}
    foreach register $registers {
        set fitting [lmap pattern [set ::$kind] {
            if {![string match $pattern [output $register]]} { continue }
            set pattern
        }]
        if {![llength $fitting]} { return {} }
        lappend found [lindex $fitting 0]
    }
    set found [lsort -unique $found]
    foreach pattern $found { dict incr ::used [list $kind $pattern] }
    return $found
}
# Whether a pin or port takes over the signals that a register carries. A synchroniser makes
# a new signal of them, but a held value is read as it is.
proc goes_on {from pin} {
    return [expr {[role $pin] eq "" || [dict exists $::kept $pin] || [same_clock $from $pin]}]
}
# The synchronised signals that the registers before a pin or port carry on
proc carried {pin} {
    set found {}
    foreach from [sources $pin] {
        if {![goes_on $from $pin]} { continue }
        if {[dict exists $::carries $from]} { lappend found {*}[dict get $::carries $from] }
    }
    return $found
}
# The signals without those that crossed as the reset of a clock
proc without_resets {signals} {
    return [lmap signal $signals {if {[role $signal] eq "reset"} { continue }; set signal}]
}
# For each clock, its signals here when they may have changed together: they arrive in
# different cycles. Bits of one Gray code do not change together, but one that crossed twice
# can differ from itself.
proc disagreements {signals} {
    set found {}
    foreach clock $::clocks {
        set bits {}
        set codes {}
        foreach signal [lsort -unique $signals] {
            lassign [dict get $::crossed $signal] from bit code independent
            if {$from ne $clock} { continue }
            lappend bits $bit
            if {$independent eq ""} { lappend codes $code }
        }
        set twice [expr {[llength [lsort -unique $bits]] < [llength $bits]}]
        set one_code [expr {[llength [lsort -unique $codes]] == 1 && "" ni $codes}]
        if {$twice || ([llength $codes] > 1 && !$one_code)} {
            lappend found [join [lsort $bits] ,]
        }
    }
    return $found
}

set glitch "its source is a latch that can pass on a glitch"
set domain [dict create]
set pins [dict create]
set roles [dict create]
set moment [dict create]
set latches {}
foreach clock $clocks {
    if {[llength [get_ports -quiet $clock]] != 1} { refuse "the design has no port $clock" }
    create_clock -name $clock -period 1 [get_ports $clock]
}
foreach clock $clocks {
    foreach register [names [all_registers -clock $clock -cells]] {
        if {[dict exists $domain $register]} {
            refuse "[output $register] has the clocks [dict get $domain $register] and $clock"
        }
        dict set domain $register $clock
        dict set pins $register {}
        dict set moment $register unknown
    }
    foreach pin [names [all_registers -clock $clock -data_pins]] { dict set roles $pin data }
    foreach pin [names [all_registers -clock $clock -async_pins]] { dict set roles $pin reset }
    lappend latches {*}[names [all_registers -clock $clock -level_sensitive -cells]]
    # A register takes its value at an edge of its clock, a latch at the one that closes it.
    # The edge stays unknown behind a gate that can invert the clock.
    foreach {edge other} {rise fall fall rise} {
        foreach register [names [all_registers -${edge}_clock $clock -edge_triggered -cells]] {
            dict set moment $register $edge
        }
        foreach latch [names [all_registers -${edge}_clock $clock -level_sensitive -cells]] {
            dict set moment $latch $other
        }
    }
}
dict for {pin role} $roles { dict lappend pins [cell_of $pin] $pin }
foreach register [names [all_registers -cells]] {
    if {![dict exists $domain $register]} {
        refuse "[output $register] has none of the stated clocks"
    }
}
if {![dict size $domain]} { refuse "the design has no register" }
set registers [dict size $domain]

# Find every input and port that a register reaches. In a cell that switches a clock its
# signal ends, and goes on with the clock.
set clocked [dict create]
foreach clock $clocks {
    foreach cell [names [get_fanout -from [get_ports $clock] -flat -only_cells]] {
        dict lappend clocked $cell $clock
    }
}
set ends [dict create]
set reached_from [dict create]
set waiting [dict keys $domain]
while {[llength $waiting]} {
    set waiting [lassign $waiting from]
    dict set ends $from {}
    foreach pin [names [get_fanout -from [outputs $from] -flat -endpoints_only]] {
        set cell [cell_of $pin]
        if {[role $pin] eq "" && $cell ne "" && [llength [get_cells -quiet $cell]]} {
            # An open output reads nothing, nor does a cell without one
            if {[get_property [get_pins $pin] direction] eq "output" || ![llength [outputs $cell]]} {
                continue
            }
            if {![dict exists $clocked $cell] || [llength [dict get $clocked $cell]] != 1
                    || ([dict exists $moment $cell]
                        && ![get_property [get_pins $pin] is_register_clock])} {
                refuse "the library does not say what $pin does"
            }
            dict set roles $pin switch
            dict lappend pins $cell $pin
            if {![dict exists $domain $cell]} {
                dict set domain $cell [dict get $clocked $cell]
                lappend waiting $cell
            }
        }
        dict lappend ends $from $pin
        dict lappend reached_from $pin $from
    }
}

array set count {crossings 0 synchronised 0 held 0 unsafe 0 converging 0}
set lines {}
set used [dict create]
set kept [dict create]
set crossed [dict create]
set carries [dict create]
dict for {register its_pins} $pins {
    foreach pin $its_pins {
        set foreign [foreign $pin]
        if {![llength $foreign]} { continue }
        incr count(crossings)
        if {[role $pin] ne "reset" && [stated held $foreign] ne ""} {
            incr count(held)
            dict set kept $pin 1
            continue
        }
        switch [role $pin] {
            data { set fault [data_fault $pin] }
            reset { set fault [reset_fault $pin] }
            switch { set fault "another clock switches its clock" }
        }
        if {$fault ne ""} {
            incr count(unsafe)
            set from [join [lmap one $foreign {output $one}] ,]
            lappend lines "fault [output $register] from $from: $fault"
            continue
        }
        incr count(synchronised)
        # Every register of a chain has the reset, but it is one signal
        if {[role $pin] eq "reset" && [place_in_chain $register $foreign] > 1} { continue }
        dict set crossed $pin [list [dict get $domain $foreign] [output $foreign] \\
            [stated gray_coded $foreign] [stated independent $foreign]]
        dict lappend carries $register $pin
    }
}

# Follow the synchronised signals from register to register, one clock cycle in each turn. A
# register that a synchronised bit clears tells of that bit too. The reset of a clock clears
# all its registers, so it is not followed there. Where signals can disagree they are
# reported once and not followed further.
set met {}
set changed [dict keys $carries]
while {[llength $changed]} {
    set readers {}
    foreach from $changed {
        foreach pin [dict get $ends $from] {
            if {[role $pin] ne "" && [goes_on $from $pin]} {
                lappend readers [cell_of $pin]
            }
        }
    }
    set changed [dict create]
    foreach reader [lsort -unique $readers] {
        if {$reader in $met} { continue }
        set before [expr {[dict exists $carries $reader] ? [dict get $carries $reader] : {}}]
        set signals $before
        foreach pin [dict get $pins $reader] {
            set here [carried $pin]
            set disagreements [disagreements $here]
            if {[llength $disagreements]} { break }
            if {[role $pin] eq "reset"} { set here [without_resets $here] }
            set signals [lsort -unique [concat $signals $here]]
            set disagreements [disagreements $signals]
            if {[llength $disagreements]} { break }
        }
        if {[llength $disagreements]} {
            lappend met $reader
            foreach bits $disagreements { lappend lines "meeting $pin reads $bits" }
        } elseif {$signals ne $before} {
            dict set changed $reader $signals
        }
    }
    set carries [dict merge $carries $changed]
    set changed [dict keys $changed]
}
foreach pin [lsort [dict keys $reached_from]] {
    if {[role $pin] ne ""} { continue }
    foreach bits [disagreements [carried $pin]] { lappend lines "meeting $pin reads $bits" }
}
set count(converging) [llength [lsearch -all -glob $lines "meeting *"]]
foreach kind {gray_coded held independent} {
    foreach pattern [set $kind] {
        if {![dict exists $used [list $kind $pattern]]} {
            refuse "$pattern is stated as $kind, but no crossing uses it"
        }
        lappend lines "stated $kind $pattern [dict get $used [list $kind $pattern]]"
    }
}
lappend lines "left_out the clock of each input, copies of a bit that come over a third clock"
set result [open $report w]
puts $result "registers $registers"
foreach name {crossings synchronised held unsafe converging} { puts $result "$name $count($name)" }
puts $result [join $lines \\n]
close $result
if {$count(unsafe) || $count(converging)} {
    refuse "unsafe crossings: $count(unsafe), signals that meet: $count(converging)"
}
exit 0
"""
