# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — GDSII stream files for the tests, without a layout tool

"""Read and write GDSII stream files, so that no layout tool judges its own output."""

from __future__ import annotations

import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

_BGNLIB, _LIBNAME, _UNITS, _ENDLIB = 0x0102, 0x0206, 0x0305, 0x0400
_BGNSTR, _STRNAME, _ENDSTR = 0x0502, 0x0606, 0x0700
_BOUNDARY, _PATH, _SREF, _AREF, _TEXT = 0x0800, 0x0900, 0x0A00, 0x0B00, 0x0C00
_LAYER, _DATATYPE, _WIDTH, _XY, _ENDEL = 0x0D02, 0x0E02, 0x0F03, 0x1003, 0x1100
_SNAME, _TEXTTYPE, _STRING, _STRANS, _ANGLE = 0x1206, 0x1602, 0x1906, 0x1A01, 0x1C05
_BOX, _BOXTYPE, _PATHTYPE, _HEADER = 0x2D00, 0x2E02, 0x2102, 0x0002
_BGNEXTN, _ENDEXTN = 0x3003, 0x3103

Point = tuple[int, int]


@dataclass(frozen=True)
class Placement:
    """One cell inside another: name, origin, mirrored about the x axis, angle in degrees."""

    name: str
    origin: Point
    mirrored: bool = False
    angle: float = 0.0


@dataclass(frozen=True)
class Shape:
    """A closed outline, or the middle line of a wire with its width.

    A wire reaches beyond its first and its last point by the two lengths in ``ends``.
    """

    layer: tuple[int, int]
    points: tuple[Point, ...]
    width: int = 0
    ends: tuple[int, int] = (0, 0)

    def normalised(self) -> Shape:
        """Return a closed outline from its first corner on, whatever way it was drawn."""
        if self.width:
            return self
        ring = self.points[:-1]
        turns = [
            way[start:] + way[:start] for way in (ring, ring[::-1]) for start in range(len(ring))
        ]
        first = min(turns)
        return replace(self, points=(*first, first[0]))


@dataclass(frozen=True)
class Label:
    """A text and the point where it stands."""

    layer: tuple[int, int]
    origin: Point
    text: str


@dataclass
class Structure:
    """What one cell of the file holds."""

    shapes: list[Shape] = field(default_factory=list)
    placements: list[Placement] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)


@dataclass
class Masks:
    """A whole file: both database units, the two dates of the library and the cells."""

    unit_in_user_units: float
    unit_in_metres: float
    dates: tuple[int, ...]
    structures: dict[str, Structure]

    def tops(self) -> list[str]:
        """Return the cells that no other cell holds."""
        held = {one.name for cell in self.structures.values() for one in cell.placements}
        return [name for name in self.structures if name not in held]


def _records(content: bytes) -> Iterator[tuple[int, bytes]]:
    """Split the file into its records."""
    position = 0
    while position < len(content):
        length, kind = struct.unpack_from(">HH", content, position)
        yield kind, content[position + 4 : position + length]
        if kind == _ENDLIB:
            return
        position += length
    raise ValueError("the file ends before its last record")


def _real(data: bytes) -> float:
    """Decode a number of eight bytes: sign, exponent of sixteen, fraction."""
    exponent = (data[0] & 0x7F) - 64
    value = int.from_bytes(data[1:], "big") / 2.0**56 * 16.0**exponent
    return -value if data[0] & 0x80 else value


def _real_bytes(value: float) -> bytes:
    """Encode a positive number the same way."""
    exponent = 64
    while value >= 1.0:
        value, exponent = value / 16.0, exponent + 1
    while value < 1.0 / 16.0:
        value, exponent = value * 16.0, exponent - 1
    return bytes([exponent]) + round(value * 2.0**56).to_bytes(7, "big")


def _text(data: bytes) -> str:
    """Decode a name, which is filled up to an even length."""
    return data.rstrip(b"\0").decode("ascii")


def _points(data: bytes) -> tuple[Point, ...]:
    """Decode a list of coordinates."""
    return tuple(struct.iter_unpack(">ii", data))


def read_masks(path: Path) -> Masks:
    """Read a GDSII file.

    Raises
    ------
    ValueError
        The file is cut off, or it holds an array of cells or a wire with rounded ends,
        which these tests do not expect.
    """
    masks = Masks(0.0, 0.0, (), {})
    current = Structure()
    element, seen = 0, dict[int, bytes]()
    for kind, data in _records(path.read_bytes()):
        if kind == _BGNLIB:
            masks.dates = struct.unpack(">12h", data)
        elif kind == _UNITS:
            masks.unit_in_user_units, masks.unit_in_metres = _real(data[:8]), _real(data[8:])
        elif kind == _STRNAME:
            current = masks.structures.setdefault(_text(data), Structure())
        elif kind == _AREF:
            raise ValueError("the file holds an array of cells")
        elif kind in (_BOUNDARY, _PATH, _SREF, _TEXT, _BOX):
            element, seen = kind, {}
        elif kind == _ENDEL:
            _add(current, element, seen)
        else:
            seen[kind] = data
    return masks


def _add(structure: Structure, element: int, seen: Mapping[int, bytes]) -> None:
    """Add one finished element to its cell."""
    points = _points(seen[_XY])
    if element == _SREF:
        mirrored = bool(seen.get(_STRANS, b"\0")[0] & 0x80)
        angle = _real(seen[_ANGLE]) if _ANGLE in seen else 0.0
        structure.placements.append(Placement(_text(seen[_SNAME]), points[0], mirrored, angle))
        return
    kind = {_TEXT: _TEXTTYPE, _BOX: _BOXTYPE}.get(element, _DATATYPE)
    layer = struct.unpack(">h", seen[_LAYER])[0], struct.unpack(">h", seen[kind])[0]
    if element == _TEXT:
        structure.labels.append(Label(layer, points[0], _text(seen[_STRING])))
    else:
        width = struct.unpack(">i", seen.get(_WIDTH, bytes(4)))[0] if element == _PATH else 0
        ends = struct.unpack(">h", seen.get(_PATHTYPE, bytes(2)))[0]
        if ends not in (0, 2, 4):
            raise ValueError(f"the file holds a wire with ends of type {ends}")
        first, last = (width // 2, width // 2) if ends == 2 else (0, 0)
        if ends == 4:
            first = struct.unpack(">i", seen.get(_BGNEXTN, bytes(4)))[0]
            last = struct.unpack(">i", seen.get(_ENDEXTN, bytes(4)))[0]
        structure.shapes.append(Shape(layer, points, width, (first, last)))


def _record(kind: int, data: bytes = b"") -> bytes:
    """Encode one record."""
    data += b"\0" * (len(data) % 2)
    return struct.pack(">HH", len(data) + 4, kind) + data


def write_masks(
    path: Path,
    cells: Mapping[str, Sequence[tuple[tuple[int, int], tuple[int, int, int, int]]]],
    unit_um: float = 0.001,
) -> None:
    """Write cells made of rectangles, each given as layer and corners in database units."""
    structures = {
        name: Structure([rectangle(*one) for one in cell]) for name, cell in cells.items()
    }
    write_structures(path, structures, unit_um)


def rectangle(layer: tuple[int, int], corners: tuple[int, int, int, int]) -> Shape:
    """Return a rectangle, given by its lower left and its upper right corner."""
    left, low, right, high = corners
    return Shape(layer, ((left, low), (left, high), (right, high), (right, low), (left, low)))


def write_structures(
    path: Path, structures: Mapping[str, Structure], unit_um: float = 0.001
) -> None:
    """Write cells with closed outlines, upright placements of other cells, and texts."""
    content = _record(_HEADER, struct.pack(">h", 600)) + _record(_BGNLIB, bytes(24))
    content += _record(_LIBNAME, b"cells")
    content += _record(_UNITS, _real_bytes(unit_um) + _real_bytes(unit_um * 1e-6))
    for name, cell in structures.items():
        content += _record(_BGNSTR, bytes(24)) + _record(_STRNAME, name.encode())
        for shape in cell.shapes:
            content += _record(_BOUNDARY) + _layer(shape.layer, _DATATYPE) + _place(*shape.points)
        for part in cell.placements:
            content += _record(_SREF) + _record(_SNAME, part.name.encode()) + _place(part.origin)
        for label in cell.labels:
            content += _record(_TEXT) + _layer(label.layer, _TEXTTYPE)
            content += _place(label.origin, text=label.text)
        content += _record(_ENDSTR)
    path.write_bytes(content + _record(_ENDLIB))


def change_cell(path: Path, cell: str, *, drop: Placement | None, add: Sequence[Shape]) -> None:
    """Take one placed cell out of a cell of the file, and draw outlines into it."""
    kept, inside, element = list[bytes](), False, list[tuple[int, bytes]]()
    dropped = 0
    for kind, data in _records(path.read_bytes()):
        if kind == _STRNAME:
            inside = _text(data) == cell
        if kind == _SREF:
            element = [(kind, data)]
        elif element:
            element.append((kind, data))
        else:
            kept.append(_record(kind, data))
        if inside and kind == _STRNAME:
            kept += [
                _record(_BOUNDARY) + _layer(one.layer, _DATATYPE) + _place(*one.points)
                for one in add
            ]
        if element and kind == _ENDEL:
            found = Structure()
            _add(found, _SREF, dict(element))
            if inside and found.placements == [drop]:
                dropped += 1
            else:
                kept += [_record(*one) for one in element]
            element = []
    assert dropped == (drop is not None), "the placement to drop is not there, or not once"
    path.write_bytes(b"".join(kept))


def _layer(layer: tuple[int, int], purpose: int) -> bytes:
    """Encode the two numbers of a layer."""
    return _record(_LAYER, struct.pack(">h", layer[0])) + _record(
        purpose, struct.pack(">h", layer[1])
    )


def _place(*points: Point, text: str = "") -> bytes:
    """Encode the coordinates and what follows them up to the end of the element."""
    content = _record(_XY, b"".join(struct.pack(">ii", *point) for point in points))
    return content + (_record(_STRING, text.encode()) if text else b"") + _record(_ENDEL)
