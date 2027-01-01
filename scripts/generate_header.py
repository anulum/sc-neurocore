# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — README header and wide logo generator

"""Generate the SC NeuroCore README header and wide logo, each in a light and a dark theme.

The header sets the SC NeuroCore emblem (the shaded master in ``docs/assets/brand``) beside the
name, the line "Stochastic computing & neuromorphic engine" and the SC Neuromorphic Computing
Systems logo under "Foundation of the", over a faint, seeded spike raster. The README shows the
light theme.

The wide logo is the emblem beside the name and that line, on a transparent background: the two
lines are centred on the emblem's horizontal axis, the emblem's ink is 1.28 times as tall as they
are, and the line spans the foot of the name. The light theme is for light backgrounds and the
dark theme for dark ones.

Each artwork is written as an SVG whose text is converted to outlines, so that it renders the
same without the fonts, and as a PNG. Both carry the owner's title, description, rights and
licence (XMP in the SVG, international text chunks in the PNG) and no trace of the tools that
rendered them.

The name is set in Audiowide, the face closest to the PROTOSCIENCE wordmark, and the other lines
in Space Grotesk, as the ANULUM profile assets do. The fonts are not part of this repository:
``--fonts`` names a folder holding ``space-grotesk-latin.woff2`` and the unmodified
``audiowide-regular.ttf``, such as the ANULUM profile repository's ``assets/fonts``.

Requires Inkscape, fontTools with brotli, and Pillow.

Usage::

    python scripts/generate_header.py --fonts PATH/TO/ANULUM/assets/fonts
"""

from __future__ import annotations

import argparse
import html
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.header_year import dated_text, end_years, write_settled

ASSETS = ROOT / "docs" / "assets"
BRAND = ASSETS / "brand"
W, H = 1280, 640
SPIKE_SEED = 20261205
TRACE_SEED = 4300

TAGLINE = "Stochastic computing & neuromorphic engine"
RIGHTS = (
    "© Concepts 1996–2026 Miroslav Šotek. All rights reserved. "
    "© Code 2020–2026 Miroslav Šotek. All rights reserved."
)
USAGE = "AGPL-3.0-or-later; commercial licensing available"
AUTHOR = "Miroslav Šotek"
REPO_URL = "https://github.com/anulum/sc-neurocore"

# The name in Audiowide at 90 units has its cap top 63.9 above the baseline and its ink 4.2 to
# the right of its x, and is 703.5 wide; the line below in Space Grotesk at 31 reaches 6.2 below
# its baseline (measured with Inkscape). The header sets that line 54 below the name.
WORD_CAP = 63.9
WORD_BEARING = 4.2
WORD_INK = 703.5
TAG_DROP = 54.0
TAG_DESCENT = 6.2
EMBLEM_RATIO = 728 / 678
# The emblem's ink runs from 1.81 % to 98.85 % of its height, so its horizontal axis lies at
# 50.33 % of the box, a little below the box's centre, and ends at 98.31 % of its width
# (measured on a 7280 x 6780 px rendering).
EMBLEM_INK_AXIS = 0.5033
EMBLEM_INK_RIGHT = 0.9831
# The wide logo sets the two lines closer, 36 apart, and centres them on the emblem's horizontal
# axis; the emblem's ink is LOCKUP_EMBLEM_RATIO times as tall as the two lines together.
LOCKUP_TAG_DROP = 36.0
# The line spans the foot of the name: its ink runs from the left end of the bottom stroke of the
# name's S (4.75 right of the name's x) to the right end of the bottom stroke of its last e (15.73
# short of the name's right ink edge). At 31 with letter-spacing 0.2 the line's ink starts 1.49
# right of its x and is 694.57 wide, so the line is set at the size that makes it that wide, with
# letter-spacing and offsets scaled alike (measured from the glyph outlines and with Inkscape).
TAG_INK_LEFT = 1.49
TAG_INK = 694.57
WORD_S_FOOT = 4.75
WORD_E_TAIL = 15.73
LOCKUP_TAG_SCALE = (WORD_BEARING + WORD_INK - WORD_E_TAIL - WORD_S_FOOT) / TAG_INK
LOCKUP_TAG_SIZE = round(31 * LOCKUP_TAG_SCALE, 2)
LOCKUP_TAG_SPACING = round(0.2 * LOCKUP_TAG_SCALE, 3)
LOCKUP_TAG_OFFSET = WORD_S_FOOT - TAG_INK_LEFT * LOCKUP_TAG_SCALE
LOCKUP_TEXT = WORD_CAP + LOCKUP_TAG_DROP + TAG_DESCENT * LOCKUP_TAG_SCALE
EMBLEM_INK_HEIGHT = 0.98850 - 0.01814
LOCKUP_EMBLEM_RATIO = 1.28
LOCKUP_EMBLEM = round(LOCKUP_TEXT * LOCKUP_EMBLEM_RATIO / EMBLEM_INK_HEIGHT, 1)
LOCKUP_PAD = 8.0
# The gap between the emblem's ink and the name's ink.
LOCKUP_GAP = 18.0
LOCKUP_W = round(
    LOCKUP_PAD
    + LOCKUP_EMBLEM * EMBLEM_RATIO * EMBLEM_INK_RIGHT
    + LOCKUP_GAP
    + WORD_INK
    + LOCKUP_PAD,
    1,
)
LOCKUP_H = round(LOCKUP_EMBLEM + 2 * LOCKUP_PAD, 1)

THEMES: dict[str, dict[str, Any]] = {
    "dark": {
        "bg": ("#070d18", "#0b1628", "#071a22"),
        "spike": "#d97a3c",
        "spike_opacity": (0.18, 0.40),
        "spike_width": 1.6,
        "spike_fade": (0.3, 0.6),
        "trace": "#c9692f",
        "trace_opacity": 0.22,
        "neuron": "#e8e4db",
        "circuit": "#cf6d2f",
        "word": "#f3f0ea",
        "tag": "#9fb2c7",
        "rule": "#ffffff",
        "rule_opacity": 0.14,
        "label": "#7f93a8",
        "group": "white",
    },
    "light": {
        "bg": ("#f7f5f0", "#f1f3f5", "#eef2f3"),
        "spike": "#a15425",
        "spike_opacity": (0.20, 0.42),
        "spike_width": 2.0,
        "spike_fade": (0.4, 0.7),
        "trace": "#a15425",
        "trace_opacity": 0.16,
        "neuron": "#363634",
        "circuit": "#a15425",
        "word": "#1b1d21",
        "tag": "#4f5b69",
        "rule": "#1b1d21",
        "rule_opacity": 0.14,
        "label": "#6b7785",
        "group": "black",
    },
}


class Artwork(NamedTuple):
    """One image to write: where it goes, what it shows and how large it is."""

    path: Path
    theme: str
    title: str
    description: str
    width: float
    height: float
    png_width: int
    compose: Callable[[str, str, dict[str, str]], str]


def inner(svg_text: str) -> tuple[str, str]:
    """Split an SVG document into its viewBox and its body without its title, description or metadata.

    Parameters
    ----------
    svg_text : str
        A complete SVG document.

    Returns
    -------
    tuple[str, str]
        The ``viewBox`` value and the markup between the root tags.

    Raises
    ------
    ValueError
        If the document states no viewBox.
    """
    view_box = re.search(r'viewBox="([^"]+)"', svg_text)
    if view_box is None:
        raise ValueError("the SVG states no viewBox")
    body = re.sub(r"^.*?<svg[^>]*>", "", svg_text, count=1, flags=re.DOTALL)
    body = re.sub(r"</svg>\s*$", "", body, flags=re.DOTALL)
    body = re.sub(r"<(title|desc)\b[^>]*>.*?</\1>", "", body, flags=re.DOTALL)
    body = re.sub(r"<metadata\b.*?</metadata>", "", body, flags=re.DOTALL)
    return view_box.group(1), body


def emblem_body(emblem: str, theme: dict[str, Any]) -> tuple[str, str]:
    """Return the emblem's viewBox and body in a theme's colours.

    Parameters
    ----------
    emblem : str
        The SC NeuroCore emblem SVG (shaded master).
    theme : dict[str, Any]
        One entry of ``THEMES``.

    Returns
    -------
    tuple[str, str]
        The ``viewBox`` value and the recoloured markup, with its clip path renamed.
    """
    view_box, body = inner(emblem)
    body = body.replace('id="sil"', 'id="nc-sil"').replace("url(#sil)", "url(#nc-sil)")
    return view_box, body.replace("#363634", theme["neuron"]).replace("#a15425", theme["circuit"])


def spike_raster(theme: dict[str, Any]) -> str:
    """Draw seeded rows of short spike ticks.

    The ticks fade behind the emblem, stay calmer behind the text block, and thin out toward the
    top and bottom edges.

    Parameters
    ----------
    theme : dict[str, Any]
        One entry of ``THEMES``.

    Returns
    -------
    str
        SVG ``line`` elements.
    """
    rng = random.Random(SPIKE_SEED)
    lo, hi = theme["spike_opacity"]
    floor, calm = theme["spike_fade"]
    out = []
    for row in range(15):
        y = 52 + row * 38
        x = rng.uniform(0, 14)
        rate = rng.uniform(0.035, 0.085)
        while x < W:
            x += rng.expovariate(rate)
            if x >= W:
                break
            fade = min(1.0, max(floor, abs(x - 265) / 420))
            if 510 < x < 1250 and 180 < y < 550:
                fade *= calm
            fade *= min(1.0, (y - 30) / 90, (610 - y) / 90)
            opacity = rng.uniform(lo, hi) * fade
            out.append(
                f'<line x1="{x:.1f}" y1="{y - 9:.1f}" x2="{x:.1f}" y2="{y + 9:.1f}" '
                f'stroke="{theme["spike"]}" stroke-width="{theme["spike_width"]}" '
                f'stroke-linecap="round" opacity="{opacity:.3f}"/>'
            )
    return "\n".join(out)


def membrane_trace(theme: dict[str, Any]) -> str:
    """Draw a faint, seeded membrane-potential trace along the bottom edge.

    Parameters
    ----------
    theme : dict[str, Any]
        One entry of ``THEMES``.

    Returns
    -------
    str
        One SVG ``polyline``.
    """
    rng = random.Random(TRACE_SEED)
    points, v = [], 0.0
    for i in range(0, W + 1, 4):
        v = 0.92 * v + rng.gauss(0, 1.1)
        points.append(f"{i},{600 + 10 * math.sin(i / 170) + v:.1f}")
    return (
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{theme["trace"]}" '
        f'stroke-width="1.4" opacity="{theme["trace_opacity"]}"/>'
    )


def compose_header(theme_name: str, emblem: str, group: dict[str, str]) -> str:
    """Return the README header SVG of one theme, with live text.

    Parameters
    ----------
    theme_name : str
        ``"light"`` or ``"dark"``.
    emblem : str
        The SC NeuroCore emblem SVG (shaded master).
    group : dict[str, str]
        The SC Neuromorphic Computing Systems logo with title, keyed ``"black"`` and ``"white"``.

    Returns
    -------
    str
        An SVG document whose text still needs the fonts.
    """
    t = THEMES[theme_name]
    e_vb, e_body = emblem_body(emblem, t)
    g_vb, g_body = inner(group[t["group"]])
    ex, ey, eh = 40, 112, 416
    ew = eh * EMBLEM_RATIO
    gh = 72
    gw = gh * 1455 / 463
    right = 1222
    label_y = 444
    # The group logo's vertical centre sits on the centre of the FOUNDATION OF THE line (15 px caps).
    gx, gy = right - gw, label_y - 5.5 - gh / 2
    bg0, bg1, bg2 = t["bg"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{bg0}"/><stop offset="0.55" stop-color="{bg1}"/><stop offset="1" stop-color="{bg2}"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <g>{spike_raster(t)}</g>
  {membrane_trace(t)}
  <svg x="{ex}" y="{ey}" width="{ew:.1f}" height="{eh}" viewBox="{e_vb}">{e_body}</svg>
  <text x="526" y="266" font-family="Audiowide" font-weight="400" font-size="90" fill="{t["word"]}">SC NeuroCore</text>
  <text x="532" y="{266 + TAG_DROP:.0f}" font-family="Space Grotesk" font-weight="400" font-size="31" letter-spacing="0.2" fill="{t["tag"]}">{html.escape(TAGLINE, quote=False)}</text>
  <rect x="532" y="366" width="{right - 532}" height="1.5" fill="{t["rule"]}" opacity="{t["rule_opacity"]}"/>
  <text x="532" y="{label_y}" font-family="Space Grotesk" font-weight="500" font-size="15" letter-spacing="3" fill="{t["label"]}">FOUNDATION OF THE</text>
  <svg x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gh}" viewBox="{g_vb}">{g_body}</svg>
</svg>
"""


def compose_lockup(theme_name: str, emblem: str, group: dict[str, str]) -> str:
    """Return the wide logo SVG of one theme, with live text and no background.

    The name and the line below it are centred on the emblem's horizontal axis, and together,
    from the name's cap top to the lowest descender of the line, they are lower than the emblem's
    ink by the factor ``LOCKUP_EMBLEM_RATIO``.

    Parameters
    ----------
    theme_name : str
        ``"light"`` (for light backgrounds) or ``"dark"`` (for dark backgrounds).
    emblem : str
        The SC NeuroCore emblem SVG (shaded master).
    group : dict[str, str]
        Unused; the wide logo carries no group mark.

    Returns
    -------
    str
        An SVG document whose text still needs the fonts.
    """
    del group
    t = THEMES[theme_name]
    e_vb, e_body = emblem_body(emblem, t)
    ew = LOCKUP_EMBLEM * EMBLEM_RATIO
    word_x = LOCKUP_PAD + ew * EMBLEM_INK_RIGHT + LOCKUP_GAP - WORD_BEARING
    word_y = LOCKUP_PAD + LOCKUP_EMBLEM * EMBLEM_INK_AXIS - LOCKUP_TEXT / 2 + WORD_CAP
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{LOCKUP_W}" height="{LOCKUP_H}" viewBox="0 0 {LOCKUP_W} {LOCKUP_H}">
  <svg x="{LOCKUP_PAD}" y="{LOCKUP_PAD}" width="{ew:.1f}" height="{LOCKUP_EMBLEM:.1f}" viewBox="{e_vb}">{e_body}</svg>
  <text x="{word_x:.1f}" y="{word_y:.1f}" font-family="Audiowide" font-weight="400" font-size="90" fill="{t["word"]}">SC NeuroCore</text>
  <text x="{word_x + LOCKUP_TAG_OFFSET:.2f}" y="{word_y + LOCKUP_TAG_DROP:.1f}" font-family="Space Grotesk" font-weight="400" font-size="{LOCKUP_TAG_SIZE}" letter-spacing="{LOCKUP_TAG_SPACING}" fill="{t["tag"]}">{html.escape(TAGLINE, quote=False)}</text>
</svg>
"""


def artworks() -> list[Artwork]:
    """List the four images this script writes.

    Returns
    -------
    list[Artwork]
        The header and the wide logo, each in the light and the dark theme.
    """
    out = []
    for theme in THEMES:
        out.append(
            Artwork(
                ASSETS / f"sc_neurocore_header_{theme}.svg",
                theme,
                "SC NeuroCore — stochastic computing and neuromorphic engine",
                f"SC NeuroCore README header, {theme} theme: the SC NeuroCore emblem, the name, "
                f"the line '{TAGLINE}' and the SC Neuromorphic Computing Systems logo under "
                "'Foundation of the', over a faint spike raster.",
                W,
                H,
                2560,
                compose_header,
            )
        )
    for theme in THEMES:
        background = "light" if theme == "light" else "dark"
        out.append(
            Artwork(
                BRAND / f"sc_neurocore_logo_wide_{theme}.svg",
                theme,
                "SC NeuroCore — wide logo",
                f"SC NeuroCore wide logo for {background} backgrounds: the SC NeuroCore emblem and, "
                f"centred on its horizontal axis, the name and the line '{TAGLINE}', on a "
                "transparent background.",
                LOCKUP_W,
                LOCKUP_H,
                2400,
                compose_lockup,
            )
        )
    return out


def prepare_fonts(fonts: Path, work: Path) -> Path:
    """Make the artworks' faces visible to fontconfig in a private folder.

    Space Grotesk is a variable font with no reserved font name; it is instantiated at weights
    400 and 500. Audiowide is copied unmodified, as its licence reserves the name.

    Parameters
    ----------
    fonts : Path
        Folder holding ``space-grotesk-latin.woff2`` and ``audiowide-regular.ttf``.
    work : Path
        Temporary working folder.

    Returns
    -------
    Path
        The fontconfig file to export as ``FONTCONFIG_FILE``.
    """
    face_dir = work / "fonts"
    face_dir.mkdir()
    for weight, style in ((400, "Regular"), (500, "Medium")):
        face = instancer.instantiateVariableFont(
            TTFont(fonts / "space-grotesk-latin.woff2"),
            {"wght": weight},
            updateFontNames=False,
        )
        for record in face["name"].names:
            if record.nameID in (1, 16):
                record.string = "Space Grotesk"
            elif record.nameID in (2, 17):
                record.string = style
            elif record.nameID == 4:
                record.string = f"Space Grotesk {style}"
            elif record.nameID == 6:
                record.string = f"SpaceGrotesk-{style}"
        face["OS/2"].usWeightClass = weight
        face.flavor = None
        face.save(face_dir / f"SpaceGrotesk-{style}.ttf")
    shutil.copyfile(fonts / "audiowide-regular.ttf", face_dir / "audiowide-regular.ttf")
    conf = work / "fonts.conf"
    conf.write_text(
        '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n'
        '  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
        f"  <dir>{face_dir}</dir>\n  <cachedir>{work / 'fontcache'}</cachedir>\n</fontconfig>\n",
        encoding="utf-8",
    )
    return conf


def repo_path(path: Path) -> str:
    """Return a path below the repository in POSIX form.

    Parameters
    ----------
    path : Path
        A path below ``ROOT``.

    Returns
    -------
    str
        The repository-relative path.
    """
    return path.resolve().relative_to(ROOT).as_posix()


def xmp(art: Artwork) -> str:
    """Return the SVG metadata block that states title, rights and licence.

    Parameters
    ----------
    art : Artwork
        The image the block describes.

    Returns
    -------
    str
        A ``metadata`` element in the form the programme figures use.
    """
    description = html.escape(art.description, quote=False)
    return (
        '<metadata id="project-metadata"><x:xmpmeta><rdf:RDF><rdf:Description rdf:about="">'
        f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{art.title}</rdf:li></rdf:Alt></dc:title>'
        f'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{description}</rdf:li></rdf:Alt></dc:description>'
        f'<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">{RIGHTS}</rdf:li></rdf:Alt></dc:rights>'
        f"<dc:creator><rdf:Seq><rdf:li>{AUTHOR}</rdf:li></rdf:Seq></dc:creator>"
        "<dc:publisher><rdf:Bag><rdf:li>ANULUM / Fortis Studio</rdf:li></rdf:Bag></dc:publisher>"
        "<dc:subject><rdf:Bag><rdf:li>SC NeuroCore</rdf:li>"
        "<rdf:li>SC Neuromorphic Computing Systems</rdf:li><rdf:li>Brand</rdf:li></rdf:Bag></dc:subject>"
        f"<dc:source>{REPO_URL}/blob/main/scripts/generate_header.py</dc:source>"
        "<dc:relation>https://orcid.org/0009-0009-3560-0851</dc:relation>"
        "<dc:format>image/svg+xml</dc:format>"
        f"<dc:identifier>{REPO_URL}/blob/main/{repo_path(art.path)}</dc:identifier>"
        "<xmpRights:Marked>True</xmpRights:Marked>"
        f'<xmpRights:UsageTerms><rdf:Alt><rdf:li xml:lang="x-default">{USAGE}</rdf:li></rdf:Alt></xmpRights:UsageTerms>'
        "<xmpRights:WebStatement>https://spdx.org/licenses/AGPL-3.0-or-later.html</xmpRights:WebStatement>"
        '<cc:license rdf:resource="https://spdx.org/licenses/AGPL-3.0-or-later.html" />'
        "</rdf:Description></rdf:RDF></x:xmpmeta></metadata>"
    )


def rights_header() -> list[str]:
    """Return the licence and rights lines of this script's own file header.

    The images carry the same six lines as the script that draws them, so the text has one source.

    Returns
    -------
    list[str]
        The first six comment lines of this file, without their ``# `` prefix.

    Raises
    ------
    RuntimeError
        If the header is not six comment lines or does not start with the licence identifier.
    """
    lines = Path(__file__).read_text(encoding="utf-8").splitlines()[:6]
    if not all(line.startswith("# ") for line in lines):
        raise RuntimeError("the script's rights header is not six comment lines")
    rights = [line[2:] for line in lines]
    if rights[0].partition(":")[0] != "SPDX-License-Identifier":
        raise RuntimeError("the script's header does not start with its licence identifier")
    return rights


def finish_svg(plain: str, art: Artwork) -> str:
    """Give an outlined SVG the project's header, title, description and metadata.

    Everything the renderer added outside the drawing (declaration, comments, its own metadata,
    editor namespaces) is removed.

    Parameters
    ----------
    plain : str
        Inkscape's plain-SVG export with text converted to paths.
    art : Artwork
        The image being written.

    Returns
    -------
    str
        The SVG to commit.
    """
    body = re.sub(r"<\?xml[^>]*\?>", "", plain)
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    body = re.sub(r"<metadata\b.*?</metadata>", "", body, flags=re.DOTALL)
    body = re.sub(r"<metadata\b[^>]*/>", "", body)
    _, inner_body = inner(body)
    inner_body = re.sub(r'\s(?:inkscape|sodipodi):[\w-]+="[^"]*"', "", inner_body)
    root = (
        'xmlns="http://www.w3.org/2000/svg" xmlns:cc="http://creativecommons.org/ns#" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:x="adobe:ns:meta/" xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" '
        f'width="{art.width:g}" height="{art.height:g}" viewBox="0 0 {art.width:g} {art.height:g}" '
        'role="img" aria-labelledby="title desc" xml:lang="en"'
    )
    comment = [f"<!-- {line} -->" for line in rights_header()]
    comment.append(
        f"<!-- SC-NeuroCore — {art.title}, {art.theme} theme (scripts/generate_header.py) -->"
    )
    return (
        "\n".join(comment)
        + "\n"
        + f"<svg {root}>\n"
        + f'<title id="title">{art.title}</title>\n'
        + f'<desc id="desc">{html.escape(art.description, quote=False)}</desc>\n'
        + xmp(art)
        + "\n"
        + inner_body.strip()
        + "\n</svg>\n"
    )


def write_png(svg: Path, art: Artwork, env: dict[str, str]) -> None:
    """Render the PNG beside the SVG and replace its text chunks with the project's.

    Parameters
    ----------
    svg : Path
        The finished SVG.
    art : Artwork
        The image being written.
    env : dict[str, str]
        The environment for Inkscape.
    """
    png = svg.with_suffix(".png")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.png"
        subprocess.run(
            [
                "inkscape",
                str(svg),
                "--export-type=png",
                f"--export-filename={raw}",
                f"--export-width={art.png_width}",
            ],
            check=True,
            capture_output=True,
            env=env,
        )
        rights = dated_text(RIGHTS, *end_years(svg.read_text(encoding="utf-8")))
        info = PngInfo()
        info.add_itxt("Title", art.title)
        info.add_itxt("Author", AUTHOR)
        info.add_itxt("Description", art.description)
        info.add_itxt("Copyright", f"{rights} {USAGE}.")
        info.add_itxt("Source", f"{REPO_URL}/blob/main/{repo_path(png)}")
        with Image.open(raw) as image:
            image.load()
            image.save(png, pnginfo=info, optimize=True)


def main() -> None:
    """Write the header and the wide logo, both themes, as SVG and PNG."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--fonts",
        type=Path,
        required=True,
        help="folder with the Space Grotesk and Audiowide files",
    )
    args = parser.parse_args()
    emblem = (BRAND / "sc_neurocore_emblem.svg").read_text(encoding="utf-8")
    group = {
        colour: (BRAND / f"sc_ncs_logo_with_title_{colour}.svg").read_text(encoding="utf-8")
        for colour in ("black", "white")
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        env = dict(os.environ, FONTCONFIG_FILE=str(prepare_fonts(args.fonts, work)))
        for index, art in enumerate(artworks()):
            live = work / f"live_{index}.svg"
            live.write_text(art.compose(art.theme, emblem, group), encoding="utf-8")
            plain = work / f"plain_{index}.svg"
            subprocess.run(
                [
                    "inkscape",
                    str(live),
                    "--export-plain-svg",
                    "--export-text-to-path",
                    f"--export-filename={plain}",
                ],
                check=True,
                capture_output=True,
                env=env,
            )
            write_settled(art.path, finish_svg(plain.read_text(encoding="utf-8"), art))
            write_png(art.path, art, env)
            print(repo_path(art.path))


if __name__ == "__main__":
    main()
