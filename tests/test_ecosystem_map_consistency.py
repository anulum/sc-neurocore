# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Group and project map drift checks

"""Bind the group and project map (docs/ecosystem.md) to the split map and to its own counts.

The page states how many programme entries exist, which repositories they are, and where each planned
SC-NC destination's code lives today. These checks fail when the page drifts from
``tools/sc_nc_split_map.json`` or from the rows it actually lists.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "ecosystem.md"
SPLIT_MAP = ROOT / "tools" / "sc_nc_split_map.json"
SOURCE = "https://github.com/anulum/sc-neurocore/"
CATALOGUE = ROOT / "docs/assets/sc_neurocore_programme_catalogue.json"
ROW = re.compile(
    r'^\| <a id="(?P<anchor>[a-z0-9-]+)"></a>'
    r"(?:\[\*\*(?P<name>[A-Z0-9-]+)\*\*\]\((?P<link>https://github\.com/anulum/[a-z0-9-]+)\)"
    r"|\*\*(?P<planned>[A-Z0-9-]+)\*\*)(?P<rest>.*)$",
    re.MULTILINE,
)
ENTRY = re.compile(r"/(?:tree|blob)/main/src/sc_neurocore/(?P<name>[A-Za-z0-9_]+?)(?:\.py)?\)")


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def _split() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(SPLIT_MAP.read_text(encoding="utf-8"))
    return loaded


def _catalogue() -> dict[str, Any]:
    result: dict[str, Any] = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    return result


def _entries() -> dict[str, dict[str, Any]]:
    entries = [item for family in _catalogue()["families"].values() for item in family]
    indexed = {item["name"]: item for item in entries}
    assert len(indexed) == len(entries)
    return indexed


def _section(text: str, title: str) -> str:
    """Return the body of the level-two section ``title``, up to the next level-two heading."""
    start = text.index(f"\n## {title}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def _rows(section: str) -> list[re.Match[str]]:
    return list(ROW.finditer(section))


def _words(items: list[str]) -> str:
    quoted = [f"`{item}`" for item in items]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _compact(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_the_stated_entry_counts_match_the_listed_rows() -> None:
    """The "N entries: 1 + a + b + c" sentence equals the anchored rows of each section."""
    text = _page()
    stated = re.search(
        r"\*\*(\d+) entries: 1 workbench \+ (\d+) neuromorphic destinations \+\s+"
        r"(\d+) measurement and evidence projects \+ (\d+) circuit destinations\*\*",
        text,
    )
    assert stated is not None
    total, neuromorphic, evidence, circuit = (int(group) for group in stated.groups())
    assert len(_rows(_section(text, "Specialised repositories"))) == neuromorphic
    assert len(_rows(_section(text, "Supporting tools"))) == evidence
    assert len(_rows(_section(text, "General circuit-design platform"))) == circuit
    assert '<a id="sc-neurocore"></a>[SC-NEUROCORE](https://github.com/anulum/sc-neurocore)' in text
    assert total == 1 + neuromorphic + evidence + circuit


def test_the_catalogue_matches_the_public_map() -> None:
    """Bind identity and delivery to the canonical inventory and mirror links independently."""
    page = _page()
    entries = _entries()
    assert _catalogue()["source_basis"] == "refs/heads/main"
    rows = _rows(page)
    assert len(entries) == len(rows) + 1
    assert entries["SC-NEUROCORE"]["source"] == "https://github.com/anulum/sc-neurocore"
    assert len({row["anchor"] for row in rows}) == len(rows)
    for entry in entries.values():
        assert re.fullmatch(r"[0-9a-f]{40}", entry["canonical_revision"])
        assert entry["mirror_status"] in {
            "synchronised",
            "behind",
            "queued",
            "different",
            "unverified",
        }
        assert entry["delivery"] in {
            "Released",
            "Runtime or validation",
            "Hosted contracts",
            "Package foundation",
            "Scaffold",
        }
        if entry["mirror_status"] == "synchronised":
            assert entry["mirror_revision"] == entry["canonical_revision"]
        if entry["mirror_revision"] is not None:
            assert re.fullmatch(r"[0-9a-f]{40}", entry["mirror_revision"])
    for row in rows:
        name = row["name"] or row["planned"]
        entry = entries[name]
        url = f"https://github.com/anulum/{name.lower()}"
        assert row["anchor"] == entry["anchor"] == name.lower()
        assert row["link"] == entry["source"]
        if row["link"]:
            assert row["link"] == url
            assert entry["mirror_status"] in {"synchronised", "behind", "different"}
        else:
            assert entry["mirror_status"] in {"queued", "unverified"}
            assert url not in page
    for family, section in [
        ("Neuromorphic components", "Specialised repositories"),
        ("Measurement and evidence", "Supporting tools"),
        ("Circuit platform", "General circuit-design platform"),
    ]:
        names = {row["name"] or row["planned"] for row in _rows(_section(page, section))}
        assert {entry["name"] for entry in _catalogue()["families"][family]} == names

    circuit = _section(page, "General circuit-design platform")
    circuit_rows = _rows(circuit)
    assert all(
        circuit[first.end() : second.start()] == "\n"
        for first, second in zip(circuit_rows, circuit_rows[1:])
    ), "the circuit catalogue must render as one table"


def test_planning_scope_table_counts_the_repository_inventory() -> None:
    """Bind the published planning summary to the 62 sourced catalogue rows."""
    from collections import Counter

    catalogue = _catalogue()
    snapshot = catalogue["planning_snapshot"]
    assert re.fullmatch(r"[a-f0-9]{64}", snapshot["source_sha256"])
    entries = _entries()
    observed = Counter(entry["plan_scope"] for entry in entries.values())
    assert all(entry["plan_scope_source"] == "#/planning_snapshot" for entry in entries.values())
    expected = {snapshot["scopes"][scope]: count for scope, count in observed.items()}
    block = _page().split("| Plan scope at the review | Repositories |", 1)[1]
    table = block.split("\n\n", 1)[0]
    stated = {
        label: int(count) for label, count in re.findall(r"^\| ([^|]+) \| (\d+) \|$", table, re.M)
    }
    assert stated == expected
    assert len(stated) == len(snapshot["scopes"])


def test_circuit_status_and_schema_counts_use_the_pinned_descriptors() -> None:
    """Check the 22 delivered rows using their declared planned and qualified schema IDs."""
    circuit = _section(_page(), "General circuit-design platform")
    entries = _entries()
    table = _rows(circuit)
    assert len(table) == 22
    qualified_total = 0
    for row in table:
        name = row["name"] or row["planned"]
        entry = entries[name]
        inventory = entry["schema_inventory"]
        assert inventory["source"] == "repository-domain.json"
        planned = set(inventory["planned"])
        qualified = set(inventory["qualified"])
        assert planned.isdisjoint(qualified)
        delivery, planned_text, qualified_text = (
            row["rest"].removesuffix(" |").rsplit(" | ", 3)[-3:]
        )
        assert len(planned) == int(planned_text)
        assert len(qualified) == int(qualified_text)
        assert delivery.startswith(f"**{entry['delivery']}**")
        qualified_total += len(qualified)
    assert qualified_total == 17


def test_board_protection_handoff_keeps_both_records_in_print() -> None:
    """Keep the revisioned return path visible to readers of either edition."""
    import xml.etree.ElementTree as ET

    file = "sc_neurocore_board_protection_records.svg"
    page = _page()
    print_path = PAGE.parent / "assets/sc_neurocore_ecosystem_print.html"
    printed = print_path.read_text(encoding="utf-8")
    assert "#### Board-level record handoffs" in page
    assert f"](assets/{file})" in page
    assert f'src="{file}"' in printed
    svg = ET.parse(PAGE.parent / "assets" / file)
    assert svg.find(".//*[@id='protection-specification-handoff']") is not None
    assert svg.find(".//*[@id='compiled-netlist-return']") is not None


def test_the_specialised_rows_are_the_split_map_destinations() -> None:
    """The thirteen SC-NC rows name exactly the destinations of the split map."""
    rows = _rows(_section(_page(), "Specialised repositories"))
    assert sorted(row["name"] for row in rows) == sorted(_split()["order"])


def test_where_it_lives_today_lists_exactly_the_split_map_entries() -> None:
    """Each SC-NC row's last cell links every package and module the map assigns to it, and no other."""
    split = _split()
    expected: dict[str, set[str]] = {destination: set() for destination in split["order"]}
    for name, destination in [*split["packages"].items(), *split["modules"].items()]:
        expected[destination].add(name)
    for row in _rows(_section(_page(), "Specialised repositories")):
        where = row["rest"].rstrip(" |").rsplit(" | ", 1)[-1]
        listed = [entry["name"] for entry in ENTRY.finditer(where)]
        assert len(listed) == len(set(listed)), f"{row['name']} lists an entry twice"
        assert set(listed) == expected[row["name"]], row["name"]


def test_the_import_order_sentence_follows_the_split_map() -> None:
    """The page states the destinations' import order exactly as the map orders them."""
    order = _split()["order"]
    sentence = (
        "Their imports follow one order: " + ", ".join(order[:-1]) + " and " + order[-1] + "."
    )
    assert sentence in _compact(_page())


def test_the_facade_and_circuit_side_sentences_follow_the_split_map() -> None:
    """The page names the facade that stays and the packages that leave for the circuit platform."""
    split = _split()
    text = _compact(_page())
    facade_modules = [f"{name}.py" for name in split["facade_modules"]]
    assert (
        f"the {_words(split['facade_packages'])} packages and the {_words(facade_modules)} modules."
        in text
    )
    moves = sorted(split["circuit_side_packages"].items())
    links = [f"`{package}` to [{target}](#{target.lower()})" for package, target in moves]
    assert ", ".join(links[:-1]) + " and " + links[-1] + "." in text
    for _, target in moves:
        assert f'<a id="{target.lower()}"></a>' in text


def test_the_page_links_the_split_map_and_its_gate() -> None:
    """The plan the cells come from, and the gate that measures it, are both linked."""
    text = _page()
    assert f"({SOURCE}blob/main/tools/sc_nc_split_map.json)" in text
    assert "(development/maintenance_tools.md#split-import-gate)" in text


def test_embedded_ecosystem_svgs_exist_parse_and_match_split_map() -> None:
    """Embedded ecosystem SVGs exist, parse as XML and list the exact split-map destinations."""
    import xml.etree.ElementTree as ET

    text = _page()
    embedded = sorted(set(re.findall(r"!\[[^\]]+\]\((assets/sc_neurocore_[^)]+\.svg)\)", text)))
    required_new = {
        "assets/sc_neurocore_capability_proof_matrix.svg",
        "assets/sc_neurocore_delivery_status_2026.svg",
        "assets/sc_neurocore_moats_pipeline.svg",
        "assets/sc_neurocore_roadmap_layers_gates.svg",
        "assets/sc_neurocore_programme_trajectory.svg",
        "assets/sc_neurocore_repository_standard.svg",
        "assets/sc_neurocore_target_state.svg",
    }
    assert required_new.issubset(set(embedded)), required_new - set(embedded)

    for rel in embedded:
        svg_path = ROOT / "docs" / rel
        assert svg_path.is_file(), rel
        raw = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(raw.encode("utf-8"))
        assert root.tag.endswith("svg"), rel
        assert "<script" not in raw.lower(), rel

    delivery_svg = (ROOT / "docs/assets/sc_neurocore_delivery_status_2026.svg").read_text(
        encoding="utf-8"
    )
    assert _catalogue()["reviewed"] in delivery_svg
    entries = list(_entries().values())
    assert f"Total = {len(entries)} repositories" in delivery_svg
    scaffolds = sum(entry["delivery"] == "Scaffold" for entry in entries)
    assert f"{scaffolds} · Scaffold delivery" in delivery_svg
    assert "Public Scaffolds" not in delivery_svg


def test_the_target_and_trajectory_figures_name_every_programme_repository() -> None:
    """The target-state and trajectory figures name exactly the page's repositories, the trajectory each once."""
    text = _page()
    names = set(_entries())
    token = re.compile(r"(?<![A-Za-z0-9-])[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+(?![A-Za-z0-9-])")
    for rel, each_once in (
        ("assets/sc_neurocore_group_map.svg", False),
        ("assets/sc_neurocore_process_map.svg", False),
        ("assets/sc_neurocore_partner_entry_map.svg", False),
        ("assets/sc_neurocore_target_state.svg", False),
        ("assets/sc_neurocore_programme_trajectory.svg", True),
    ):
        assert f"]({rel})" in text, rel
        raw = (ROOT / "docs" / rel).read_text(encoding="utf-8")
        import xml.etree.ElementTree as ET

        svg = ET.fromstring(raw)
        shown = [
            name
            for node in svg.iter()
            if node.tag.endswith("}text") and (not each_once or node.get("class") == "row-name")
            for name in token.findall("".join(node.itertext()))
            if name in names
        ]
        assert set(shown) == names, (rel, sorted(set(shown) ^ names))
        if each_once:
            assert len(shown) == len(names), rel


def test_studio_preview_is_a_workbench_component_in_the_map_and_print() -> None:
    """The preview has its own trajectory and print figures inside the workbench."""
    import xml.etree.ElementTree as ET

    (component,) = _entries()["SC-NEUROCORE"]["embedded_components"]
    assert component["name"] == "SNN Studio"
    assert component["status"] == "Development preview"
    assert component["planned_extraction"] == "SC-NC-STUDIO"
    assert component["name"] not in _entries()

    assets = PAGE.parent / "assets"
    svg = ET.parse(assets / "sc_neurocore_programme_trajectory.svg")
    studio = svg.find(".//*[@id='snn-studio-trajectory']")
    assert studio is not None
    text = " ".join(" ".join(studio.itertext()).split())
    assert component["name"].upper() in text
    assert component["status"] in text
    assert component["target"] in text

    ns = {"svg": "http://www.w3.org/2000/svg"}
    labels = {
        node.text: node.get("x")
        for node in svg.iterfind(".//svg:text", ns)
        if node.get("class") == "row-name"
    }
    assert labels["SNN STUDIO"] == labels["SC-NEUROCORE"]

    section = _section(_page(), "SNN Studio")
    printed = (assets / "sc_neurocore_ecosystem_print.html").read_text(encoding="utf-8")
    assert '<h2 id="snn-studio">SNN Studio</h2>' in printed
    for stem in ("workflow", "first_experiment", "evidence"):
        name = f"sc_neurocore_studio_{stem}.svg"
        assert f"](assets/{name})" in section
        assert printed.count(f'src="{name}"') == 1
        heading = ET.parse(assets / name).find(".//*[@id='studio-heading']")
        assert heading is not None, name
        banner = heading.find("svg:rect", ns)
        assert banner is not None, name
        assert banner.attrib == {
            "x": "0",
            "y": "0",
            "width": "1600",
            "height": "106",
            "rx": "16",
            "fill": "#122c45",
        }
        for cls, x, y in (("banner-title", "44", "47"), ("banner-sub", "44", "81")):
            label = heading.find(f"svg:text[@class='{cls}']", ns)
            assert label is not None, (name, cls)
            assert (label.get("x"), label.get("y")) == (x, y)


def test_ecosystem_figures_carry_the_rights_notice() -> None:
    """Keep attribution and the reservation in every standalone map figure."""
    import xml.etree.ElementTree as ET

    page = _page()
    assets = PAGE.parent / "assets"
    printed = (assets / "sc_neurocore_ecosystem_print.html").read_text(encoding="utf-8")
    names = set(re.findall(r"assets/(sc_neurocore_[^)]+[.]svg)", page))
    names.update(re.findall(r'src="(sc_neurocore_[^"]+[.]svg)"', printed))

    for name in names:
        svg = ET.parse(assets / name)
        footer = svg.find(".//*[@id='figure-rights']")
        assert footer is not None, name
        text = " ".join(" ".join(footer.itertext()).split())
        for phrase in (
            "Miroslav Šotek / ANULUM",
            "0009-0009-3560-0851",
            "anulum.li",
            "protoscience.eu",
            "protoscience@anulum.li",
            "Text and data mining and AI training reserved",
            "Prior permission required beyond the licence",
        ):
            assert phrase in text, (name, phrase)


def test_print_map_matches_current_catalogue_and_citations() -> None:
    """Check the actual print page for all linked destinations and verified identifiers."""
    printable = (ROOT / "docs/assets/sc_neurocore_ecosystem_print.html").read_text(encoding="utf-8")
    page = _page()
    for item in _entries().values():
        assert f'id="{item["anchor"]}"' in printable
        for address in item.get("publication", {}).values():
            assert f'href="{address}"' in printable
            assert address in page
    assert 'id="from-chip-design-to-fabrication-and-test"' in printable
    assert 'id="board-enclosure-and-additive-manufacturing"' in printable


def test_future_licensing_wording_makes_no_unverified_investor_claim() -> None:
    """Pin the owner licensing boundary across public overview and ecosystem pages.

    Future component licensing and commercial boundaries are undecided and set
    before release rather than described as under discussion with investors or
    IP partners.
    """
    forbidden = ("under discussion", "investors", "ip partners")
    targets = (
        ROOT / "README.md",
        ROOT / "docs" / "index.md",
        ROOT / "docs" / "ecosystem.md",
        ROOT / "docs" / "assets" / "sc_neurocore_ecosystem_print.html",
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()
        for phrase in forbidden:
            assert phrase not in lowered, f"unexpected phrase {phrase!r} in {path.name}"
        assert "not yet decided" in lowered, f"missing undecided licensing statement in {path.name}"
