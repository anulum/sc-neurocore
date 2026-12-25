# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDocGenerator from former test_model_zoo.py

"""Check the Markdown pages that are written from plugin metadata."""

from __future__ import annotations

from sc_neurocore.model_zoo.model_zoo import (
    DocGenerator,
    IzhikevichPlugin,
    LIFPlugin,
    NeuronPlugin,
    PluginMeta,
    PluginRegistry,
)
from tests.neuron_plugin_support import DecayPlugin


class _Bare(DecayPlugin):
    """A plugin that says nothing about itself but its name."""

    def meta(self) -> PluginMeta:
        """Leave out references, parameters and states."""
        return PluginMeta("Bare", "0.1", "A user", "Decays.")

    def default_params(self) -> dict[str, float]:
        """Return no parameter at all."""
        return {}


class _Announcing(PluginRegistry):
    """A registry that lists a model before its plugin is there.

    The registry is a public class that others may extend, and ``get`` states that a
    name can be without a plugin. The registry of this package drops no name, so an
    extension that finds its plugins later is the one caller that brings such a name to
    the index.
    """

    def list_plugins(self) -> list[str]:
        """Add a name that ``get`` does not know yet."""
        return [*super().list_plugins(), "Announced"]


class TestDocGenerator:
    """Markdown documentation generated for model plugins."""

    def test_generates_markdown(self) -> None:
        """A plugin page has its title, parameters and default values."""
        doc = DocGenerator()
        md = doc.generate(LIFPlugin())
        assert md.startswith("# LIF")
        assert "## Parameters" in md
        assert "## Default Values" in md

    def test_references_section(self) -> None:
        """The LIF page lists its references, Lapicque among them."""
        doc = DocGenerator()
        md = doc.generate(LIFPlugin())
        assert "## References" in md
        assert "Lapicque" in md

    def test_state_variables_listed(self) -> None:
        """The Izhikevich page lists its state variables."""
        doc = DocGenerator()
        md = doc.generate(IzhikevichPlugin())
        assert "## State Variables" in md
        assert "`V`" in md
        assert "`u`" in md

    def test_index_generation(self) -> None:
        """The model-zoo index names every built-in model."""
        reg = PluginRegistry.with_builtins()
        doc = DocGenerator()
        index = doc.generate_index(reg)
        assert "# SC-NeuroCore Model Zoo" in index
        assert "LIF" in index
        assert "Izhikevich" in index
        assert "AdEx" in index
        assert "Hodgkin-Huxley" in index

    def test_default_values_table(self) -> None:
        """The LIF page shows the membrane time-constant default."""
        doc = DocGenerator()
        md = doc.generate(LIFPlugin())
        assert "0.02" in md  # tau_m default

    def test_a_section_without_content_is_left_out(self) -> None:
        """A page has no empty table and no heading without a list."""
        plugin: NeuronPlugin = _Bare()
        assert DocGenerator().generate(plugin).splitlines() == [
            "# Bare",
            "",
            "**Version**: 0.1  ",
            "**Author**: A user  ",
            "**Description**: Decays.",
        ]

    def test_the_registry_lists_no_name_without_its_plugin(self) -> None:
        """Every listed name is found, also after a plugin took the place of another."""
        registry = PluginRegistry.with_builtins()
        registry.register(DecayPlugin())
        replacement = LIFPlugin()
        registry.register(replacement)
        names = registry.list_plugins()
        assert names == ["AdEx", "Decay", "Hodgkin-Huxley", "Izhikevich", "LIF"]
        found = [registry.get(name) for name in names]
        assert [plugin.meta().name for plugin in found if plugin is not None] == names
        assert registry.get("LIF") is replacement

    def test_the_index_skips_a_name_without_a_plugin(self) -> None:
        """Only models that can be used are listed when an extension announces another."""
        registry = _Announcing()
        registry.register(LIFPlugin())
        index = DocGenerator().generate_index(registry)
        assert "| LIF |" in index
        assert "Announced" not in index
