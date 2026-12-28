// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for connecting two populations by a form

// @vitest-environment happy-dom
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { PopulationNode } from "../api/client";
import NetworkGraphConnect from "./NetworkGraphConnect";

/** A minimal population, distinguishable by label in the rendered options. */
function population(id: string, label: string): PopulationNode {
  return {
    id,
    type: "population",
    label,
    model: "LIFNeuron",
    count: 10,
    neuron_type: "excitatory",
    position: { x: 0, y: 0 },
    params: {},
  };
}

describe("NetworkGraphConnect", () => {
  it("offers every population as both source and target", () => {
    const markup = renderToStaticMarkup(
      <NetworkGraphConnect
        populations={[population("p1", "Excitatory"), population("p2", "Inhibitory")]}
        onConnect={() => undefined}
      />,
    );

    expect(markup).toContain('aria-label="Projection source population"');
    expect(markup).toContain('aria-label="Projection target population"');
    expect(markup.match(/Excitatory/g)).toHaveLength(2);
    expect(markup.match(/Inhibitory/g)).toHaveLength(2);
  });

  it("refuses to submit before both ends are chosen", () => {
    const markup = renderToStaticMarkup(
      <NetworkGraphConnect
        populations={[population("p1", "A"), population("p2", "B")]}
        onConnect={() => undefined}
      />,
    );

    expect(markup).toContain("disabled");
  });

  it("says what is missing when there is nothing to connect", () => {
    const markup = renderToStaticMarkup(
      <NetworkGraphConnect populations={[population("p1", "Only")]} onConnect={() => undefined} />,
    );

    expect(markup).toContain("Add a second population to connect one.");
    expect(markup).not.toContain("<select");
  });

  it("names the control for a screen reader rather than relying on its glyph", () => {
    const markup = renderToStaticMarkup(
      <NetworkGraphConnect
        populations={[population("p1", "A"), population("p2", "B")]}
        onConnect={() => undefined}
      />,
    );

    expect(markup).toContain(
      'aria-label="Connect the chosen source population to the chosen target population"',
    );
  });
});
