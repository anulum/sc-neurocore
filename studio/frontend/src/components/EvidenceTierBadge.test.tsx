// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of the readiness badges
// @vitest-environment happy-dom

import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import EvidenceTierBadge, { DualAxisBadge, tierMeta } from "./EvidenceTierBadge";

/**
 * Draw the two badges of a model.
 *
 * @param science - Its declared and its verified science tier; `null` when none is proven.
 * @param silicon - Its declared and its verified silicon tier; `null` when it is not enrolled.
 * @returns The text, the tooltip and the background of each.
 */
function badges(science: [number, number | null], silicon: [number | null, number | null]) {
  const host = document.createElement("div");
  const label = (axis: string, tier: number | null) => (tier === null ? "none" : axis + String(tier));
  host.innerHTML = renderToStaticMarkup(<DualAxisBadge
    science={{ declared: label("S", science[0]), verified: label("S", science[1]), tier: science[1] }}
    silicon={{ declared: label("H", silicon[0]), verified: label("H", silicon[1]), tier: silicon[1] }} />);
  return Array.from(host.querySelectorAll<HTMLElement>("span[title]"), (badge) =>
    [badge.textContent, badge.title, /background:([^;]+)/.exec(badge.getAttribute("style") ?? "")?.[1]]);
}

it("names a tier once when what is declared is verified", () => {
  expect(badges([5, 5], [2, 2])).toEqual([
    ["S5", "Science readiness: declared S5, verified S5", "var(--success)"],
    ["H2", "Silicon readiness: declared H2, verified H2", "var(--success)"],
  ]);
});

it("names the verified tier first and the declared one after it when they differ, in the colour of the verified one", () => {
  expect(badges([5, 3], [2, 1])).toEqual([
    ["S3 of S5", "Science readiness: declared S5, verified S3", "var(--accent)"],
    ["H1 of H2", "Silicon readiness: declared H2, verified H1", "var(--accent)"],
  ]);
  expect(badges([5, 2], [2, null])).toEqual([
    ["S2 of S5", "Science readiness: declared S5, verified S2", "var(--text-muted)"],
    ["none of H2", "Silicon readiness: declared H2, verified none", "var(--bg-tertiary)"],
  ]);
});

it("says that no science tier is proven, in the colour of the lowest one", () => {
  expect(badges([5, null], [null, null])[0]).toEqual(["none of S5", "Science readiness: declared S5, verified none", "var(--text-muted)"]);
});

it("says that a model is not enrolled on the silicon axis", () => {
  expect(badges([0, 0], [null, null])[1]).toEqual(["none", "Silicon readiness: not enrolled", "var(--bg-tertiary)"]);
});

it.each([
  [4, "", "T3 · engineering-verified · measured"], [3, "co-simulated", "T3 · engineering-verified · co-simulated"],
  [2, "", "T2 · scientifically curated · curated"], [2, "reviewed", "T2 · scientifically curated · reviewed"],
])("names evidence tier %i of kind %j", (tier, evidenceKind, said) => {
  expect(renderToStaticMarkup(<EvidenceTierBadge tier={tier} evidenceKind={evidenceKind} full />)).toContain(`>${said}</span>`);
  expect(renderToStaticMarkup(<EvidenceTierBadge tier={tier} evidenceKind={evidenceKind} />)).toContain(`>${said.slice(0, 2)}</span>`);
});

it("shows no badge below the curated bar and calls such a tier declared", () => {
  expect(renderToStaticMarkup(<EvidenceTierBadge tier={1} evidenceKind="measured" />)).toBe("");
  expect(tierMeta(1, "measured")).toEqual({ short: "T1", label: "declared", color: "var(--text-muted)", show: false });
});
