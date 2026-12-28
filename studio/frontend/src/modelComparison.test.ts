// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the rows of the model comparison

import { describe, expect, it } from "vitest";

import type { ModelSummary } from "./api/client";
import { buildComparisonRows, toggledComparison } from "./modelComparison";

const summary = (o: Partial<ModelSummary>): ModelSummary =>
  ({
    name: "X", module: "x", category: "c", tier: 2, evidence_kind: "curated",
    category_slug: "c", category_source: "declared", family: "Fam", maturity: "validated",
    metadata_state: "available", metadata_error: null,
    identity_kind: "source-literature", counts_in_source_catalogue: true,
    public_label: "", aliases: [],
    biophysical_detail: "", n_state_vars: 2, n_params: 5, state_var_names: [],
    docstring: "", display_name: "X", provenance: null,
    ...o,
  }) as ModelSummary;

describe("toggledComparison", () => {
  it("adds a model behind the others and takes it out again", () => {
    expect(toggledComparison(["A"], "B", 2)).toEqual(["A", "B"]);
    expect(toggledComparison(["A", "B"], "A", 2)).toEqual(["B"]);
  });

  it("takes no model that has no place", () => {
    expect(toggledComparison(["A", "B"], "C", 2)).toEqual(["A", "B"]);
  });
});

describe("buildComparisonRows", () => {
  it("returns no rows for an empty selection", () => {
    expect(buildComparisonRows([])).toEqual([]);
  });

  it("aligns each attribute's values positionally with the models", () => {
    const rows = buildComparisonRows([
      summary({ name: "A", tier: 3, n_params: 7, provenance: { authors: [], year: null, doi: "10.1/a", paper_title: "", url: "", citeable: true } }),
      summary({ name: "B", tier: 1, family: "Other", maturity: "experimental" }),
    ]);
    const byLabel = Object.fromEntries(rows.map((r) => [r.label, r.values]));
    expect(byLabel.evidence).toEqual(["T3 verified", "T1 declared"]);
    expect(byLabel.params).toEqual(["7", "5"]);
    expect(byLabel.doi).toEqual(["10.1/a", "—"]);
    expect(byLabel.family).toEqual(["Fam", "Other"]);
  });

  it("shows a tier that this page has no word for by its number", () => {
    const evidence = buildComparisonRows([summary({ tier: 0 }), summary({ tier: 4 })]).find(({ label }) => label === "evidence");
    expect(evidence?.values).toEqual(["T0", "T4"]);
  });
});
