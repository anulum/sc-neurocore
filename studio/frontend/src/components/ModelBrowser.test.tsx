// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { ModelBehavior, ModelScanMetadata } from "../api/client";
import {
  CatalogueHealth,
  buildModelScanEvidenceItems,
  catalogueQueryFor,
  facetEntries,
  filterAndGroupModels,
} from "./ModelBrowser";
import type { ModelFacets } from "../api/client";
import type { ModelScanJobViewState } from "../modelScanJob";
import { initialModelScanJobState } from "../modelScanJob";

const mockScan: {
  busy: boolean;
  canSubmit: boolean;
  phaseLabel: string;
  startScan: ReturnType<typeof vi.fn>;
  state: ModelScanJobViewState;
} = {
  busy: false,
  canSubmit: true,
  phaseLabel: "Scan",
  startScan: vi.fn(),
  state: initialModelScanJobState(),
};

vi.mock("../useModelScanJob", () => ({
  useModelScanJob: () => mockScan,
}));

vi.mock("../stores/studio", () => ({
  useStudioStore: () => ({
    models: [
      {
        name: "LIFNeuron",
        category: "IF",
        family: "IF",
        tier: 2,
        science_tier: 3,
        silicon_tier: null,
        science_label: "S3",
        silicon_label: "none",
        validation_metric: "parity",
        integration_method: "euler",
        terminal_silicon_tier: "H1",
        terminal_reason: "RTL parity target met.",
        behavior_tags: ["tonic"],
        description: "LIF",
        maturity: "validated",
        evidence_kind: "publication",
        provenance: { doi: "10.1000/lif" },
        state_var_names: ["v"],
        n_params: 2,
      },
      {
        name: "ThetaNeuron",
        category: "IF",
        family: "IF",
        tier: 2,
        science_tier: 2,
        silicon_tier: null,
        science_label: "S2",
        silicon_label: "none",
        validation_metric: "none",
        integration_method: "exact",
        terminal_silicon_tier: "",
        terminal_reason: "",
        behavior_tags: [],
        description: "Theta",
        maturity: "experimental",
        evidence_kind: "curated",
        provenance: null,
        state_var_names: ["theta"],
        n_params: 1,
      },
    ],
    selectedModelName: "LIFNeuron",
    modelFilter: "",
    loadModels: vi.fn(),
    selectModel: vi.fn(),
    setModelFilter: vi.fn(),
  }),
}));

vi.mock("../api/client", async () => {
  const actual = await vi.importActual<typeof import("../api/client")>("../api/client");
  return {
    ...actual,
    fetchModelFacets: async () => null,
  };
});

interface BrowseModel {
  name: string;
  category: string;
  family: string;
  tier: number;
  science_tier: number;
  silicon_tier: number | null;
}

const CATALOGUE: BrowseModel[] = [
  {
    name: "AdExNeuron",
    category: "Integrate-and-Fire",
    family: "Integrate-and-Fire",
    tier: 2,
    science_tier: 5,
    silicon_tier: 1,
  },
  {
    name: "GLIFNeuron",
    category: "Integrate-and-Fire",
    family: "Integrate-and-Fire",
    tier: 3,
    science_tier: 3,
    silicon_tier: 0,
  },
  {
    name: "GolgiCell",
    category: "Cerebellar",
    family: "Cerebellar",
    tier: 1,
    science_tier: 1,
    silicon_tier: null,
  },
  {
    name: "RulkovMapNeuron",
    category: "Map-based",
    family: "Map-based",
    tier: 3,
    science_tier: 5,
    silicon_tier: 2,
  },
];

const NONE: Record<string, ModelBehavior> = {};

const scanMetadata: ModelScanMetadata = {
  current: 10,
  duration: 100,
  error_count: 2,
  evidence_classification: "analysis",
  failed_models: [
    { name: "DendriticNMDANeuron", category: "Synaptic", error_type: "TypeError", error_message: "needs glutamate" },
    { name: "ChayKeizerNeuron", category: "Bursting", error_type: "ValueError", error_message: "outside safety envelope" },
  ],
  input_sha256: "1".repeat(64),
  model_count: 118,
  pattern_counts: { bursting: 7, silent: 20, tonic: 91 },
  result_sha256: "2".repeat(64),
  schema_version: "studio.model-scan.v1",
  status: "completed",
};

describe("ModelBrowser", () => {
  it("builds path-free model-scan evidence labels", () => {
    expect(buildModelScanEvidenceItems(scanMetadata)).toEqual([
      { label: "class", value: "analysis" },
      { label: "status", value: "completed" },
      { label: "models", value: "118" },
      { label: "errors", value: "2" },
      { label: "in", value: "1111111111" },
      { label: "out", value: "2222222222" },
    ]);
  });

  it("omits evidence labels before a scan completes", () => {
    expect(buildModelScanEvidenceItems(null)).toEqual([]);
  });

  it("renders Scan control from job phase and shows path-free job error", async () => {
    mockScan.busy = false;
    mockScan.canSubmit = true;
    mockScan.phaseLabel = "Scan";
    mockScan.state = initialModelScanJobState();
    const { default: ModelBrowser } = await import("./ModelBrowser");
    const idle = renderToStaticMarkup(<ModelBrowser />);
    expect(idle).toContain("data-testid=\"model-scan-job-button\"");
    expect(idle).toContain("Scan");
    expect(idle).toContain("data-testid=\"model-contract-LIFNeuron\"");
    expect(idle).toContain("validation parity");
    expect(idle).toContain("integrator");
    expect(idle).toContain("euler");
    expect(idle).toContain("terminal");
    expect(idle).toContain("RTL parity target met.");
    expect(idle).toContain("data-testid=\"model-contract-ThetaNeuron\"");
    expect(idle).toContain("terminal none: no terminal silicon target declared");
    expect(idle).not.toContain("data-testid=\"model-scan-job-error\"");

    mockScan.busy = true;
    mockScan.canSubmit = false;
    mockScan.phaseLabel = "running";
    mockScan.state = {
      ...initialModelScanJobState(),
      phase: "running",
      jobId: "sj_scan_1",
      statusRoute: "/api/studio/jobs/sj_scan_1",
    };
    const running = renderToStaticMarkup(<ModelBrowser />);
    expect(running).toContain("running");
    expect(running).toContain("data-testid=\"model-scan-job-status\"");
    expect(running).toContain("sj_scan_1");
    expect(running).toContain("disabled");

    mockScan.busy = false;
    mockScan.canSubmit = true;
    mockScan.phaseLabel = "failed";
    mockScan.state = {
      ...initialModelScanJobState(),
      phase: "failed",
      error: "budget_exceeded",
    };
    const failed = renderToStaticMarkup(<ModelBrowser />);
    expect(failed).toContain("data-testid=\"model-scan-job-error\"");
    expect(failed).toContain("budget_exceeded");
    // No scan evidence (its "class" label) is shown for a failed scan.
    expect(failed).not.toMatch(/>class</);
  });

  it("lets a model be chosen by keyboard and names its source link", async () => {
    const { default: ModelBrowser } = await import("./ModelBrowser");
    const html = renderToStaticMarkup(<ModelBrowser />);
    // Each row is a list item whose name is a real button; the chosen one is current.
    expect(html).toContain("role=\"list\" aria-label=\"IF models\"");
    expect(html).toMatch(/<button type="button" class="model-row-select" aria-current="true"[^>]*>(?:(?!<\/button>).)*LIF/s);
    // A row that is not chosen is not current; its name and description are its own spans.
    expect(html).toMatch(
      /<button type="button" class="model-row-select" aria-labelledby="[^"]*ThetaNeuron-name[^"]*" aria-describedby="[^"]*ThetaNeuron-contract" style="[^"]*" title="ThetaNeuron: Theta" id="[^"]*ThetaNeuron">/,
    );
    // The DOI link says which model's source it is, not only "DOI".
    expect(html).toContain("aria-label=\"DOI 10.1000/lif (LIFNeuron source)\"");
    // A link is never nested inside the selecting button.
    expect(html).not.toMatch(/<button[^>]*model-row-select(?:(?!<\/button>).)*<a /s);
  });

  it("exposes how many models the search leaves as a status, so a narrowed list is announced", async () => {
    const { default: ModelBrowser } = await import("./ModelBrowser");
    const html = renderToStaticMarkup(<ModelBrowser />);
    // The count is the status's whole text; the behaviour tally beside it is not
    // announced on every keystroke.
    expect(html).toMatch(/<span role="status">\d+\/\d+ models<\/span>/);
  });

  it("groups every model by family before the catalogue query has answered", () => {
    const grouped = filterAndGroupModels(CATALOGUE, { matched: null, patternFilter: "", behaviors: NONE });
    expect(Object.keys(grouped).sort()).toEqual([
      "Cerebellar",
      "Integrate-and-Fire",
      "Map-based",
    ]);
    expect((grouped["Integrate-and-Fire"] ?? []).map((m) => m.name)).toEqual([
      "AdExNeuron",
      "GLIFNeuron",
    ]);
  });

  it("keeps only the models the catalogue query admitted", () => {
    const grouped = filterAndGroupModels(CATALOGUE, {
      matched: new Set(["GLIFNeuron", "RulkovMapNeuron"]),
      patternFilter: "",
      behaviors: NONE,
    });
    expect(Object.values(grouped).flat().map((m) => m.name).sort()).toEqual([
      "GLIFNeuron",
      "RulkovMapNeuron",
    ]);
    expect(filterAndGroupModels(CATALOGUE, { matched: new Set(), patternFilter: "", behaviors: NONE }))
      .toEqual({});
  });

  it("applies the live scan pattern, which only this browser holds, on top", () => {
    const behaviors: Record<string, ModelBehavior> = {
      AdExNeuron: {
        name: "AdExNeuron", category: "Integrate-and-Fire", pattern: "bursting",
        description: "", rate_hz: 12, spike_count: 24,
      },
      GLIFNeuron: {
        name: "GLIFNeuron", category: "Integrate-and-Fire", pattern: "tonic",
        description: "", rate_hz: 8, spike_count: 16,
      },
    };
    const grouped = filterAndGroupModels(CATALOGUE, {
      matched: new Set(["AdExNeuron", "GLIFNeuron", "GolgiCell"]),
      patternFilter: "bursting",
      behaviors,
    });
    expect(Object.values(grouped).flat().map((m) => m.name)).toEqual(["AdExNeuron"]);
  });

  it("asks the server for proven readiness, never declared tiers", () => {
    expect(catalogueQueryFor("map", "Map-based", "chaotic", {
      minVerifiedScience: 3,
      minVerifiedSilicon: 1,
      verifiedPerfectOnly: true,
    })).toEqual({
      text: "map",
      family: "Map-based",
      behavior: "chaotic",
      min_verified_science: 3,
      min_verified_silicon: 1,
      verified_perfect_only: true,
    });
  });

  it("orders facet counts largest first, then by name", () => {
    expect(facetEntries({ tonic: 2, bursting: 5, adapting: 2 })).toEqual([
      ["bursting", 5],
      ["adapting", 2],
      ["tonic", 2],
    ]);
  });

  it("says nothing about corpus health while every descriptor reads", () => {
    const facets: ModelFacets = {
      total: 3,
      corpus_revision: "0123456789abcdef",
      metadata_states: { available: 3, unavailable: 0, invalid: 0 },
      invalid_models: [],
      identity_kinds: {},
      source_catalogue_total: 0,
      families: [],
      maturities: {},
      behaviors: [],
    };

    expect(renderToStaticMarkup(<CatalogueHealth facets={facets} />)).toBe("");
  });

  it("names the models whose metadata could not be read", () => {
    const facets: ModelFacets = {
      total: 3,
      corpus_revision: "fedcba9876543210",
      metadata_states: { available: 1, unavailable: 0, invalid: 2 },
      invalid_models: ["AdExNeuron", "LIFNeuron"],
      identity_kinds: { "source-literature": 1 },
      source_catalogue_total: 1,
      families: [],
      maturities: {},
      behaviors: [],
    };

    const markup = renderToStaticMarkup(<CatalogueHealth facets={facets} />);

    expect(markup).toContain("2 of 3 models have unreadable metadata");
    expect(markup).toContain("AdExNeuron");
    expect(markup).toContain("LIFNeuron");
    expect(markup).toContain('role="alert"');
  });

  it("renders nothing before the facets have loaded", () => {
    expect(renderToStaticMarkup(<CatalogueHealth facets={null} />)).toBe("");
  });
});
