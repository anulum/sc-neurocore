// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation export builder tests
// @vitest-environment happy-dom

import { describe, expect, it } from "vitest";

import type { ReplayPack, SimulateResponse } from "./api/client";
import {
  replayPackBlob,
  replayPackExport,
  simulationExportArtefact,
  simulationExportPlan,
  simulationCsvExport,
  simulationCsvFilename,
  simulationCsvText,
  simulationJsonExport,
  simulationJsonFilename,
  simulationSvgExport,
  simulationSvgFilename,
  simulationSvgText,
} from "./simulationExports";

const result: SimulateResponse = {
  time: [0, 0.1, 0.2],
  states: {
    "v<bad>&": [-65, -64.5, -64],
    u: [0.1, 0.2, 0.3],
  },
  current_trace: [10, 10.5, 11],
  spikes: [1],
  spike_count: 1,
  stats: {} as SimulateResponse["stats"],
  dt: 0.1,
  n_steps: 3,
  model_name: "lif/model <x>",
  run_metadata: {} as SimulateResponse["run_metadata"],
};

describe("Studio simulation export builders", () => {
  it("sanitises simulation export filenames", () => {
    expect(simulationJsonFilename(result)).toBe("simulation_lif_model_x.json");
    expect(simulationCsvFilename(result)).toBe("simulation_lif_model_x.csv");
    expect(simulationSvgFilename(result)).toBe("sc_neurocore_lif_model_x.svg");
  });

  it("builds browser download artefacts with canonical filenames and MIME types", () => {
    const jsonExport = simulationJsonExport(result);
    const csvExport = simulationCsvExport(result);
    const svgExport = simulationSvgExport(result);

    expect(jsonExport.filename).toBe("simulation_lif_model_x.json");
    expect(jsonExport.blob.type).toBe("application/json");
    expect(csvExport.filename).toBe("simulation_lif_model_x.csv");
    expect(csvExport.blob.type).toBe("text/csv");
    expect(svgExport.filename).toBe("sc_neurocore_lif_model_x.svg");
    expect(svgExport.blob.type).toBe("image/svg+xml");
  });

  it("builds deterministic CSV output from result traces", () => {
    expect(simulationCsvText(result)).toBe([
      "time,v<bad>&,u,current",
      "0,-65,0.1,10",
      "0.1,-64.5,0.2,10.5",
      "0.2,-64,0.3,11",
    ].join("\n"));
  });

  describe("a simulation with a reduced display trace", () => {
    const custody: SimulateResponse = {
      ...result,
      time: [0.1, 0.3],
      states: { v: [-65, -64] },
      current_trace: [10, 11],
      n_steps: 3,
      spikes: [1, 2],
      spike_count: 2,
      raw: {
        schema_version: "studio.raw-trace.v1",
        included: true,
        element_count: 6,
        element_budget: 2_000_000,
        dt: 0.1,
        n_steps: 3,
        sample_time_ms: "(index + 1) * dt",
        drive_interval_ms: "[index * dt, (index + 1) * dt)",
        spike_indices: [1, 2],
        spike_times_ms: [0.2, 0.3],
        vector_snapshots_only: [],
        states: { v: [-65, -64.5, -64] },
        drive: [10, 10.5, 11],
      },
      display: {
        schema_version: "studio.display-projection.v1",
        method: "bucket-extrema",
        max_points: 2,
        bucket_count: 1,
        point_count: 2,
        sample_index: [0, 2],
        first_sample_included: true,
        final_sample_included: true,
        spikes_are_raw_steps: true,
      },
    };

    it("exports the full-resolution raw traces in CSV", () => {
      expect(simulationCsvText(custody)).toBe([
        "time,v,current",
        "0.1,-65,10",
        "0.2,-64.5,10.5",
        "0.30000000000000004,-64,11",
      ].join("\n"));
    });

    it("places SVG spike markers at recorded event times on the reduced axis", () => {
      const svg = simulationSvgText(custody);
      const markers = Array.from(svg.matchAll(/<line x1="([^"]+)" [^>]*stroke="#ff5252"/g), match => match[1]);
      // The display spans 0.1 to 0.3 ms over x=60..780. The two events
      // fall at its midpoint and right edge, even though 0.2 ms was dropped.
      expect(markers).toEqual(["420.0", "780.0"]);
    });
  });

  it("distinguishes clock and drive from authored state names in CSV", () => {
    const values = [-Number.MIN_VALUE, -1.2e-16, Number.MAX_VALUE];
    const csv = simulationCsvText({
      ...result, states: { time: values, current: values, v: values, 'label, "quoted"': values },
    });
    const [header, ...rows] = csv.split("\n");
    expect(header).toBe('time,state:time,state:current,v,"label, ""quoted""",current');
    expect(rows.map((row) => Number(row.split(",")[3]))).toEqual(values);
  });

  it("escapes SVG text labels sourced from model and state names", () => {
    const svg = simulationSvgText(result);

    expect(svg).toContain("v&lt;bad&gt;&amp;");
    expect(svg).toContain("lif/model &lt;x&gt;");
    expect(svg).not.toContain(">v<bad>&<");
    expect(svg).not.toContain(">lif/model <x><");
  });

  it("renders an SVG even when the result has no state traces", () => {
    const emptyResult: SimulateResponse = {
      ...result,
      states: {},
      time: [],
      current_trace: [],
      spikes: [],
      model_name: undefined,
    };

    expect(simulationSvgText(emptyResult)).toContain("<svg");
    expect(simulationSvgText(emptyResult)).toContain(">No data</text>");
    expect(simulationSvgText({ ...result, time: [] })).toContain(">No data</text>");
  });

  it("selects simulation export artefacts by kind", () => {
    expect(simulationExportArtefact("json", result).filename).toBe("simulation_lif_model_x.json");
    expect(simulationExportArtefact("csv", result).filename).toBe("simulation_lif_model_x.csv");
    expect(simulationExportArtefact("svg", result).filename).toBe("sc_neurocore_lif_model_x.svg");
  });

  it("plans available simulation export downloads with injectable writers", () => {
    const plan = simulationExportPlan("csv", result);

    expect(plan.available).toBe(true);
    if (!plan.available) {
      throw new Error("expected available simulation export plan");
    }

    const downloads: { filename: string; payload: Blob }[] = [];
    plan.writeArtefact((payload, filename) => {
      downloads.push({ filename, payload });
    });

    expect(plan.artefact.filename).toBe("simulation_lif_model_x.csv");
    expect(plan.artefact.blob.type).toBe("text/csv");
    expect(downloads).toEqual([{
      filename: "simulation_lif_model_x.csv",
      payload: plan.artefact.blob,
    }]);
  });

  it("plans no-op unavailable JSON and CSV exports", () => {
    const jsonPlan = simulationExportPlan("json", null);
    const csvPlan = simulationExportPlan("csv", null);

    expect(jsonPlan.available).toBe(false);
    expect(csvPlan.available).toBe(false);
    if (jsonPlan.available || csvPlan.available) {
      throw new Error("expected unavailable simulation export plans");
    }

    expect(jsonPlan.runFallback()).toBe(false);
    expect(csvPlan.runFallback()).toBe(false);
  });

  it("plans SVG canvas fallback when no simulation result exists", () => {
    const plan = simulationExportPlan("svg", null);

    expect(plan.available).toBe(false);
    if (plan.available) {
      throw new Error("expected unavailable SVG export plan");
    }

    expect(plan.runFallback()).toBe(false);
    let fallbackCount = 0;
    expect(plan.runFallback(() => {
      fallbackCount += 1;
      return true;
    })).toBe(true);
    expect(fallbackCount).toBe(1);
  });
});

it("preserves an exact full-domain seed in the downloaded simulation document", async () => {
  const exported = simulationJsonExport({ ...result, experiment: {
    schema_version: "studio.experiment-spec.v1", source: "ode",
    numerical: { method: "euler", family: "ode", dt: 0.1, dt_source: "request", substeps: 1, time_unit: "ms" },
    steps: { n_steps: 3, duration_requested_ms: 0.3, duration_effective_ms: 0.3, synchronous_limit: 100 },
    parameters: { tau: 10 }, initial_state: { v: 0 }, initial_state_source: "request",
    protocol: { kind: "constant", current: 10 },
    randomness: { kind: "diffusion-noise", seed: 9223372036854775807n, seed_source: "request",
      trial: "replay", effective_trial: "replay", generator: "PCG64" },
    backend: { selected: "python", rejected: [] }, runtime: { python: "controlled" },
    experiment_sha256: "c".repeat(64), cache: { key: "controlled", cacheable: true },
  } });
  expect(await exported.blob.text()).toContain('"seed": 9223372036854775807');
});

it("retains exact seed digits in replay pack download bytes", async () => {
  const pack: ReplayPack = {
    schema_version: "studio.replay-pack.v3", source: "ode",
    request: { seed: 9223372036854775807n }, experiment: { randomness: { seed: 9223372036854775807n } },
    experiment_sha256: "a".repeat(64), experiment_identity_sha256: "b".repeat(64),
    expectation: { spike_count: 0 }, environment: { python: "controlled" },
    runner: { module: "sc_neurocore.studio.replay_pack", command: "python -m sc_neurocore.studio.replay_pack", entrypoint: "main" },
  };
  expect(replayPackExport(pack).filename).toBe("replay_equations_bbbbbbbbbbbb.json");
  expect(replayPackExport({ ...pack, source: "model", request: { name: "LIF" } }).filename)
    .toBe("replay_LIF_bbbbbbbbbbbb.json");
  expect(replayPackExport({ ...pack, source: "model" }).filename).toBe("replay_custom_bbbbbbbbbbbb.json");
  const blob = replayPackBlob(pack);
  expect(blob.type).toBe("application/json");
  expect(await blob.text()).toContain('"seed": 9223372036854775807');
});

it("refuses CSV for declared raw omission while preserving JSON and display SVG", async () => {
  const omitted: SimulateResponse = { ...result, raw: {
    schema_version: "studio.raw-trace.v1", included: false,
    element_count: 2_100_000, element_budget: 2_000_000,
    dt: result.dt, n_steps: 100_000, sample_time_ms: "(index + 1) * dt",
    drive_interval_ms: "[index * dt, (index + 1) * dt)",
    spike_indices: result.spikes, spike_times_ms: [0.2], vector_snapshots_only: [],
    reason: "Raw traces exceed the data limit.",
  } };
  expect(() => simulationCsvText(omitted)).toThrow("CSV export requires full-resolution traces.");
  const plan = simulationExportPlan("csv", omitted);
  expect(plan.available).toBe(false);
  if (plan.available) throw new Error("An omitted full trace must not produce CSV");
  expect(plan.reason).toContain("Raw traces exceed the data limit.");
  expect(plan.runFallback()).toBe(false);
  const json = simulationExportPlan("json", omitted);
  const svg = simulationExportPlan("svg", omitted);
  if (!json.available || !svg.available) throw new Error("Display documents remain available");
  expect(await json.artefact.blob.text()).toContain('"included": false');
  expect(await svg.artefact.blob.text()).toContain("<svg");
});

it.each([2000, 2001, 3999, 5000, 150000])("preserves the trace boundaries and narrow extrema over %i samples", length => {
  const time = Array.from({ length }, (_, i) => i);
  const v = Array<number>(length).fill(0);
  v[1] = 10;
  v[2] = -10;
  v[6] = 8;
  v[length - 1] = 5;
  const svg = simulationSvgText({ ...result, time, states: { v }, dt: 1, n_steps: length, spikes: [] });
  const points = /<polyline points="([^"]+)"/.exec(svg)?.[1]?.split(" ");
  if (!points) throw new Error("Missing voltage polyline");
  expect(points.length).toBeLessThanOrEqual(2000);
  if (length === 2000) expect(points).toHaveLength(length);
  expect(points[0]).toBe("60.0,190.0");
  expect(points.at(-1)).toBe("780.0,105.0");
  const y = points.map(pair => pair.split(",")[1]);
  expect(y).toContain("20.0");
  expect(y.indexOf("360.0")).toBeGreaterThan(y.indexOf("20.0"));
  if (length === 3999) expect(y).toContain("54.0");
  expect(svg).toContain(">State value</text>");
});

it("labels only a declared unit shared by every displayed state", () => {
  const states = { x: [1, 2, 3], y: [4, 5, 6] };
  const plot = (units: string[]) => simulationSvgText({ ...result, states, state_layout: {
    schema_version: "studio.state-layout.v1", source: "equations", schema_profile: "",
    recorded: ["x", "y"], complete: true, incomplete_reasons: [], undeclared_mutable: [], custody_notes: [],
    variables: units.map((unit, index) => ({ name: index ? "y" : "x", role: "biological", unit,
      meaning: "", declared_init: 0, kind: "scalar", shape: [], observable: true, reason: "", trace: "per-step" })),
  } });
  expect(plot(["a&b", "a&b"])).toContain(">a&amp;b</text>");
  expect(plot(["mV", "nA"])).toContain(">State value</text>");
  expect(plot(["mV"])).toContain(">State value</text>");
  expect(plot(["", ""])).toContain(">State value</text>");
});

it("exports a single sample and an unnamed run without invalid coordinates or empty stems", () => {
  const single = { ...result, time: [0], states: { v: [-65] }, n_steps: 1, spikes: [0], model_name: " " };
  expect(simulationSvgFilename(single)).toBe("sc_neurocore_custom.svg");
  expect(simulationJsonFilename({ ...single, model_name: "///" })).toBe("simulation_custom.json");
  const svg = simulationSvgText({ ...single, model_name: undefined });
  expect(svg).not.toContain(">undefined<");
  expect(svg).toContain('points="60.0,360.0"');
  expect(svg).not.toMatch(/NaN|Infinity/);
});

it("keeps missing legacy samples blank and projects events by step when their time is absent", () => {
  const legacy = { ...result, states: { v: [-65, -64] }, current_trace: [10], spikes: [3] };
  expect(simulationCsvText(legacy)).toBe("time,v,current\n0,-65,10\n0.1,-64,\n0.2,,");
  const svg = simulationSvgText({ ...result, time: [0, 0.2, 0.4], spikes: [3] });
  expect(svg).toContain('<line x1="600.0" y1="20" x2="600.0" y2="28" stroke="#ff5252"');
});
