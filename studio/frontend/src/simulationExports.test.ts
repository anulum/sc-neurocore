// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation export builder tests

import { describe, expect, it } from "vitest";

import type { ReplayPack, SimulateResponse } from "./api/client";
import {
  replayPackBlob,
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
    schema_version: "studio.replay-pack.v2", source: "ode",
    request: { seed: 9223372036854775807n }, experiment: { randomness: { seed: 9223372036854775807n } },
    experiment_sha256: "a".repeat(64), experiment_identity_sha256: "b".repeat(64),
    expectation: { spike_count: 0 }, environment: { python: "controlled" },
    runner: { module: "sc_neurocore.studio.replay_pack", command: "python -m sc_neurocore.studio.replay_pack", entrypoint: "main" },
  };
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
