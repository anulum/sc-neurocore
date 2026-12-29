// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation export builder tests
// @vitest-environment happy-dom

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { createCanvas, loadImage } from "@napi-rs/canvas";
import { describe, expect, it } from "vitest";

import type { ReplayPack, SimulateResponse } from "./api/client";
import {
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
    schema_version: "studio.experiment-spec.v2", source: "ode",
    numerical: { method: "euler", family: "ode", dt: 0.1, dt_source: "request", substeps: 1, time_unit: "ms" },
    steps: { n_steps: 3, duration_requested_ms: 0.3, duration_effective_ms: 0.3 },
    parameters: { tau: 10 }, initial_state: { v: 0 }, initial_state_source: "request",
    protocol: { kind: "constant", current: 10 },
    randomness: { kind: "diffusion-noise", seed: 9223372036854775807n, seed_source: "request",
      trial: "replay", effective_trial: "replay", generator: "PCG64" },
    backend: { selected: "python", rejected: [] }, runtime: { python: "controlled" },
    experiment_sha256: "c".repeat(64), cache: { key: "controlled", cacheable: true },
  } });
  expect(await exported.blob.text()).toContain('"seed": 9223372036854775807');
});

it("names a replay pack by its experiment and keeps the bytes that came", async () => {
  const pack: ReplayPack = {
    schema_version: "studio.replay-pack.v4", source: "ode",
    request: { seed: 9223372036854775807n }, experiment: { randomness: { seed: 9223372036854775807n } },
    experiment_sha256: "a".repeat(64), experiment_identity_sha256: "b".repeat(64),
    expectation: { spike_count: 0 }, environment: { python: "controlled" },
    runner: { module: "sc_neurocore.studio.replay_pack", command: "python -m sc_neurocore.studio.replay_pack", entrypoint: "main" },
  };
  const answer = '{"samples":[-0.0,1000.0],"seed":9223372036854775807}';
  const file = new Blob([answer], { type: "application/json" });
  expect(replayPackExport(file, pack).filename).toBe("replay_equations_bbbbbbbbbbbb.json");
  expect(replayPackExport(file, { ...pack, source: "model", request: { name: "LIF" } }).filename)
    .toBe("replay_LIF_bbbbbbbbbbbb.json");
  expect(replayPackExport(file, { ...pack, source: "model" }).filename).toBe("replay_custom_bbbbbbbbbbbb.json");
  const { blob } = replayPackExport(file, pack);
  expect(blob.type).toBe("application/json");
  expect(await blob.text()).toBe(answer);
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
  expect(svg).toContain('points="60.0,190.0"');
  expect(svg).not.toMatch(/NaN|Infinity/);
});

it("keeps missing legacy samples blank and projects events by step when their time is absent", () => {
  const legacy = { ...result, states: { v: [-65, -64] }, current_trace: [10], spikes: [3] };
  expect(simulationCsvText(legacy)).toBe("time,v,current\n0,-65,10\n0.1,-64,\n0.2,,");
  const svg = simulationSvgText({ ...result, time: [0, 0.2, 0.4], spikes: [3] });
  expect(svg).toContain('<line x1="600.0" y1="20" x2="600.0" y2="28" stroke="#ff5252"');
});

/**
 * Read an exported picture.
 *
 * @param run - The run it shows.
 * @returns Its marks, the caption beside the name of the time axis, the numbers of the vertical axis and the vertices of its lines.
 */
function picture(run: SimulateResponse) {
  const document = new DOMParser().parseFromString(simulationSvgText(run), "image/svg+xml");
  const texts = Array.from(document.querySelectorAll('text[font-size="9"]'), (text) => ({
    text: text.textContent, x: Number(text.getAttribute("x")), y: Number(text.getAttribute("y")),
  }));
  return {
    marks: Array.from(document.querySelectorAll('line[stroke="#ff5252"]'), (mark) =>
      ["x1", "y1", "x2", "y2"].map((name) => Number(mark.getAttribute(name)))),
    caption: texts.filter(({ x, y }) => x === 780 && y === 395).map(({ text }) => text),
    axis: texts.filter(({ x }) => x === 55),
    vertices: Array.from(document.querySelectorAll("polyline"), (line) =>
      (line.getAttribute("points") ?? "").split(" ").map((pair) => pair.split(",").map(Number))),
  };
}

/**
 * A run of one trace whose plot has a column for each millisecond.
 *
 * @param spike_times_ms - When it fired.
 * @returns The run, which lasts from 0 to 720 ms.
 */
function firing(spike_times_ms: number[]): SimulateResponse {
  return { ...result, time: [0, 720], states: { v: [0, 0] }, dt: 720, n_steps: 2, raw: {
    schema_version: "studio.raw-trace.v1", included: false, element_count: 1, element_budget: 0, dt: 720, n_steps: 2,
    sample_time_ms: "(index + 1) * dt", drive_interval_ms: "[index * dt, (index + 1) * dt)", spike_indices: [], spike_times_ms,
    vector_snapshots_only: [], reason: "Too many.",
  } };
}

/** Numbers as they are, or those of an even row: `first + step * i`. */
type CommonNumbers = number[] | { first: number; step: number; count: number };

/** One case of the table that the service's own picture is tested with too. A field that is left out is not looked at. */
interface CommonCase {
  name: string;
  time: CommonNumbers;
  states: Record<string, CommonNumbers>;
  spike_times_ms?: CommonNumbers;
  caption?: string;
  marks?: string[] | { count: number; first: string; last: string };
  axis?: string[];
  lines?: Record<string, [string, string][]>;
}

describe("an exported picture shows what the service's picture of the same run shows", () => {
  const table = JSON.parse(readFileSync(join(import.meta.dirname, "../../../tests/fixtures/studio_svg_picture_cases.json"), "utf8")) as CommonCase[];
  const numbers = (given: CommonNumbers) =>
    Array.isArray(given) ? given : Array.from({ length: given.count }, (_, i) => given.first + given.step * i);

  it.each(table.map((row) => [row.name, row] as const))("%s", (_, row) => {
    const run = firing(numbers(row.spike_times_ms ?? []));
    run.time = numbers(row.time);
    run.states = Object.fromEntries(Object.entries(row.states).map(([name, values]) => [name, numbers(values)]));
    const document = new DOMParser().parseFromString(simulationSvgText(run), "image/svg+xml");
    const all = (selector: string, name: string) =>
      Array.from(document.querySelectorAll(selector), (element) => element.getAttribute(name));
    const { caption, axis } = picture(run);
    const marks = all('line[stroke="#ff5252"]', "x1");
    // Only what the row states is compared, and every row states something.
    const shown = {
      caption: caption.join(), axis: axis.map(({ text }) => text),
      marks: Array.isArray(row.marks) ? marks : { count: marks.length, first: marks[0], last: marks.at(-1) },
      lines: Object.fromEntries(all("polyline", "points").map((points, i) =>
        [Object.keys(run.states)[i] ?? "", (points ?? "").split(" ").map((pair) => pair.split(","))])),
    };
    const { caption: said, marks: marked, axis: numbered, lines } = row;
    const stated = Object.entries({ caption: said, marks: marked, axis: numbered, lines }).filter(([, value]) => value !== undefined);
    expect(stated).not.toHaveLength(0);
    expect(shown).toMatchObject(Object.fromEntries(stated));
  });
});

describe("the spikes in an exported picture", () => {
  it.each([[1, "1 spike"], [15, "15 spikes"], [210, "210 spikes"]])(
    "have a mark each when there are %i", (count, said) => {
      const times = Array.from({ length: count }, (_, i) => 3 * i + 0.5);
      const { marks, caption } = picture(firing(times));
      expect(marks).toEqual(times.map((time) => [60 + time, 20, 60 + time, 28]));
      expect(caption).toEqual([said]);
    });

  it("are all there for a result that was saved before spike times were recorded", () => {
    const { marks, caption } = picture({ ...result, time: [0, 240, 480, 720], states: { v: [0, 0, 0, 0] }, spikes: [0, 1, 3] });
    expect(marks.map(([x]) => x)).toEqual([60, 300, 780]);
    expect(caption).toEqual(["3 spikes"]);
  });

  it("are seen one by one although many fall together before them", () => {
    const together = Array.from({ length: 300 }, (_, i) => 10.2 + i / 1000);
    const { marks, caption } = picture(firing([...together, 11, 650.4, 720]));
    // The mark stands where the first spike of its column is.
    expect(marks.map(([x]) => x)).toEqual([70.2, 71, 710.4, 780]);
    expect(caption).toEqual(["303 spikes, 4 marks"]);
  });
});

describe("a run of one step in an exported picture", () => {
  const squares = (run: SimulateResponse) => Array.from(
    new DOMParser().parseFromString(simulationSvgText(run), "image/svg+xml").querySelectorAll('rect[width="4"]'),
    (square) => ["x", "y", "height", "fill"].map((name) => square.getAttribute(name)),
  );

  it("is a square for each trace, in its colour, because one sample has no line", () => {
    // The time axis has no length, so the sample stands at its beginning; -65 and -55 are the ends of the vertical axis.
    expect(squares({ ...result, time: [0.1], states: { v: [-65], u: [-55] }, dt: 0.1, n_steps: 1, spikes: [] })).toEqual([
      ["58.0", "358.0", "4", "#4fc3f7"], ["58.0", "18.0", "4", "#81c784"],
    ]);
  });

  it("is painted at the recorded level of each state when the file is opened", async () => {
    const svg = simulationSvgText({ ...result, time: [1], states: { v: [-65], w: [10] }, n_steps: 1, spikes: [] });
    const ctx = createCanvas(800, 400).getContext("2d");
    ctx.drawImage(await loadImage(Buffer.from(svg)), 0, 0);
    // Beside the axes, whose own lines lie over the middle of each square and reach half a pixel to either side.
    expect([...ctx.getImageData(61, 358, 1, 1).data]).toEqual([79, 195, 247, 255]);
    expect([...ctx.getImageData(61, 21, 1, 1).data]).toEqual([129, 199, 132, 255]);
  });

  it("is a line without squares as soon as there are two samples", () => {
    expect(squares({ ...result, time: [0.1, 0.2], states: { v: [-65, -60] }, dt: 0.1, n_steps: 2, spikes: [] })).toEqual([]);
  });
});

describe("the scale of an exported picture", () => {
  /** The picture of a run with these states over three samples. */
  const drawn = (states: Record<string, number[]>) => picture({ ...result, states });
  const greatest = Number.MAX_VALUE;

  it.each([
    ["a narrow range", { m: [0, 0.04, 0.01] }, ["0.000", "0.010", "0.020", "0.030", "0.040"], [360, 20, 275]],
    ["a range across zero", { i: [-0.3, 0.1, 0] }, ["-0.30", "-0.20", "-0.10", "0.00", "0.10"], [360, 20, 105]],
    ["the last numbers without a power of ten", { v: [0, 999_999, 0] }, ["0.0", "249999.8", "499999.5", "749999.3", "999999.0"], [360, 20, 360]],
    ["the first with one", { v: [0, 1e6, 0] }, ["0", "2.50e+5", "5.00e+5", "7.50e+5", "1.00e+6"], [360, 20, 360]],
    ["the smallest numbers there are", { v: [0, 4e-320, 2e-320] }, ["0", "1.0e-320", "2.0e-320", "3.0e-320", "4.0e-320"], [360, 20, 190]],
    ["the greatest one from a value below zero", { v: [-(2 ** 970), greatest, 0] }, ["0", "4.49e+307", "8.99e+307", "1.35e+308", "1.80e+308"], [360, 20, 360]],
  ])("tells %s apart, and each number stands at its own line", (_, states, texts, heights) => {
    const { axis, vertices } = drawn(states);
    expect(axis.map(({ text }) => text)).toEqual(texts);
    expect(axis.map(({ y }) => y)).toEqual([363, 278, 193, 108, 23]);
    expect(vertices).toEqual([heights.map((y, i) => [60 + 360 * i, y])]);
  });

  it("keeps two states apart whose difference is no number any more", () => {
    const { vertices } = drawn({ v: [1e308, 1e308, 1e308], w: [-1e308, -1e308, -1e308] });
    expect(vertices).toEqual([[[60, 20], [420, 20], [780, 20]], [[60, 360], [420, 360], [780, 360]]]);
  });
});
