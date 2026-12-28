// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — studioAnalysisJobSelection pure resolver tests
import { describe, expect, it } from "vitest";

import { buildAnalysisJobRequest } from "./analysisJobRequest";
import {
  buildStudioAnalysisJobSelection,
  type StudioAnalysisJobSelectionInput,
} from "./studioAnalysisJobSelection";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";

const modelParams = { tau: 10, capacitance: 1, e_l: -65 };
const odeParams = { tau: 20, e_l: -65, C: 1 };
const base: Omit<StudioAnalysisJobSelectionInput, "analysis"> = {
  sourceMode: "model",
  modelParams,
  odeParams,
  sweepParam: "tau",
  sweepParamY: "capacitance",
};
const simInput = studioSimulationConfigInput({
  sourceMode: "model",
  selectedModelName: "lif",
  modelParams,
  equations: ["dv/dt = 0"],
  threshold: "v > -50",
  reset: "v = -65",
  detection: "level",
  odeParams,
  odeInit: { v: -65 },
  dt: 0.1,
  duration: 100,
  current: 12,
  protocol: "constant",
  frequencyHz: 10,
  seed: null,
  trial: "replay",
});

describe("catalogue seed sweep selection", () => {
  const seedDomain = { min: 0, max: 65535, default: 44257 };
  it.each([
    [194, 174, 213],
    [0, 0, 39],
    [65535, 65496, 65535],
    [194n, 174, 213],
  ])("builds a bounded integral grid for seed %s", (seed, min, max) => {
    const selected = buildStudioAnalysisJobSelection({
      ...base, analysis: "bifurcation", sweepParam: "seed", seedSweep: { domain: seedDomain, seed },
    });
    if (!selected.ok) throw new Error(selected.error);
    const body = buildAnalysisJobRequest({
      ...simInput, seed, modelParams: { ...modelParams, seed }, trial: "fresh",
    }, selected.selection);
    expect(body).toMatchObject({ ok: true, value: { payload: {
      sweep_min: min, sweep_max: max, sweep_steps: 40, trial: "replay",
    } } });
    if (!body.ok) throw new Error(body.error);
    expect(body.value.payload.seed).toBeUndefined();
    expect(body.value.payload.params).toEqual(modelParams);
  });

  it.each([
    [null, "analysis_selection_seed_sweep_unavailable"],
    [{ domain: { ...seedDomain, max: 2 ** 53 }, seed: 14 }, "analysis_selection_seed_sweep_unavailable"],
    [{ domain: { ...seedDomain, max: 2 }, seed: 1 }, "analysis_selection_seed_sweep_unavailable"],
    [{ domain: seedDomain, seed: null }, "analysis_selection_seed_sweep_value_invalid"],
    [{ domain: seedDomain, seed: 194.5 }, "analysis_selection_seed_sweep_value_invalid"],
    [{ domain: seedDomain, seed: -1 }, "analysis_selection_seed_sweep_value_invalid"],
    [{ domain: seedDomain, seed: 65536 }, "analysis_selection_seed_sweep_value_invalid"],
    [{ domain: seedDomain, seed: 2n ** 53n + 1n }, "analysis_selection_seed_sweep_value_invalid"],
  ] as const)("refuses an unavailable or inexact plotting seed", (seedSweep, error) => {
    expect(buildStudioAnalysisJobSelection({
      ...base, analysis: "bifurcation", sweepParam: "seed", seedSweep,
    })).toEqual({ ok: false, error });
  });

  it("keeps authored coefficients named seed decimal and independent of replay", () => {
    const selected = buildStudioAnalysisJobSelection({
      ...base, sourceMode: "ode", odeParams: { seed: 0.5 }, analysis: "bifurcation", sweepParam: "seed",
    });
    if (!selected.ok) throw new Error(selected.error);
    expect(buildAnalysisJobRequest({
      ...simInput, sourceMode: "ode", odeParams: { seed: 0.5 }, seed: 47,
    }, selected.selection)).toMatchObject({ ok: true, value: { payload: {
      seed: 47, params: { seed: 0.5 }, sweep_min: 0.1, sweep_max: 1.5, sweep_steps: 40,
    } } });
  });
});

describe("buildStudioAnalysisJobSelection success", () => {
  it("resolves fi_curve and sensitivity in both modes without sweeps", () => {
    for (const sourceMode of ["model", "ode"] as const) {
      for (const analysis of ["fi_curve", "sensitivity"] as const) {
        const result = buildStudioAnalysisJobSelection({
          ...base,
          sourceMode,
          analysis,
          sweepParam: "",
          sweepParamY: "",
        });
        expect(result).toEqual({
          ok: true,
          label: analysis === "fi_curve" ? "f-I curve" : "sensitivity",
          selection: { analysis },
        });
        if (result.ok) {
          expect(buildAnalysisJobRequest(simInput, result.selection).ok).toBe(true);
        }
      }
    }
  });

  it("resolves bifurcation and heatmap from active mode with trimmed names", () => {
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "bifurcation",
        sweepParam: "  tau  ",
      }),
    ).toEqual({
      ok: true,
      label: "bifurcation",
      selection: {
        analysis: "bifurcation",
        sweep: { sweepParam: "tau", parameterValue: 10 },
      },
    });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        sourceMode: "ode",
        analysis: "bifurcation",
        sweepParam: "tau",
      }),
    ).toEqual({
      ok: true,
      label: "bifurcation",
      selection: {
        analysis: "bifurcation",
        sweep: { sweepParam: "tau", parameterValue: 20 },
      },
    });

    const heatModel = buildStudioAnalysisJobSelection({
      ...base,
      analysis: "heatmap",
      sweepParam: " tau ",
      sweepParamY: " capacitance ",
    });
    expect(heatModel).toEqual({
      ok: true,
      label: "heatmap",
      selection: {
        analysis: "heatmap",
        sweep: {
          sweepParamX: "tau",
          parameterValueX: 10,
          sweepParamY: "capacitance",
          parameterValueY: 1,
        },
      },
    });
    const heatOde = buildStudioAnalysisJobSelection({
      ...base,
      sourceMode: "ode",
      analysis: "heatmap",
      sweepParam: "tau",
      sweepParamY: "C",
    });
    expect(heatOde.ok).toBe(true);
    if (heatOde.ok) {
      expect(heatOde.selection).toEqual({
        analysis: "heatmap",
        sweep: {
          sweepParamX: "tau",
          parameterValueX: 20,
          sweepParamY: "C",
          parameterValueY: 1,
        },
      });
      expect(buildAnalysisJobRequest(simInput, heatOde.selection).ok).toBe(true);
    }
  });
});

describe("buildStudioAnalysisJobSelection fail-closed", () => {
  it("rejects bifurcation blank, missing, and non-finite values", () => {
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "bifurcation",
        sweepParam: "   ",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_param_blank" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "bifurcation",
        sweepParam: "missing",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_param_missing" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "bifurcation",
        modelParams: { tau: Number.NaN },
        sweepParam: "tau",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_value_invalid" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        sourceMode: "ode",
        analysis: "bifurcation",
        odeParams: { tau: Number.POSITIVE_INFINITY },
        sweepParam: "tau",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_value_invalid" });
  });

  it("refuses a sweep from a parameter at 0, on the bifurcation axis and on each heatmap axis", () => {
    // A sweep spans a fifth to three times the value, so from 0 every point is the same run.
    expect(buildStudioAnalysisJobSelection({
      ...base, analysis: "bifurcation", modelParams: { ...modelParams, tau: 0 },
    })).toEqual({ ok: false, error: "analysis_selection_sweep_value_zero" });
    expect(buildStudioAnalysisJobSelection({
      ...base, sourceMode: "ode", analysis: "bifurcation", odeParams: { tau: 0 }, sweepParam: "tau",
    })).toEqual({ ok: false, error: "analysis_selection_sweep_value_zero" });
    expect(buildStudioAnalysisJobSelection({
      ...base, analysis: "heatmap", modelParams: { ...modelParams, tau: 0 },
    })).toEqual({ ok: false, error: "analysis_selection_heatmap_value_x_zero" });
    expect(buildStudioAnalysisJobSelection({
      ...base, analysis: "heatmap", modelParams: { ...modelParams, capacitance: 0 },
    })).toEqual({ ok: false, error: "analysis_selection_heatmap_value_y_zero" });
    // A value near 0 still spans a range and is swept.
    expect(buildStudioAnalysisJobSelection({
      ...base, analysis: "bifurcation", modelParams: { ...modelParams, tau: -1e-9 },
    })).toMatchObject({ ok: true, selection: { sweep: { sweepParam: "tau", parameterValue: -1e-9 } } });
  });

  describe("within what the model takes", () => {
    /** The axis of a sweep of one parameter with these limits, or why there is none. */
    const sweep = (value: number, range: [number, number] | null, whole: boolean, input: Partial<StudioAnalysisJobSelectionInput> = {}) => {
      const result = buildStudioAnalysisJobSelection({
        ...base, analysis: "bifurcation", modelParams: { ...modelParams, x: value }, odeParams: { x: value },
        sweepParam: "x", sweepLimits: { x: { range, whole } }, ...input,
      });
      if (!result.ok) return result.error;
      if (result.selection.analysis !== "bifurcation") throw new Error("Another analysis came back.");
      return result.selection.sweep.axis;
    };

    it.each([
      ["both ends", 0.8, [0.5, 1], 0.5, 1],
      ["neither end", 10, [0, 100], 2, 30],
      ["the end that a negative value reaches", -50, [-90, -5], -10, -90],
      ["no end, where the value itself is outside", 5, [0, 1], 1, 15],
      ["no end, where the model declares none", 10, null, 2, 30],
    ] as const)("holds the span to %s", (_, value, range, min, max) => {
      const axis = sweep(value, range && [...range], false);
      expect(axis).toMatchObject({ steps: 40 });
      expect(axis).toHaveProperty("min", expect.closeTo(min, 12));
      expect(axis).toHaveProperty("max", expect.closeTo(max, 12));
    });

    it.each([
      ["one by one", 4, [1, 64], { min: 1, max: 12, steps: 12 }],
      ["evenly apart, where there are more than points", 200, [0, 1000], { min: 40, max: 595, steps: 38 }],
      ["below 0", -5, null, { min: -15, max: -1, steps: 15 }],
      ["further up, where the span holds too few", 1, [0, 100], { min: 1, max: 5, steps: 5 }],
      ["further down, where there is no more room above", 3, [0, 4], { min: 0, max: 4, steps: 5 }],
    ] as const)("sweeps whole numbers %s", (_, value, range, axis) => {
      expect(sweep(value, range && [...range], true)).toEqual(axis);
    });

    it("refuses a parameter that takes too few values, and names the axis", () => {
      expect(sweep(2, [1, 2], true)).toBe("analysis_selection_sweep_values_few");
      expect(sweep(3, [3, 3], false)).toBe("analysis_selection_sweep_values_few");
      expect(sweep(2, [1, 2], true, { analysis: "heatmap", sweepParamY: "tau" })).toBe("analysis_selection_heatmap_values_x_few");
      expect(sweep(2, [1, 2], true, { analysis: "heatmap", sweepParam: "tau", sweepParamY: "x" })).toBe("analysis_selection_heatmap_values_y_few");
    });

    it("lays both axes of a heatmap within the limits, with the points of a heatmap", () => {
      const result = buildStudioAnalysisJobSelection({
        ...base, analysis: "heatmap", sweepParam: "tau", sweepParamY: "e_l",
        sweepLimits: { tau: { range: [1, 20], whole: true }, e_l: { range: [-90, -40], whole: false } },
      });
      expect(result).toMatchObject({ ok: true, selection: { sweep: {
        xAxis: { min: 2, max: 20, steps: 10 }, yAxis: { min: -40, max: -90, steps: 15 },
      } } });
    });

    it("gives no limits to a parameter without them, to one with an inherited name, and to an equation", () => {
      expect(sweep(10, null, true, { sweepLimits: {} })).toBeUndefined();
      expect(sweep(10, null, true, { sweepParam: "valueOf", modelParams: { valueOf: 10 }, sweepLimits: {} })).toBeUndefined();
      expect(sweep(10, [9, 11], true, { sourceMode: "ode" })).toBeUndefined();
    });
  });

  it("rejects heatmap blank/missing/non-finite/identical and wrong mode maps", () => {
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        sweepParam: "",
        sweepParamY: "capacitance",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_param_x_blank" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        sweepParam: "tau",
        sweepParamY: "  ",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_param_y_blank" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        sweepParam: "nope",
        sweepParamY: "capacitance",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_param_x_missing" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        sweepParam: "tau",
        sweepParamY: "nope",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_param_y_missing" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        modelParams: { tau: Number.NaN, capacitance: 1 },
        sweepParam: "tau",
        sweepParamY: "capacitance",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_value_x_invalid" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        modelParams: { tau: 10, capacitance: Number.NaN },
        sweepParam: "tau",
        sweepParamY: "capacitance",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_value_y_invalid" });
    expect(
      buildStudioAnalysisJobSelection({
        ...base,
        analysis: "heatmap",
        sweepParam: "tau",
        sweepParamY: "tau",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_heatmap_axes_identical" });
    expect(
      buildStudioAnalysisJobSelection({
        sourceMode: "model",
        analysis: "bifurcation",
        modelParams: { only_model: 1 },
        odeParams: { tau: 99 },
        sweepParam: "tau",
        sweepParamY: "",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_param_missing" });
    expect(
      buildStudioAnalysisJobSelection({
        sourceMode: "ode",
        analysis: "bifurcation",
        modelParams: { tau: 99 },
        odeParams: { only_ode: 2 },
        sweepParam: "tau",
        sweepParamY: "",
      }),
    ).toEqual({ ok: false, error: "analysis_selection_sweep_param_missing" });
  });
});
