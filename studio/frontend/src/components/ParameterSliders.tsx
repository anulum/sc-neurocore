// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Parameters, integrator, drive and trial settings of a run

import { useRef, useState } from "react";

import TimeStepControl from "./TimeStepControl";
import { modelParameterValue } from "../modelInputs";
import { seedFromInput } from "../simulationSeed";
import { formatReading } from "../plotAccessibility";
import { useStudioStore } from "../stores/studio";
import { drawnSeedOnView } from "../stores/studioHeavyAnalysis";
import { modelParameterKind } from "../modelSelectionStoreState";
import { DEFAULT_MODEL_FUNCTION_LOWERING, isFunctionLowering, qFormatRefusals } from "../modelCompileConfig";

/**
 * Bounds and a step for a parameter whose model declared none.
 *
 * @param value - The parameter's current value.
 * @returns Minimum, maximum and suggested step for an unbounded visual range.
 */
function sliderRange(value: number): [number, number, number] {
  const absVal = Math.abs(value) || 1;
  return [value - absVal * 2, value + absVal * 2, absVal / 100];
}

/**
 * A parameter value, at the precision its magnitude deserves.
 *
 * @param n - The value.
 * @returns The formatted value.
 */
function fmt(n: number): string {
  if (Math.abs(n) >= 100) return n.toFixed(1);
  if (Math.abs(n) >= 1) return n.toPrecision(4);
  if (n === 0) return "0";
  return n.toPrecision(3);
}

const PROTOCOLS = [
  { value: "constant", label: "Constant" },
  { value: "step", label: "Step (20%-80%)" },
  { value: "ramp", label: "Ramp (0 → I)" },
  { value: "pulse", label: "Pulse train" },
  { value: "sine", label: "Sine" },
];

/**
 * The bounds a slider should use, preferring the model's own.
 *
 * @param value - Its current value.
 * @param range - The model's declared range, when it has one.
 * @param kind - The constructor numeric kind; integer inputs advance by one.
 * @returns Bounds, with unit integer steps or continuous floating-point input.
 */
export function sliderBounds(
  value: number,
  range?: [number, number] | null,
  kind: "float" | "int" = "float",
): [number, number, number | "any"] {
  if (kind === "int") {
    const [lo, hi] = range && range[0] < range[1] ? range : sliderRange(value);
    return [Math.ceil(lo), Math.floor(hi), 1];
  }
  if (range && range[0] < range[1]) {
    const [lo, hi] = range;
    return [lo, hi, "any"];
  }
  const [lo, hi] = sliderRange(value);
  return [lo, hi, "any"];
}

/**
 * Find the decimal place of a number's last digit.
 *
 * @param value - The number.
 * @returns The power of ten of that digit: 3 for 4000, 0 for 255 and -2 for 0.04.
 */
function lastPlace(value: number): number {
  const text = value.toExponential(), power = text.indexOf("e");
  return Number(text.slice(power + 1)) - text.slice(0, power).replace(/^-?\d\.?/, "").length;
}

/** How many decimal places finer than usual a step may become; a value that needs more is given no step. */
const FINER_PLACES = 6;

/**
 * Widen the usual bounds of a slider so that they hold a value it was given.
 *
 * A browser moves the thumb of a range input to the nearest value that its bounds and step allow, without a word. The
 * thumb would then stand elsewhere than the number beside it, and the first key would start from there. A bound that
 * the value passes is put as far again beyond it, so that there is room on both sides, and the step becomes as fine as
 * the value's last digit.
 *
 * @param bounds - The usual bounds, with a power of ten as step or none.
 * @param value - The value.
 * @returns Bounds and a step by which the value can be set.
 */
export function boundsHolding([lo, hi, step]: [number, number, number | "any"], value: number): [number, number, number | "any"] {
  const low = value < lo ? Math.min(value, 2 * value) : lo;
  const high = value > hi ? Math.max(value, 2 * value) : hi;
  if (step === "any" || lastPlace(value) >= lastPlace(step)) return [low, high, step];
  return [low, high, lastPlace(step) - lastPlace(value) > FINER_PLACES ? "any" : Number(`1e${lastPlace(value)}`)];
}

/**
 * One labelled parameter slider.
 *
 * Its bounds follow the value it was last given from elsewhere, by an example, a project or a link, and not the one
 * it is being moved to: they would otherwise shrink under the thumb.
 *
 * @param props - The label, value, change handler, bounds, unit and tooltip.
 * @returns The slider.
 */
function Slider({ label, value, onChange, bounds, unit, title }: {
  label: string; value: number;
  onChange: (v: number) => void;
  bounds?: [number, number, number | "any"];
  unit?: string; title?: string;
}) {
  const [given, setGiven] = useState({ value, loaded: value });
  if (!Object.is(given.value, value)) setGiven({ value, loaded: value });
  const [lo, hi, st] = bounds === undefined ? sliderRange(value) : boundsHolding(bounds, given.loaded);
  const move = (next: number) => {
    setGiven({ value: next, loaded: given.loaded });
    onChange(next);
  };
  return (
    <div className="slider-row" title={title === "" ? undefined : title}>
      <span className="slider-label">{label}</span>
      {/* The visible label is a sibling span, so the slider names itself: a
          range input without a name is announced as "slider" and nothing else. */}
      <input type="range" min={lo} max={hi} step={st} value={value}
        aria-label={unit ? `${label} (${unit})` : label}
        aria-valuetext={unit ? `${fmt(value)} ${unit}` : fmt(value)}
        data-testid={`slider-${label}`}
        onChange={(e) => { move(parseFloat(e.target.value)); }} />
      <span className="slider-value">
        {fmt(value)}
        {unit ? <span style={{ color: "var(--text-muted)", marginLeft: 3 }}>{unit}</span> : null}
      </span>
    </div>
  );
}

/**
 * The step of a model that advances a macro step per call, stated not offered.
 *
 * Such a model runs `step_ms / sub_step_ms` sub-steps per call, and its
 * profile times a call only at its own sub-step; the server refuses any
 * other `dt`. A slider here offered values that could only be refused.
 *
 * @param props - The declared sub-step and macro step, in milliseconds.
 * @returns The read-only row.
 */
export function MacroStepRow({ macro }: { macro: { sub_step_ms: number; step_ms: number } }) {
  const substeps = Math.round(macro.step_ms / macro.sub_step_ms);
  return (
    <div className="slider-row" data-testid="macro-step-row">
      <span className="slider-label">dt</span>
      <span className="panel-note" style={{ flex: 1 }}>
        {formatReading(macro.sub_step_ms)} ms, fixed: one step is {formatReading(macro.step_ms)} ms
        of {substeps} sub-steps
      </span>
    </div>
  );
}

/**
 * The selected model's parameters, each within its declared range.
 *
 * @returns The sliders.
 */
export default function ParameterSliders() {
  const {
    sourceMode, modelDetail, modelParams, setModelParam,
    modelIntegrator, modelQFormat, modelCompilerNotice, setModelIntegrator, setModelQFormat,
    modelFunctionLowering: savedLowering, setModelFunctionLowering,
    odeParams, odeInit, setOdeParam, setOdeInit,
    current, dt, duration, protocol, frequencyHz, seed, trial,
    setCurrent, setDt, setDuration, setProtocol, setFrequencyHz, setSeed, setTrial, keepTrial,
  } = useStudioStore();
  const modelFunctionLowering = savedLowering || DEFAULT_MODEL_FUNCTION_LOWERING;
  const drawnSeed = useStudioStore(drawnSeedOnView);
  const seedField = useRef<HTMLInputElement>(null);
  const macro = sourceMode === "model" ? modelDetail?.macro_step : null;

  return (
    <>
      {sourceMode === "model" && modelDetail && (
        <>
          {modelDetail.parameter_kinds == null && (
            <p className="panel-note">Constructor input metadata unavailable; model fields are read-only.</p>
          )}
          <div className="panel-section">
            <div className="panel-header">
              Parameters ({modelDetail.params.length})
            </div>
            {modelDetail.params.filter((p) => p.name !== "seed" && p.name !== "dt" && p.name !== modelDetail.timestep_parameter).map((p) => {
              const kind = modelParameterKind(modelDetail, p.name);
              if (kind === null) return (
                <div key={p.name} className="panel-note">{p.name}: {fmt(p.default)} {p.unit} (read-only)</div>
              );
              const [lo, hi, st] = sliderBounds(
                modelParameterValue(modelParams, p.name, p.default),
                p.range,
                kind,
              );
              return (
                <Slider key={p.name} label={p.name}
                  value={modelParameterValue(modelParams, p.name, p.default)}
                  onChange={(v) => { setModelParam(p.name, v); }}
                  bounds={[lo, hi, st]}
                  unit={p.unit}
                  title={p.meaning} />
              );
            })}
          </div>
          {modelDetail.state_vars.length > 0 && (
            <div className="panel-section">
              <div className="panel-header">
                Initial State ({modelDetail.state_vars.length})
              </div>
              {modelDetail.state_vars.map((s) => {
                const kind = modelParameterKind(modelDetail, s.name);
                if (kind === null) return (
                  <div key={s.name} className="panel-note" title={s.meaning}
                    data-testid={`read-only-state-${s.name}`}>
                    {s.name} ({s.unit || "state"}): read-only state; not submitted as a constructor input
                  </div>
                );
                const [lo, hi, st] = sliderBounds(modelParameterValue(modelParams, s.name, s.default), null, kind);
                return (
                  <Slider key={`init-${s.name}`} label={`${s.name}₀`}
                    value={modelParameterValue(modelParams, s.name, s.default)}
                    onChange={(v) => { setModelParam(s.name, v); }}
                    bounds={[lo, hi, st]} unit={s.unit} title={s.meaning} />
                );
              })}
            </div>
          )}
          <div className="panel-section" data-testid="model-compile-configuration">
            <div className="panel-header">RTL Configuration</div>
            {modelDetail.compile_configuration ? (
              <>
                <div className="slider-row">
                  <span className="slider-label">integrator</span>
                  <select aria-label="Integrator" value={modelIntegrator} onChange={(event) => { setModelIntegrator(event.target.value); }}>
                    {modelIntegrator && !modelDetail.compile_configuration.integrators.includes(modelIntegrator) && (
                      <option value={modelIntegrator} disabled>{modelIntegrator} (unavailable)</option>
                    )}
                    {modelDetail.compile_configuration.integrators.map((integrator) => (
                      <option key={integrator} value={integrator}>{integrator}</option>
                    ))}
                  </select>
                </div>
                <div className="slider-row">
                  <span className="slider-label">Q-format</span>
                  <select aria-label="Q-format" value={modelQFormat} onChange={(event) => { setModelQFormat(event.target.value); }}>
                    {modelQFormat && !modelDetail.compile_configuration.q_formats.includes(modelQFormat) && (
                      <option value={modelQFormat} disabled>{modelQFormat} (unavailable)</option>
                    )}
                    {modelDetail.compile_configuration.q_formats.map((qFormat) => (
                      <option key={qFormat} value={qFormat}>{qFormat}</option>
                    ))}
                  </select>
                </div>
                <label className="slider-row">
                  <span className="slider-label">Functions</span>
                  <select
                    aria-label="Functions"
                    aria-describedby="model-function-note"
                    value={modelFunctionLowering}
                    onChange={(event) => { setModelFunctionLowering(event.currentTarget.value); }}
                  >
                    {!isFunctionLowering(modelFunctionLowering) && (
                      <option value={modelFunctionLowering} disabled>{modelFunctionLowering} (unavailable)</option>
                    )}
                    <option value="v2">v2 · Function units</option>
                    <option value="lut-v1">lut-v1 · Tables</option>
                  </select>
                </label>
                <p className="panel-note" id="model-function-note">
                  Use v2 for precision or lut-v1 for smaller circuits. RTL and the C reference use the same setting.
                </p>
                {modelCompilerNotice && <p className="panel-note" role="status">{modelCompilerNotice}</p>}
                {qFormatRefusals(modelDetail.compile_configuration).map(({ qFormat, refusal }) => (
                  <div key={qFormat} className="slider-value" data-testid="q-format-refusal">
                    {qFormat} not offered: {refusal}
                  </div>
                ))}
              </>
            ) : (
              <span className="slider-value">No canonical schema-backed RTL path</span>
            )}
          </div>
        </>
      )}

      {sourceMode === "ode" && (
        <>
          <div className="panel-section">
            <div className="panel-header">Parameters</div>
            {Object.entries(odeParams).map(([key, value]) => (
              <Slider key={key} label={key} value={value}
                onChange={(v) => { setOdeParam(key, v); }} />
            ))}
          </div>
          <div className="panel-section">
            <div className="panel-header">Initial State</div>
            {Object.entries(odeInit).map(([key, value]) => (
              <Slider key={`init-${key}`} label={`${key}₀`} value={value}
                onChange={(v) => { setOdeInit(key, v); }} />
            ))}
          </div>
        </>
      )}

      <div className="panel-section">
        <div className="panel-header">Current Injection</div>
        <div className="slider-row">
          <span className="slider-label" aria-hidden="true">protocol</span>
          <select value={protocol} onChange={(e) => { setProtocol(e.target.value); }}
            aria-label="Current protocol"
            data-testid="protocol-select"
            style={{ flex: 1 }}>
            {PROTOCOLS.map((p) => (
              <option key={p.value} value={p.value}>{p.label}</option>
            ))}
          </select>
        </div>
        <Slider label="I" value={current} onChange={setCurrent}
          bounds={[-100, 100, 0.1]} />
        {macro ? (
          <>
            <MacroStepRow macro={macro} />
            {dt !== macro.sub_step_ms && (
              <div role="alert">Saved step {dt} ms is incompatible.
                <button type="button" onClick={() => { setDt(macro.sub_step_ms); }}>
                  Restore {macro.sub_step_ms} ms
                </button>
              </div>
            )}
          </>
        ) : sourceMode === "model" && modelDetail ? (
          <TimeStepControl key={modelDetail.name} detail={modelDetail} value={dt} onChange={setDt} />
        ) : sourceMode === "model" ? (
          <div className="panel-note">Time step metadata unavailable.</div>
        ) : (
          <Slider label="dt" value={dt} onChange={setDt}
            bounds={[0.001, 1, 0.001]} />
        )}
        <Slider label="T (ms)" value={duration} onChange={setDuration}
          bounds={[10, 2000, 10]} />
        {protocol === "sine" && (
          <Slider label="f (Hz)" value={frequencyHz} onChange={setFrequencyHz}
            bounds={[1, 500, 1]} />
        )}
      </div>

      <div className="panel-section">
        <div className="panel-header">Randomness</div>
        <div className="slider-row">
          <span className="slider-label">trial</span>
          <select value={trial} onChange={(e) => { setTrial(e.target.value === "fresh" ? "fresh" : "replay"); }}
            style={{ flex: 1 }} aria-label="trial mode">
            <option value="replay">Replay (recorded seed)</option>
            <option value="fresh">Fresh (independent seed)</option>
          </select>
        </div>
        <div className="slider-row">
          <span className="slider-label">seed</span>
          <input ref={seedField} type="text" inputMode="numeric" value={String(seed ?? (sourceMode === "model" ? modelParams.seed : undefined) ?? "")} placeholder="model default"
            aria-label="seed"
            onChange={(e) => { setSeed(seedFromInput(e.target.value)); }}
            style={{ flex: 1 }} />
        </div>
        {drawnSeed !== null && (
          <div className="panel-note" data-testid="drawn-seed">
            The run on view drew the seed {String(drawnSeed)}. A new run, an exported script and a replay pack each draw another.{" "}
            {/* The button goes with its note, so the keyboard moves on to the seed it has filled in. */}
            <button type="button" style={{ minHeight: 24 }} onClick={() => { keepTrial(); seedField.current?.focus(); }}>
              Keep this trial
            </button>
          </div>
        )}
      </div>
    </>
  );
}
