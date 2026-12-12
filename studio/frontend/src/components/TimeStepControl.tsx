// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useState } from "react";

import type { ModelDetail } from "../api/client";

/** Native clock value and the catalogue that owns it. */
interface TimeStepProps {
  detail: ModelDetail;
  value: number;
  onChange: (value: number) => void;
}

/**
 * Move the decimal point before rounding to a float, as the scheduler does.
 *
 * @param seconds - Interval in the native clock unit.
 * @returns Elapsed milliseconds per sample.
 */
function milliseconds(seconds: number): number {
  const [mantissa, exponent] = seconds.toExponential().split("e");
  return Number(`${mantissa}e${Number(exponent) + 3}`);
}

/**
 * Edit a native interval without rounding the simulation input to the slider grid.
 *
 * @param props - Model definition, committed interval and run update.
 * @returns The editor, fixed interval or missing metadata notice.
 */
export default function TimeStepControl({ detail, value, onChange }: TimeStepProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const clock = detail.clock;
  if (!clock) return <p className="panel-note">Time step metadata unavailable.</p>;
  const { mode, unit } = clock;
  if (mode !== "adjustable") {
    return (
      <div className="panel-note" data-testid="fixed-clock">
        {mode === "display" ? "Display interval" : "Fixed step"} · {detail.dt} {unit} per sample
        {value !== detail.dt && (
          <div role="alert">Saved step {value} {unit} is incompatible.
            <button type="button" onClick={() => { onChange(detail.dt); }}>Restore {detail.dt} {unit}</button>
          </div>
        )}
      </div>
    );
  }
  const scale = unit === "s" ? 1000 : 1;
  const bounds = detail.params.find((p) => p.name === detail.timestep_parameter)?.range;
  const low = bounds?.[0] ?? 0;
  const high = bounds?.[1] ?? Number.MAX_VALUE;
  // Keep the familiar 0.001–1 ms sweep where possible. Wider constructor
  // domains remain available through exact entry, including saved overrides.
  const allowed = (step: number) => step > 0 && step >= low && step <= high && Number.isFinite(step * scale);
  const usable = allowed(value);
  const position = usable ? value : detail.dt;
  const min = Math.min(position, detail.dt, Math.max(low, 0.001 / scale));
  const max = Math.max(position, detail.dt, Math.min(high, 1 / scale));
  const text = draft ?? String(value);
  const next = Number(text);
  const valid = /^([0-9]+(\.[0-9]*)?|\.[0-9]+)(e[+-]?[0-9]+)?$/i.test(text)
    && allowed(next);
  return (
    <div className="clock-control">
      {usable && <div className="slider-row">
        <span className="slider-label">dt ({unit})</span>
        <input type="range" min={min} max={max} step="any" value={value}
          aria-label={`dt (${unit})`} aria-valuetext={`${value} ${unit}`} data-testid="slider-dt"
          onChange={(e) => { setDraft(null); onChange(e.currentTarget.valueAsNumber); }} />
      </div>}
      <form className="slider-row" onSubmit={(e) => {
        e.preventDefault();
        if (valid && draft !== null) {
          setDraft(null);
          onChange(next);
        }
      }}>
        <input type="text" inputMode="decimal" aria-label={`Exact time step (${unit})`}
          aria-invalid={!valid} value={text} onChange={(e) => { setDraft(e.currentTarget.value); }}
          onKeyDown={(e) => { if (e.key === "Escape") setDraft(null); }} />
        <button type="submit" aria-label="Apply time step" disabled={!valid || draft === null}>Apply</button>
        <button type="button" aria-label="Reset time step" onClick={() => { setDraft(null); onChange(detail.dt); }}>Reset</button>
      </form>
      {!valid && <div role="alert">Enter a positive step{bounds && ` between ${low} and ${high}`} in {unit}.</div>}
      <div className="panel-note" aria-live="polite">
        {usable ? <>{draft !== null && "Applied · "}{value} {unit} · {unit === "s" ? milliseconds(value) : value} ms per sample</>
          : <>Saved step {value} {unit} is outside the model range. Enter a valid step or reset.</>}
      </div>
    </div>
  );
}
