// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Learnable delays: kernel, backends, parity and the recorded benchmark

import { useEffect, useState } from "react";
import {
  evaluateDcls,
  fetchDclsBenchmark,
  fetchDclsInfo,
  type DclsBackendStatus,
  type DclsBenchmark,
  type DclsEvaluation,
  type DclsInfo,
} from "../api/client";
import { failureText } from "../failureText";
import BenchmarkContribution from "./BenchmarkContribution";
import FailureNote from "./FailureNote";

const BACKEND_BAR_COLOR: Record<string, string> = {
  rust: "#dea584",
  julia: "#9558b2",
  mojo: "#ff5f1f",
  go: "#00add8",
  python: "#80cbc4",
};

const Q88 = 256;

/**
 * The colour standing for one backend's state.
 *
 * @param b - The backend.
 * @returns A CSS colour.
 */
export function backendColor(b: DclsBackendStatus): string {
  if (!b.available) return "var(--text-muted)";
  if (!b.live) return "var(--accent)"; // declared, parity verified offline
  return b.bit_exact ? "var(--success)" : "var(--warning)";
}

/**
 * The word standing for one backend's state.
 *
 * @param b - The backend.
 * @returns The label.
 */
export function backendLabel(b: DclsBackendStatus): string {
  if (!b.available) return "—";
  if (!b.live) return "offline ✓";
  return b.bit_exact ? "bit-exact" : "DIVERGES";
}

/**
 * The kernel's gate profile, drawn as a tent about its centre.
 *
 * @param props - The gates and the centre tap.
 * @returns The chart.
 */
function TentChart({ gates, centre }: { gates: number[]; centre: number }) {
  const w = 260;
  const h = 90;
  const n = gates.length;
  const bw = w / n;
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${h}`} style={{ display: "block" }}>
      <line x1={0} y1={h - 1} x2={w} y2={h - 1} stroke="var(--border)" />
      {gates.map((g, i) => {
        const bh = g * (h - 8);
        const isCentre = Math.round(centre) === i;
        return (
          <rect
            key={i}
            x={i * bw + 1}
            y={h - 1 - bh}
            width={bw - 2}
            height={bh}
            fill={isCentre ? "var(--accent)" : "var(--success)"}
            opacity={g > 0 ? 0.85 : 0.15}
          >
            <title>{`tap ${i}: gate ${g.toFixed(3)}`}</title>
          </rect>
        );
      })}
    </svg>
  );
}

/**
 * What every backend made of the kernel, beside the reference.
 *
 * @param props - The answer.
 * @param props.forward - The contraction on each backend.
 * @returns The output and the table of backends.
 */
export function KernelParity({ forward }: { forward: DclsEvaluation["forward"] }) {
  return (
    <>
      <div style={{
        padding: "4px 8px", marginBottom: 8, borderRadius: "var(--radius)",
        background: forward.bit_exact ? "rgba(129,199,132,0.12)" : "var(--bg-tertiary)",
        border: `1px solid ${forward.bit_exact ? "var(--success)" : "var(--border)"}`,
      }}>
        output = {forward.reference_output.toFixed(3)} ({forward.reference_output_q88} Q8.8)
        {" · "}{forward.active_tap_count} active taps
        {forward.overflow && <span style={{ color: "var(--warning)" }}> · overflow</span>}
      </div>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "var(--fs-body)" }}>
        <tbody>
          {forward.backends.map((b) => (
            <tr key={b.backend}>
              <td style={{ padding: "1px 6px", fontFamily: "var(--font-mono)" }}>{b.backend}</td>
              <td style={{ padding: "1px 6px", color: backendColor(b), fontWeight: 600 }}>
                {backendLabel(b)}
              </td>
              <td style={{ padding: "1px 6px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                {b.live && b.available ? b.output?.toFixed(3) : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

/**
 * The recorded throughput of each backend over the Python floor.
 *
 * @param props - The record.
 * @param props.benchmark - The recorded benchmark.
 * @returns The bars and what they were measured on.
 */
export function RecordedBenchmark({ benchmark }: { benchmark: DclsBenchmark }) {
  // Every bar is divided by the first figure, and a recorded zero is as unusable for that as a missing one.
  const first = benchmark.backends[0]?.speedup_over_python ?? 0;
  const max = first > 0 ? first : 1;
  return (
    <div style={{ marginTop: 16, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
      <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", marginBottom: 6 }}>
        Backend throughput — recorded {benchmark.workload.n_channels.toLocaleString()} channels
        × {benchmark.workload.n_taps} taps, speed-up over the Python floor
      </div>
      <div style={{ display: "grid", gap: 3 }}>
        {benchmark.backends.map((b) => (
          <div key={b.backend} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "var(--fs-body)" }}>
            <span style={{ width: 56, fontFamily: "var(--font-mono)" }}>{b.backend}</span>
            <div style={{ flex: 1, background: "var(--bg-tertiary)", borderRadius: 2, height: 14 }}>
              <div style={{
                width: `${(b.speedup_over_python / max) * 100}%`, height: "100%",
                background: BACKEND_BAR_COLOR[b.backend] ?? "var(--accent)",
                borderRadius: 2, minWidth: 2,
              }} />
            </div>
            <span style={{ width: 96, textAlign: "right", fontFamily: "var(--font-mono)" }}>
              {b.speedup_over_python.toFixed(1)}× · {b.median_call_ms.toFixed(2)}ms
            </span>
          </div>
        ))}
      </div>
      <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", marginTop: 5 }}>
        {benchmark.cpu} · {benchmark.isolation_mode} ·{" "}
        {benchmark.hardware_measurement_claimed ? "silicon" : "software measurement, not silicon"}
        {" · "}{benchmark.date_utc.slice(0, 10)}
      </div>
    </div>
  );
}

/** What a request has come to: its answer, or why there is none. */
interface Answer<T> {
  value: T | null;
  failure: string | null;
}

const UNANSWERED = { value: null, failure: null };

/**
 * Hand on what a request comes to.
 *
 * @param request - The request on its way.
 * @param use - Takes the answer, or the reason of the failure.
 */
function answered<T>(request: Promise<T>, use: (answer: Answer<T>) => void): void {
  request.then(
    (value) => { use({ value, failure: null }); },
    (failure: unknown) => { use({ value: null, failure: failureText(failure) }); },
  );
}

/**
 * The panel of learnable delays (dilated convolution with learnable spacings): kernel, backends, parity.
 *
 * @returns The panel.
 */
export default function DclsPanel() {
  const [info, setInfo] = useState<Answer<DclsInfo>>(UNANSWERED);
  const [benchmark, setBenchmark] = useState<Answer<DclsBenchmark>>(UNANSWERED);
  const [evaluation, setEvaluation] = useState<Answer<DclsEvaluation>>(UNANSWERED);
  const [chosenCentre, setCentre] = useState(3.0);
  const [chosenSigma, setSigma] = useState(2.5);
  const [nTaps, setNTaps] = useState(12);
  // Fewer taps leave less room for the kernel; more taps give back what was chosen.
  const centre = Math.min(chosenCentre, nTaps - 1);
  const sigma = Math.min(chosenSigma, nTaps);

  useEffect(() => {
    answered(fetchDclsInfo(), setInfo);
    answered(fetchDclsBenchmark(), setBenchmark);
  }, []);

  useEffect(() => {
    let current = true;
    const handle = window.setTimeout(() => {
      answered(evaluateDcls({
        centre_q88: Math.round(centre * Q88),
        sigma_q88: Math.max(1, Math.round(sigma * Q88)),
        n_taps: nTaps,
      }), (answer) => { if (current) setEvaluation(answer); });
    }, 120);
    // A slow answer for an earlier kernel must not replace the one that the sliders name.
    return () => { current = false; window.clearTimeout(handle); };
  }, [centre, sigma, nTaps]);

  return (
    <div style={{ flex: 1, padding: 16, overflowY: "auto", fontSize: 12 }}>
      <h2 style={{ fontSize: 15, margin: "0 0 2px", color: "var(--accent)" }}>
        Learnable synaptic delays — DCLS-max tent kernel
      </h2>
      <FailureNote what="The description of the kernel could not be loaded." reason={info.failure} />
      {info.value && (
        <div style={{ fontSize: "var(--fs-body)", color: "var(--text-secondary)", marginBottom: 12 }}>
          {info.value.provenance.authors.join(", ")} ({info.value.provenance.year}). {info.value.provenance.title}.{" "}
          <a href={`https://doi.org/${info.value.provenance.doi}`} target="_blank" rel="noreferrer"
            style={{ color: "var(--accent)" }}>
            {info.value.provenance.venue} · doi:{info.value.provenance.doi}
          </a>
        </div>
      )}

      <div style={{ display: "flex", gap: 20, flexWrap: "wrap" }}>
        <div style={{ flex: "1 1 280px", minWidth: 260 }}>
          <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", marginBottom: 4 }}>
            Learnable tent weighting over delay taps
          </div>
          <FailureNote what="The kernel could not be evaluated. Move a slider to try again." reason={evaluation.failure} />
          {evaluation.value && (
            <TentChart gates={evaluation.value.profile.gates} centre={evaluation.value.profile.centre} />
          )}
          <div style={{ marginTop: 10, display: "grid", gap: 6 }}>
            <Slider label="centre (delay)" value={centre} min={0} max={nTaps - 1} step={0.05}
              onChange={setCentre} />
            <Slider label="sigma (half-width)" value={sigma} min={0.2} max={nTaps} step={0.05}
              onChange={setSigma} />
            <Slider label="delay taps" value={nTaps} min={3} max={32} step={1}
              onChange={(v) => { setNTaps(Math.round(v)); }} />
          </div>
        </div>

        <div style={{ flex: "1 1 260px", minWidth: 240 }}>
          <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", marginBottom: 4 }}>
            Q8.8 contraction — cross-backend parity
          </div>
          {evaluation.value && <KernelParity forward={evaluation.value.forward} />}
        </div>
      </div>

      <FailureNote what="The recorded benchmark could not be loaded." reason={benchmark.failure} />
      {benchmark.value && <RecordedBenchmark benchmark={benchmark.value} />}

      <BenchmarkContribution />

      {info.value && (
        <div style={{
          marginTop: 16, paddingTop: 10, borderTop: "1px solid var(--border)",
          fontSize: "var(--fs-body)", color: "var(--text-secondary)", display: "grid", gap: 3,
        }}>
          <div>
            <b>Fixed-point</b>: weights {info.value.fixed_point.weight_format}, accumulator{" "}
            {info.value.fixed_point.accumulator_format}, parity {info.value.fixed_point.parity}
          </div>
          <div>
            <b>RTL</b>: {info.value.rtl_modules.join(", ")} → {info.value.synthesis_target}
          </div>
          <div>
            <b>Backends</b>: {info.value.backend_order.join(" → ")} (fastest-first dispatch)
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * One labelled slider for a kernel parameter.
 *
 * @param props - The label, the value, its bounds and the change handler.
 * @returns The slider.
 */
function Slider({ label, value, min, max, step, onChange }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "var(--fs-body)" }}>
      <span style={{ width: 110, color: "var(--text-secondary)" }}>{label}</span>
      <input className="dcls-range" type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => { onChange(parseFloat(e.target.value)); }} />
      <span style={{ width: 38, textAlign: "right", fontFamily: "var(--font-mono)" }}>
        {value.toFixed(2)}
      </span>
    </label>
  );
}
