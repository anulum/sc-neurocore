// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Badges for a model's evidence tier and readiness

/** How one evidence tier is shown: its short form, its sentence, its colour. */
export interface TierMeta {
  short: string;
  label: string;
  color: string;
  show: boolean;
}

/**
 * Describe a completeness tier and evidence kind for display.
 *
 * Tier 2 is scientifically curated (verified provenance and parameter units);
 * tier 3 is engineering-verified (two or more parity-checked backends and a
 * reproducible golden trace). Tiers 0 and 1 are below the curated bar and
 * carry no badge at all, which is why `show` is part of the answer.
 *
 * @param tier - The completeness tier.
 * @param evidenceKind - What the evidence is, when the server named it.
 * @returns How to show it.
 */
export function tierMeta(tier: number, evidenceKind: string): TierMeta {
  if (tier >= 3) {
    return { short: "T3", label: `engineering-verified · ${evidenceKind || "measured"}`, color: "var(--success)", show: true };
  }
  if (tier === 2) {
    return { short: "T2", label: `scientifically curated · ${evidenceKind || "curated"}`, color: "var(--accent)", show: true };
  }
  return { short: `T${tier}`, label: "declared", color: "var(--text-muted)", show: false };
}

/**
 * The badge for one model's evidence tier, or nothing below the curated bar.
 *
 * @param props - The tier, its evidence kind, and whether to show the full
 *   sentence rather than the short form.
 * @returns The badge, or `null`.
 */
export default function EvidenceTierBadge({
  tier,
  evidenceKind,
  full = false,
}: {
  tier: number;
  evidenceKind: string;
  full?: boolean;
}) {
  const meta = tierMeta(tier, evidenceKind);
  if (!meta.show) return null;
  return (
    <span
      title={`Tier ${tier} — ${meta.label}`}
      style={{
        fontSize: "var(--fs-meta)",
        padding: "0 4px",
        borderRadius: 2,
        fontWeight: 700,
        color: "var(--bg-primary)",
        background: meta.color,
        whiteSpace: "nowrap",
      }}
    >
      {full ? `${meta.short} · ${meta.label}` : meta.short}
    </span>
  );
}

/** What one axis of readiness says about a model. */
export interface AxisReadiness {
  /** The tier its descriptor declares. */
  declared: string;
  /** The tier that receipts prove. The filters of the list read this one. */
  verified: string;
  /** The proven tier as a number, or `null` when none is proven on this axis. */
  tier: number | null;
}

/** The look that both badges share. */
const AXIS_BADGE = { fontSize: "var(--fs-meta)", padding: "0 4px", borderRadius: 2, fontWeight: 700, whiteSpace: "nowrap" } as const;

/**
 * Name the proven tier, and the declared one after it when the two differ.
 *
 * @param axis - The readiness on one axis.
 * @returns For example "H2", or "H1 of H2".
 */
function tierText({ declared, verified }: AxisReadiness): string {
  return declared === verified ? declared : `${verified} of ${declared}`;
}

/**
 * Science and silicon readiness as two badges rather than one number.
 *
 * A model can be scientifically well-founded and nowhere near silicon, or the
 * reverse; one figure would hide that. A badge has the colour of what is
 * proven, never of what is only declared.
 *
 * @param props - The readiness on both axes, and whether each badge names its axis.
 * @returns The pair of badges.
 */
export function DualAxisBadge({ science, silicon, full = false }: { science: AxisReadiness; silicon: AxisReadiness; full?: boolean }) {
  const scienceTier = science.tier ?? 0;
  const proven = silicon.tier !== null;
  const explained = ({ declared, verified }: AxisReadiness) => `declared ${declared}, verified ${verified}`;
  return (
    <span style={{ display: "inline-flex", gap: 2, alignItems: "center" }}>
      <span title={`Science readiness: ${explained(science)}`} style={{
        ...AXIS_BADGE, color: "var(--bg-primary)",
        background: scienceTier >= 5 ? "var(--success)" : scienceTier >= 3 ? "var(--accent)" : "var(--text-muted)",
      }}>
        {full ? "science " : ""}{tierText(science)}
      </span>
      <span title={`Silicon readiness: ${silicon.declared === "none" ? "not enrolled" : explained(silicon)}`} style={{
        ...AXIS_BADGE, color: proven ? "var(--bg-primary)" : "var(--text-muted)",
        background: silicon.tier === null ? "var(--bg-tertiary)" : silicon.tier >= 2 ? "var(--success)" : "var(--accent)",
        border: proven ? "none" : "1px solid var(--border)",
      }}>
        {full ? "silicon " : ""}{tierText(silicon)}
      </span>
    </span>
  );
}
