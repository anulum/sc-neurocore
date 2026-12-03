// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio accessibility baseline validation and comparison

/** One rule and rendered node on a named workbench surface. */
export type AccessibilityFinding = readonly [surface: string, rule: string, target: string];

/** An accessibility regression or a baseline entry that is no longer needed. */
export interface AccessibilityChanges {
  added: AccessibilityFinding[];
  resolved: AccessibilityFinding[];
}

/**
 * Expand the baseline's rule, target and associated surfaces into unique findings.
 *
 * @param input - The parsed baseline JSON.
 * @returns The baseline entries.
 * @throws {Error} If the baseline is ambiguous or malformed.
 */
export function parseAccessibilityBaseline(input: unknown): AccessibilityFinding[] {
  if (!Array.isArray(input)) throw new Error("Accessibility baseline must be an array");
  const seen = new Set<string>();
  const findings: AccessibilityFinding[] = [];
  for (const row of input) {
    if (!Array.isArray(row) || row.length !== 3) {
      throw new Error("Each baseline row needs a rule, target and list of surfaces");
    }
    const [rule, target, surfaces] = row as unknown[];
    if (typeof rule !== "string" || rule.trim() === ""
      || typeof target !== "string" || target.trim() === ""
      || !Array.isArray(surfaces) || surfaces.length === 0) {
      throw new Error("Rules and targets need non-empty strings and at least one surface");
    }
    for (const surface of surfaces as unknown[]) {
      if (typeof surface !== "string" || surface.trim() === "") {
        throw new Error("Accessibility surfaces must be non-empty strings");
      }
      const finding: AccessibilityFinding = [surface, rule, target];
      const key = JSON.stringify(finding);
      if (seen.has(key)) throw new Error(`Duplicate accessibility finding: ${key}`);
      seen.add(key);
      findings.push(finding);
    }
  }
  return findings;
}

/**
 * Identify new findings and stale baseline entries for the scanned surfaces.
 *
 * @param actual - Findings from the real browser.
 * @param expected - Baseline entries for the same surfaces.
 * @returns The two sets of changes. Both must be empty.
 */
export function compareAccessibilityFindings(
  actual: readonly AccessibilityFinding[],
  expected: readonly AccessibilityFinding[],
): AccessibilityChanges {
  const observed = new Set(actual.map((finding) => JSON.stringify(finding)));
  const baseline = new Set(expected.map((finding) => JSON.stringify(finding)));
  return {
    added: actual.filter((finding) => !baseline.has(JSON.stringify(finding))),
    resolved: expected.filter((finding) => !observed.has(JSON.stringify(finding))),
  };
}
