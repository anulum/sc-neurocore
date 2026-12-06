// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Automated accessibility analysis of the Studio workbench

import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import type { AccessibilityFinding } from "./accessibilityBaseline";

/** Receipt of one completed scan, including surfaces with zero findings. */
export interface AccessibilityScan {
  surface: string;
  findings: AccessibilityFinding[];
}

/**
 * Scan the rendered page with WCAG A and AA rules after its finite motion settles.
 *
 * @param page - The browser page displaying the current workbench surface.
 * @param surface - A stable name for that view or dialogue.
 * @returns A scan receipt with each rule and selector-path identity.
 */
export async function scanAccessibility(page: Page, surface: string): Promise<AccessibilityScan> {
  await page.evaluate(async () => {
    await document.fonts.ready;
    const runningFiniteAnimations = () => document.getAnimations().filter((animation) =>
      animation.playState === "running"
      && animation.playbackRate !== 0
      && Number.isFinite(animation.effect?.getComputedTiming().endTime),
    );
    // A cancelled transition can be replaced before the next scan.
    for (let running = runningFiniteAnimations(); running.length > 0; running = runningFiniteAnimations()) {
      await Promise.allSettled(running.map((animation) => animation.finished));
    }
  });
  const results = await new AxeBuilder({ page })
    .options({
      runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22a", "wcag22aa"] },
      resultTypes: ["violations"],
    })
    .analyze();
  const findings = results.violations.flatMap((violation) =>
    violation.nodes.map((node): AccessibilityFinding => [surface, violation.id, JSON.stringify(node.target)]));
  return { surface, findings };
}
