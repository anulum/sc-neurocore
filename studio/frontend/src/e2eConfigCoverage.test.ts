// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — every browser spec runs under exactly the config that can serve it

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

const ROOT = new URL("..", import.meta.url).pathname;

/** The quoted spec file names that a config's source selects. */
function selected(config: string): string[] {
  const source = readFileSync(join(ROOT, config), "utf8");
  const start = source.indexOf("testMatch:");
  if (start < 0) return [];
  const rest = source.slice(start);
  const end = rest.startsWith("testMatch: [") ? rest.indexOf("]") : rest.indexOf("\n");
  return [...rest.slice(0, end).matchAll(/"([\w.-]+\.spec\.ts)"/g)].map((match) => match[1] ?? "");
}

describe("browser spec configuration", () => {
  const specs = readdirSync(join(ROOT, "e2e")).filter((name) => name.endsWith(".spec.ts"));
  const configs = readdirSync(ROOT).filter((name) => name.startsWith("playwright."));

  it("has no config that a run without a named one would take", () => {
    expect(configs.length).toBeGreaterThan(5);
    expect(configs.filter((name) => !/^playwright\.[a-z]+\.config\.ts$/.test(name))).toEqual([]);
  });

  it("runs every spec under a config that starts what it needs", () => {
    const matched = new Set(configs.flatMap((config) => selected(config)));
    expect(specs.length).toBeGreaterThan(10);
    expect(specs.filter((name) => !matched.has(name))).toEqual([]);
  });

  it("selects only specs that exist", () => {
    const present = new Set(specs);
    expect(configs.flatMap((config) => selected(config)).filter((name) => !present.has(name))).toEqual([]);
  });
});
