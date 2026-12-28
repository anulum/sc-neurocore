// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio share URL state codec tests

import { describe, expect, it } from "vitest";

import {
  buildModelLinkUrl,
  decodeModelLinkHash,
  buildStudioShareUrl,
  decodeStudioStartupHash,
  encodeStudioSharePayload,
  studioShareUrlPayload,
  type StudioShareUrlInput,
} from "./studioUrlState";

const input: StudioShareUrlInput = {
  sourceMode: "model",
  selectedModelName: "lif",
  equations: ["dv/dt = -v / tau"],
  threshold: "v > 1",
  reset: "v = 0",
  detection: "level",
  modelParams: { tau: 10 },
  odeParams: { tau: 20 },
  odeInit: { v: 0 },
  dt: 0.1,
  duration: 100,
  current: 10,
  protocol: "constant",
};

describe("Studio share URL state codec", () => {
  it("builds the compact model-mode payload from the active Studio state", () => {
    expect(studioShareUrlPayload(input)).toEqual({
      m: "model",
      mn: "lif",
      eq: ["dv/dt = -v / tau"],
      th: "v > 1",
      rs: "v = 0",
      p: { tau: 10 },
      i: { v: 0 },
      dt: 0.1,
      d: 100,
      c: 10,
      pr: "constant",
    });
  });

  it("names how spikes are counted only where it is not by every step", () => {
    expect(studioShareUrlPayload({ ...input, detection: "crossing" }).dn).toBe("crossing");
  });

  it("uses ODE parameters when sharing an ODE-mode state", () => {
    expect(studioShareUrlPayload({ ...input, sourceMode: "ode" }).p).toEqual({ tau: 20 });
  });

  it("builds an absolute share URL with an injected encoder", () => {
    const url = buildStudioShareUrl(
      input,
      { origin: "https://studio.example", pathname: "/workbench" },
      (payload) => `encoded:${payload}`,
    );

    expect(url.startsWith("https://studio.example/workbench#encoded:")).toBe(true);
    expect(url).toContain("\"mn\":\"lif\"");
  });

  it("decodes startup hash state and normalises optional defaults", () => {
    const payload = { m: "model", mn: "lif", c: 25, d: 250, pr: "burst" };

    expect(decodeStudioStartupHash("#payload", () => JSON.stringify(payload))).toEqual({
      selectedModelName: "lif",
      current: 25,
      duration: 250,
      protocol: "burst",
    });
  });

  it("rejects empty, malformed, or incomplete startup hashes", () => {
    expect(decodeStudioStartupHash("")).toBeNull();
    expect(decodeStudioStartupHash("#bad", () => "{")).toBeNull();
    expect(decodeStudioStartupHash("#bad", () => "[1]")).toBeNull();
    expect(decodeStudioStartupHash("#bad", () => JSON.stringify({ m: "model" }))).toBeNull();
    expect(decodeStudioStartupHash("#bad", () => JSON.stringify({ m: "bad", mn: "lif" })))
      .toBeNull();
  });

  it("keeps a zero current, which is a run of its own, and replaces a zero duration, which is none", () => {
    const payload = { m: "model", mn: "CazellesMapNeuron", c: 0, d: 0, pr: "constant" };
    expect(decodeStudioStartupHash(`#${btoa(JSON.stringify(payload))}`)).toEqual({
      selectedModelName: "CazellesMapNeuron", current: 0, duration: 100, protocol: "constant",
    });
  });

  it("falls back to runtime defaults for invalid numeric hash fields", () => {
    const payload = { m: "model", mn: "lif", c: "2", d: Number.NaN, pr: "" };

    expect(decodeStudioStartupHash("#payload", () => JSON.stringify(payload))).toEqual({
      selectedModelName: "lif",
      current: 10,
      duration: 100,
      protocol: "constant",
    });
  });

  it("writes letters outside ASCII as escapes that read back the same, half of a pair included", () => {
    const payload = { ...studioShareUrlPayload(input), eq: ["dψ/dt = -ψ / τ  # é 😀 \ud83d", "\u007f\u0080\uffff"] };
    const text = encodeStudioSharePayload(payload, (written) => written);
    expect(text).toMatch(/^[\u0020-\u007f]+$/);
    expect(JSON.parse(text)).toEqual(payload);
    expect(JSON.parse(atob(encodeStudioSharePayload(payload)))).toEqual(payload);
  });

  it("opens a link that was copied before letters were escaped", () => {
    expect(decodeStudioStartupHash(`#${btoa(JSON.stringify({ m: "ode", mn: "Modèle", c: 3, d: 50 }))}`))
      .toEqual({ selectedModelName: "Modèle", current: 3, duration: 50, protocol: "constant" });
  });

  it("keeps payload encoding independent from the browser global", () => {
    expect(encodeStudioSharePayload(studioShareUrlPayload(input), (payload) => payload))
      .toContain("\"m\":\"model\"");
  });
});

describe("model links", () => {
  const location = { origin: "https://lab.example", pathname: "/studios/sc-neurocore/" };

  it("name the model in plain text and read back to it", () => {
    const url = buildModelLinkUrl("AdExNeuron", location);
    expect(url).toBe("https://lab.example/studios/sc-neurocore/#model=AdExNeuron");
    expect(decodeModelLinkHash(new URL(url).hash)).toBe("AdExNeuron");
  });

  it("escape a name that is not URL-safe", () => {
    const url = buildModelLinkUrl("Odd name/#1", location);
    expect(decodeModelLinkHash(new URL(url).hash)).toBe("Odd name/#1");
  });

  it.each([["#"], [""], ["#model="], ["#model=%E0%A4%A"], ["#eyJtIjoibW9kZWwifQ=="]])(
    "read nothing from %j",
    (hash) => {
      expect(decodeModelLinkHash(hash)).toBeNull();
    },
  );

  it("are not misread as a share payload", () => {
    expect(decodeStudioStartupHash("#model=AdExNeuron")).toBeNull();
  });
});

it("encodes a legacy full-domain parameter seed without expanding share-link restore authority", () => {
  const url = buildStudioShareUrl({ ...input, modelParams: { tau: 10, seed: 9223372036854775807n } },
    { origin: "https://studio.example", pathname: "/workbench" });
  expect(atob(new URL(url).hash.slice(1))).toContain('"seed":9223372036854775807');
  expect(decodeStudioStartupHash(new URL(url).hash)).toEqual({
    selectedModelName: "lif", current: 10, duration: 100, protocol: "constant",
  });
});
