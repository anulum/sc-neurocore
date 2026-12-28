// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the SHA-256 digests of the page

import { expect, it } from "vitest";

import { sealSha256 } from "./evidenceSeal";
import { sha256Hex } from "./sha256Hex";

it("gives the published digests of no bytes and of three", async () => {
  expect(await sha256Hex(new Uint8Array())).toBe("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  expect(await sha256Hex(new TextEncoder().encode("abc")))
    .toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

it("says what a page needs that the browser computes no digests for", async () => {
  // Taken away by hand: a browser gives it to a secure page alone, and this runtime to every one. The page in a browser
  // that is not secure is in e2e/saved-sessions-live.spec.ts.
  const given = Object.getOwnPropertyDescriptor(Crypto.prototype, "subtle");
  if (given === undefined) throw new Error("This runtime keeps its digests elsewhere.");
  Reflect.deleteProperty(Crypto.prototype, "subtle");
  try {
    await expect(sha256Hex(new Uint8Array())).rejects.toThrow("only for a page that came over https or from this machine");
    await expect(sealSha256({ dt: 1 })).rejects.toThrow("Open the Studio that way.");
  } finally { Object.defineProperty(Crypto.prototype, "subtle", given); }
  expect(await sha256Hex(new Uint8Array())).toMatch(/^e3b0c442/);
});
