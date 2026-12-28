// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Refuse to take over a document without the Studio mount point
// @vitest-environment happy-dom

import { expect, it } from "vitest";

import { hostTime } from "./hostTime";

it("identifies a missing Studio root and leaves the surrounding page intact", async () => {
  const heading = document.createElement("h1");
  heading.textContent = "Model review";
  document.body.append(heading);
  const before = document.body.innerHTML;

  await expect(import("./main")).rejects.toThrow(/^SC-NeuroCore Studio: no #root element to mount into\.$/u);

  expect(document.body.innerHTML).toBe(before);
  expect(document.body.firstElementChild).toBe(heading);
}, hostTime(30_000));
