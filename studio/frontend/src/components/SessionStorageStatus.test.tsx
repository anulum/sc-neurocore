// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Session persistence status rendering
// @vitest-environment happy-dom

import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import SessionStorageStatus from "./SessionStorageStatus";
import type { StudioSessionWriteStatus } from "../studioSessionEntries";

/** What the message says, with the role that it is announced by. */
function said(result: { status: StudioSessionWriteStatus; message: string } | null, pageOnly: boolean) {
  const container = document.createElement("div");
  container.innerHTML = renderToStaticMarkup(<SessionStorageStatus result={result} pageOnly={pageOnly} />);
  const message = container.querySelector("p");
  return message === null ? container.innerHTML : [message.getAttribute("role"), message.textContent];
}

const COPY = "Save a server project to keep a separate copy of the current experiment.";

it("renders no durability claim before a session write", () => {
  expect(said(null, false)).toBe("");
});

it("announces a successful browser write without a failure warning", () => {
  expect(said({ status: "ok", message: "" }, false)).toEqual(["status", "Session changes saved in this browser."]);
});

it.each<StudioSessionWriteStatus>(["unavailable", "quota-exceeded", "failed"])(
  "warns with the reason for %s, and of a loss only when a session stands on this page alone", (status) => {
    const result = { status, message: "Storage refused <this> write." };
    expect(said(result, false)).toEqual(["alert", `Storage refused <this> write. ${COPY}`]);
    expect(said(result, true)).toEqual(["alert", "Storage refused <this> write. A session marked “this page only” is lost "
      + `when the page is reloaded. Studio tries to store it again at the next change to the sessions. ${COPY}`]);
  },
);
