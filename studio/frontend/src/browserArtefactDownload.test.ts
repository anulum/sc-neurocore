// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio browser artefact download helper tests
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { artefactDownloadName, downloadBrowserArtefact } from "./browserArtefactDownload";

/** One click on a download link, as the document saw it. */
interface SeenDownload {
  name: string;
  href: string;
  attached: boolean;
  bytes: Promise<string> | null;
}

const seen: SeenDownload[] = [];
const listeners: ((event: Event) => void)[] = [];
const navigation = (window as unknown as Window).happyDOM.settings.navigation;
const followed = { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL };

// A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
beforeAll(() => {
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
});
afterAll(() => {
  navigation.disableMainFrameNavigation = followed.main;
  navigation.disableFallbackToSetURL = followed.fallback;
});

/**
 * Watch the document for download clicks, reading each payload while its URL is still live.
 */
function watchDownloads(): void {
  const listener = (event: Event) => {
    const anchor = event.target;
    if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
    const payload = resolveObjectURL(anchor.href);
    seen.push({
      name: anchor.download, href: anchor.href, attached: document.body.contains(anchor),
      bytes: payload === undefined ? null : payload.text(),
    });
  };
  document.addEventListener("click", listener, true);
  listeners.push(listener);
}

afterEach(() => {
  for (const listener of listeners.splice(0)) document.removeEventListener("click", listener, true);
  seen.length = 0;
});

describe("browser artefact downloads", () => {
  it("uses the last path segment as the browser download name", () => {
    expect(artefactDownloadName("evidence/jobs/sj/artifacts/result.json")).toBe("result.json");
    expect(artefactDownloadName("/evidence/manifest.json")).toBe("manifest.json");
    expect(artefactDownloadName("")).toBe("studio-artefact");
  });

  it("clicks a link in the document that carries the payload, then removes the link and releases the payload", async () => {
    const page = window.location.href;
    watchDownloads();
    downloadBrowserArtefact(new Blob(["{\"ok\":true}"], { type: "application/json" }), "evidence/manifest.json");
    expect(seen).toHaveLength(1);
    const [download] = seen;
    if (download === undefined) throw new Error("No download was clicked.");
    expect(download).toMatchObject({ name: "manifest.json", attached: true });
    expect(download.href.startsWith("blob:")).toBe(true);
    expect(await download.bytes).toBe("{\"ok\":true}");
    expect(document.body.querySelector("a[download]")).toBeNull();
    expect(resolveObjectURL(download.href)).toBeUndefined();
    expect(window.location.href).toBe(page);
  });
});
