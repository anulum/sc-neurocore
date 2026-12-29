// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio browser canvas export helper tests
// @vitest-environment happy-dom

import { createCanvas, loadImage, type Canvas } from "@napi-rs/canvas";
import type { ICanvasAdapter, Window as PageWindow } from "happy-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { STUDIO_CANVAS_PNG_FILENAME, downloadCanvasPng } from "./browserCanvasExport";

const { settings } = (window as unknown as PageWindow).happyDOM;
const { canvasAdapter } = settings;
const { disableMainFrameNavigation, disableFallbackToSetURL } = settings.navigation;

/** Each download link that was clicked, as the document saw it. */
const seen: { attached: boolean; href: string; name: string }[] = [];

/**
 * Note a click on a download link.
 *
 * @param event - The click.
 */
function watch(event: Event): void {
  const link = event.target;
  if (link instanceof HTMLAnchorElement) seen.push({ attached: document.body.contains(link), href: link.href, name: link.download });
}

beforeEach(() => {
  // happy-dom's canvases draw with Skia here, as Chromium's do. A download link leaves the page where it is.
  const drawn = new WeakMap<object, Canvas>();
  const own = (canvas: { height: number; width: number }) => {
    const made = drawn.get(canvas) ?? createCanvas(canvas.width, canvas.height);
    drawn.set(canvas, made);
    return made;
  };
  const adapter: Pick<ICanvasAdapter, "getContext" | "toDataURL"> = {
    getContext: ({ canvas }) => own(canvas).getContext("2d") as unknown as ReturnType<ICanvasAdapter["getContext"]>,
    toDataURL: ({ canvas }) => own(canvas).toDataURL("image/png"),
  };
  settings.canvasAdapter = adapter as ICanvasAdapter;
  Object.assign(settings.navigation, { disableMainFrameNavigation: true, disableFallbackToSetURL: true });
  document.addEventListener("click", watch, true);
});

afterEach(() => {
  document.removeEventListener("click", watch, true);
  document.body.replaceChildren();
  settings.canvasAdapter = canvasAdapter;
  Object.assign(settings.navigation, { disableMainFrameNavigation, disableFallbackToSetURL });
  seen.length = 0;
});

describe("browser canvas export", () => {
  it("saves nothing from a page without a plot", () => {
    expect(downloadCanvasPng()).toBe(false);
    expect(seen).toEqual([]);
  });

  it("saves the picture of the plot through a link in the document, and leaves no link behind", async () => {
    const plot = document.createElement("canvas");
    plot.width = 6;
    plot.height = 4;
    document.body.append(plot);
    const context = plot.getContext("2d");
    if (context === null) throw new Error("The canvas cannot draw");
    context.fillStyle = "#4fc3f7";
    context.fillRect(3, 0, 3, 4);

    expect(downloadCanvasPng()).toBe(true);

    const [saved] = seen;
    if (saved === undefined) throw new Error("No download link was clicked");
    expect(seen).toHaveLength(1);
    expect([saved.attached, saved.name]).toEqual([true, STUDIO_CANVAS_PNG_FILENAME]);
    expect(document.querySelector("a")).toBeNull();
    const picture = await loadImage(saved.href);
    const read = createCanvas(picture.width, picture.height).getContext("2d");
    read.drawImage(picture, 0, 0);
    expect([picture.width, picture.height]).toEqual([6, 4]);
    expect([...read.getImageData(1, 1, 1, 1).data]).toEqual([0, 0, 0, 0]);
    expect([...read.getImageData(4, 1, 1, 1).data]).toEqual([0x4f, 0xc3, 0xf7, 255]);
  });
});
