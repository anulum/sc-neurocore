// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the list of an evidence bundle's artefacts

// @vitest-environment happy-dom

import { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import EvidenceBundleArtifactList from "./EvidenceBundleArtifactList";

describe("EvidenceBundleArtifactList", () => {
  it("downloads the artefact of its row, and waits while one is on its way", () => {
    Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
    const host = document.createElement("div");
    const root = createRoot(host);
    const asked: string[] = [];
    const rows = ["evidence/first.json", "evidence/second.bin"];
    const draw = (loading: boolean) => {
      act(() => {
        root.render(
          <EvidenceBundleArtifactList
            ariaLabel="Bundle"
            artifacts={rows.map((relative_path) => ({ relative_path, sha256: "e".repeat(64), size_bytes: 3 * 1024 * 1024 }))}
            downloadLabelPrefix="Download"
            loading={loading}
            onDownloadArtifact={(path) => { asked.push(path); }}
          />,
        );
      });
      return Array.from(host.querySelectorAll("button"));
    };
    try {
      const [, second] = draw(false);
      expect(second?.style.cursor).toBe("pointer");
      act(() => { second?.click(); });
      expect(asked).toEqual(["evidence/second.bin"]);
      expect(host.querySelector("small")?.textContent).toBe("3.0 MiB - sha eeeeeeeeeeee");

      const waiting = draw(true);
      expect(waiting.map(({ disabled, style }) => [disabled, style.cursor])).toEqual([[true, "wait"], [true, "wait"]]);
      act(() => { for (const button of waiting) button.click(); });
      expect(asked).toHaveLength(1);
    } finally {
      act(() => { root.unmount(); });
      Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
    }
  });

  it("renders artifact metadata and download labels", () => {
    const html = renderToStaticMarkup(
      <EvidenceBundleArtifactList
        ariaLabel="Compile evidence bundle artefacts"
        artifacts={[
          {
            relative_path: "evidence/replay.json",
            sha256: "c".repeat(64),
            size_bytes: 128,
          },
          {
            relative_path: "evidence/large.json",
            sha256: "d".repeat(64),
            size_bytes: 2048,
          },
        ]}
        downloadLabelPrefix="Download compile evidence artefact"
        loading={false}
        onDownloadArtifact={() => undefined}
      />,
    );

    expect(html).toContain("Compile evidence bundle artefacts");
    expect(html).toContain("evidence/replay.json");
    expect(html).toContain("128 B - sha cccccccccccc");
    expect(html).toContain("Download compile evidence artefact evidence/replay.json");
    expect(html).toContain("evidence/large.json");
    expect(html).toContain("2.0 KiB - sha dddddddddddd");
  });

  it("renders nothing without artifacts", () => {
    const html = renderToStaticMarkup(
      <EvidenceBundleArtifactList
        ariaLabel="Empty evidence bundle artifacts"
        artifacts={[]}
        downloadLabelPrefix="Download empty evidence artifact"
        loading={false}
        onDownloadArtifact={() => undefined}
      />,
    );

    expect(html).toBe("");
  });
});
