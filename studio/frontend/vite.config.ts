// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Build configuration: federation, editor notices, sanitiser and icon font

import { federation } from "@module-federation/vite";
import react from "@vitejs/plugin-react";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import type { Plugin } from "vite";
import { replaceSanitiser } from "./scripts/monaco-sanitiser.ts";

const editorPackage = new URL("./node_modules/monaco-editor/", import.meta.url);
const editorStyle = "vs/editor/editor.main.css";
const editorManifest = JSON.parse(readFileSync(new URL("package.json", editorPackage), "utf8")) as {
  dependencies: { dompurify: string };
};

/** Package the editor's notices, serve its icon font from the application origin and renew its sanitiser. */
const monacoDistribution: Plugin = {
  name: "studio-monaco-distribution",
  /** Externalise the pinned distribution's codicon bytes, and exchange its copy of DOMPurify. */
  generateBundle() {
    const stylesheet = readFileSync(new URL(`min/${editorStyle}`, editorPackage), "utf8");
    const inlineFonts = [...stylesheet.matchAll(/@font-face\{font-family:codicon;[^{}]*?src:url\((["']?)(data:font\/ttf;base64,([A-Za-z0-9+/=]+))\1\)/g)];
    const [, , url, encoded] = inlineFonts[0] ?? [];
    if (inlineFonts.length !== 1 || url === undefined || encoded === undefined) {
      this.error("Expected one embedded codicon TrueType font in the pinned Monaco stylesheet.");
    }
    const font = Buffer.from(encoded, "base64");
    if (font.length < 12 || font.readUInt32BE() !== 0x00010000 || font.toString("base64") !== encoded) {
      this.error("The embedded Monaco codicon asset is not a canonical TrueType font.");
    }
    const fontName = `codicon-${createHash("sha256").update(font).digest("hex")}.ttf`;
    this.emitFile({ type: "asset", fileName: `vs/editor/${fontName}`, source: font });
    this.emitFile({ type: "asset", fileName: editorStyle, source: stylesheet.replace(url, `./${fontName}`) });
    const embedded = editorManifest.dependencies.dompurify;
    const sanitiser = readFileSync(new URL("../dompurify/dist/purify.min.js", editorPackage), "utf8");
    const holders = readdirSync(new URL("min/vs/", editorPackage)).filter((name) => name.endsWith(".js")).flatMap((name) => {
      const text = readFileSync(new URL(`min/vs/${name}`, editorPackage), "utf8");
      return text.includes(`.version="${embedded}"`) ? [{ name, text }] : [];
    });
    const [holder] = holders;
    if (holders.length !== 1 || holder === undefined) {
      this.error(`Expected one built file of Monaco with DOMPurify ${embedded}.`);
    }
    this.emitFile({
      type: "asset", fileName: `vs/${holder.name}`, source: replaceSanitiser(holder.text, embedded, sanitiser),
    });
    for (const notice of ["LICENSE", "ThirdPartyNotices.txt"]) {
      this.emitFile({
        type: "asset", fileName: `vs/${notice}`, source: readFileSync(new URL(notice, editorPackage)),
      });
    }
  },
};

const studioApiOrigin = process.env.SC_NEUROCORE_STUDIO_API_ORIGIN
  ?? "http://127.0.0.1:8001";

const studioApiProxy = {
  "/api": {
    target: studioApiOrigin,
    changeOrigin: true,
  },
  // The progress socket (characterisation) is same-origin too; without this
  // entry the dev server and preview left its upgrade unanswered.
  "/ws": {
    target: studioApiOrigin,
    changeOrigin: true,
    ws: true,
  },
} as const;

const reactSharedContract = {
  react: { singleton: true, requiredVersion: "19.3.1" },
  "react-dom": { singleton: true, requiredVersion: "19.3.1" },
} as const;

export default defineConfig({
  base: "/studios/sc-neurocore/",
  // Vite serves and packages these existing dependency assets. Both entry
  // surfaces select them instead of relying on an editor CDN at runtime.
  publicDir: fileURLToPath(new URL("min", editorPackage)),
  plugins: [
    monacoDistribution,
    react(),
    federation({
      name: "sc_neurocore",
      filename: "remoteEntry.js",
      dev: {
        disableDynamicRemoteTypeHints: true,
        disableHotTypesReload: true,
      },
      dts: {
        consumeTypes: false,
        generateTypes: true,
      },
      exposes: {
        "./SnnStudioPanel": "./src/SnnStudioPanel.tsx",
      },
      shared: reactSharedContract,
    }),
  ],
  build: {
    target: "esnext",
  },
  optimizeDeps: {
    // The dev server must re-optimise on every start rather than reuse the
    // cache in `node_modules/.vite`.
    //
    // Module federation serves React through its own shared-module graph. With
    // a cache warm from an earlier dev run, the two disagree about which copy
    // of `react/jsx-dev-runtime` is in force and the browser fails with
    // `_jsxDEV is not a function`. The symptom is unusually easy to
    // misattribute: a cold run passes, so the first thing anyone tries works,
    // and only the *second* run of the same suite fails. CI checks out fresh
    // and is therefore always cold, which is why this never showed there.
    //
    // Measured 2026-09-07 on the default Playwright suite: cold 5 of 5 passing,
    // warm 5 of 5 failing, and with this option cold, warm and warm-again all
    // 5 of 5. Excluding the shared packages from the optimiser was tried first
    // and did not fix it. `optimizeDeps` is dev-only; the production build is
    // untouched.
    force: true,
  },
  server: {
    proxy: studioApiProxy,
  },
  preview: {
    cors: true,
    // The built bundle calls a same-origin /api, so a preview that cannot
    // reach the Studio backend can only ever render an empty catalogue.
    proxy: studioApiProxy,
  },
});
