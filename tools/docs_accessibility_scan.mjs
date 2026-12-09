// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Scan the built documentation site with axe-core against WCAG 2.1 A and AA

/**
 * Serve a built documentation site from 127.0.0.1 and scan its pages with axe-core.
 *
 * Usage: node tools/docs_accessibility_scan.mjs SITE_DIR REPORT_JSON [--prefix /path/] [--sample N]
 *        [--skip PAGE]...
 *
 * Every HTML page of SITE_DIR is opened in headless Chromium and checked against the
 * WCAG 2.0 and 2.1 A and AA rules. Playwright and @axe-core/playwright come from the
 * Studio frontend's locked dependencies (studio/frontend/package-lock.json), so the
 * scan needs `npm ci` there and a Playwright Chromium. The report lists every
 * violation by rule, impact and page; the exit status is 1 when any page has one.
 * `--prefix` serves the site below the path it is deployed at (`/sc-neurocore/` for
 * the `site_url` of mkdocs.yml), so pages that use absolute paths, such as 404.html,
 * load their styles as they do in production. `--sample N` scans every Nth page only,
 * for a quick local reading. Each `--skip PAGE` leaves one site-relative page out and lists it in
 * the report, so a skip is always visible. Animations and transitions are switched off before a
 * page is scanned, so every page is read in its final state, not halfway through a fade.
 */

import { createRequire } from "node:module";
import { createServer } from "node:http";
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";

const require = createRequire(path.resolve("studio/frontend/package.json"));
const { chromium } = require("@playwright/test");
const axeModule = require("@axe-core/playwright");
const AxeBuilder = axeModule.default ?? axeModule.AxeBuilder ?? axeModule;

/** A stylesheet that ends every animation and transition at once, leaving the final styles. */
const NO_MOTION =
  "*, *::before, *::after { animation-duration: 0s !important; animation-delay: 0s !important; " +
  "transition-duration: 0s !important; transition-delay: 0s !important; }";

/** The axe rule tags this scan enforces: WCAG 2.0 and 2.1, levels A and AA. */
export const WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"];

const CONTENT_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css",
  ".js": "text/javascript",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".woff2": "font/woff2",
  ".ico": "image/x-icon",
};

/**
 * Return every HTML page below a directory, as site-relative paths in sorted order.
 *
 * @param {string} root The built site directory.
 * @param {string} [relative] The subdirectory being walked.
 * @returns {string[]} The page paths.
 */
export function sitePages(root, relative = "") {
  const pages = [];
  for (const entry of readdirSync(path.join(root, relative), { withFileTypes: true })) {
    const child = path.posix.join(relative, entry.name);
    if (entry.isDirectory()) {
      pages.push(...sitePages(root, child));
    } else if (entry.name.endsWith(".html")) {
      pages.push(child);
    }
  }
  return pages.sort();
}

/**
 * Serve a directory read-only on an ephemeral 127.0.0.1 port.
 *
 * @param {string} root The directory to serve.
 * @param {string} prefix The URL path the site is served below, starting and ending with "/".
 * @returns {Promise<{server: import("node:http").Server, base: string}>} The server and its base URL.
 */
function serve(root, prefix) {
  const resolvedRoot = path.resolve(root);
  const server = createServer((request, response) => {
    const urlPath = decodeURIComponent(new URL(request.url, "http://127.0.0.1").pathname);
    if (!urlPath.startsWith(prefix)) {
      response.writeHead(404).end();
      return;
    }
    let file = path.resolve(resolvedRoot, `./${urlPath.slice(prefix.length)}`);
    if (!file.startsWith(resolvedRoot)) {
      response.writeHead(403).end();
      return;
    }
    try {
      if (statSync(file).isDirectory()) {
        file = path.join(file, "index.html");
      }
      const body = readFileSync(file);
      response.writeHead(200, {
        "content-type": CONTENT_TYPES[path.extname(file)] ?? "application/octet-stream",
      });
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      resolve({ server, base: `http://127.0.0.1:${server.address().port}${prefix}` });
    });
  });
}

/**
 * Scan the pages and write the report.
 *
 * @param {string[]} argv The command-line arguments after the script path.
 * @returns {Promise<number>} The exit status.
 */
async function main(argv) {
  const [siteDir, reportPath, ...rest] = argv;
  if (!siteDir || !reportPath) {
    console.error(
      "usage: node tools/docs_accessibility_scan.mjs SITE_DIR REPORT_JSON [--prefix /path/] [--sample N]",
    );
    return 2;
  }
  const sampleIndex = rest.indexOf("--sample");
  const stride = sampleIndex >= 0 ? Number(rest[sampleIndex + 1]) : 1;
  const skipped = rest.flatMap((value, index) => (rest[index - 1] === "--skip" ? [value] : []));
  const prefixIndex = rest.indexOf("--prefix");
  const prefix = prefixIndex >= 0 ? rest[prefixIndex + 1] : "/";
  if (!prefix.startsWith("/") || !prefix.endsWith("/")) {
    console.error(`--prefix must start and end with "/": ${prefix}`);
    return 2;
  }
  const pages = sitePages(siteDir)
    .filter((page) => !skipped.includes(page))
    .filter((_, index) => index % stride === 0);
  const { server, base } = await serve(siteDir, prefix);
  const browser = await chromium.launch();
  const context = await browser.newContext({ reducedMotion: "reduce" });
  const findings = [];
  try {
    for (const page of pages) {
      let result;
      let failure;
      // A page whose scan is interrupted, for example by a late navigation, is scanned once more; a page
      // that cannot be scanned twice is reported as a finding, so it can never pass unscanned.
      for (let attempt = 0; attempt < 2 && result === undefined; attempt += 1) {
        const tab = await context.newPage();
        try {
          await tab.goto(new URL(page, base).href, { waitUntil: "networkidle" });
          // The theme fades in late content, such as the repository facts; scan every element in its final state.
          await tab.addStyleTag({ content: NO_MOTION });
          await tab.evaluate(() => Promise.all(document.getAnimations().map((animation) => animation.finished)));
          result = await new AxeBuilder({ page: tab }).withTags(WCAG_TAGS).analyze();
        } catch (error) {
          failure = String(error).split("\n")[0];
        } finally {
          await tab.close();
        }
      }
      if (result === undefined) {
        findings.push({ page, rule: "scan-error", impact: "critical", nodes: 0, help: failure, targets: [] });
        continue;
      }
      for (const violation of result.violations) {
        findings.push({
          page,
          rule: violation.id,
          impact: violation.impact,
          nodes: violation.nodes.length,
          help: violation.help,
          targets: violation.nodes.slice(0, 5).map((node) => node.target.join(" ")),
        });
      }
    }
  } finally {
    await browser.close();
    server.close();
  }
  const byRule = {};
  for (const finding of findings) {
    byRule[finding.rule] ??= { impact: finding.impact, pages: 0, nodes: 0, help: finding.help };
    byRule[finding.rule].pages += 1;
    byRule[finding.rule].nodes += finding.nodes;
  }
  writeFileSync(
    reportPath,
    `${JSON.stringify({ tags: WCAG_TAGS, pages: pages.length, skipped, byRule, findings }, null, 2)}\n`,
  );
  console.log(`axe-core WCAG 2.1 A/AA: ${pages.length} pages, ${findings.length} page violations`);
  for (const page of skipped) {
    console.log(`  skipped: ${page}`);
  }
  for (const [rule, summary] of Object.entries(byRule)) {
    console.log(`  ${rule} (${summary.impact}): ${summary.pages} pages, ${summary.nodes} nodes — ${summary.help}`);
  }
  return findings.length === 0 ? 0 : 1;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  process.exitCode = await main(process.argv.slice(2));
}
