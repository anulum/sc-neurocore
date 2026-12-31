// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The editor of the page uses the DOMPurify of the lock

/** Exchange the sanitiser in small built files and in the locked editor itself. */
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import { replaceSanitiser } from "./monaco-sanitiser.ts";

const packages = new URL("../node_modules/", import.meta.url);
const released = readFileSync(new URL("dompurify/dist/purify.min.js", packages), "utf8");
const { version: locked } = JSON.parse(readFileSync(new URL("dompurify/package.json", packages), "utf8")) as {
  version: string;
};
const own = 'function own(){const e=t=>own(t);return e.version="1.2.3",e.sanitize=t=>"kept: "+t,e}';

/**
 * Run a built file and read the sanitiser that it made.
 *
 * @param text - A script that leaves its sanitiser in the global `made`.
 * @returns The release of the sanitiser, and whether it found a document to work with.
 */
function madeBy(text: string): { version: string; isSupported: boolean } {
  const page: { made?: { version: string; isSupported: boolean } } = {};
  runInNewContext(text, page);
  assert.ok(page.made);
  return { version: page.made.version, isSupported: page.made.isSupported };
}

void test("the file makes the given release and keeps what stands around it", () => {
  const before = "const first=1;", after = "var made=own();const last={version:\"1.2.3\"};";
  const changed = replaceSanitiser(`${before}${own}${after}`, "1.2.3", released);
  assert.ok(changed.startsWith(`${before}function own(){`) && changed.endsWith(after));
  assert.ok(!changed.includes("kept: ") && !changed.includes("sourceMappingURL"));
  assert.deepEqual(madeBy(changed), { version: locked, isSupported: false });
});

void test("a file without the named copy, or with two, stops the build", () => {
  const refused = { message: "Expected one copy of DOMPurify 1.2.3 in the built editor." };
  const other = own.replace("1.2.3", "1.2.4");
  for (const text of ["", other, 'const e={};e.version="1.2.3";', `${own}${own.replaceAll("own", "second")}`]) {
    assert.throws(() => replaceSanitiser(text, "1.2.3", released), refused);
  }
});

void test("the locked editor holds the copy that its manifest names, once", () => {
  const editor = new URL("monaco-editor/", packages);
  const manifest = JSON.parse(readFileSync(new URL("package.json", editor), "utf8")) as {
    dependencies: { dompurify: string };
  };
  const embedded = manifest.dependencies.dompurify;
  const stated = `.version="${embedded}"`;
  const texts = readdirSync(new URL("min/vs/", editor), { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".js"))
    .map((entry) => readFileSync(new URL(`min/vs/${entry.name}`, editor), "utf8"))
    .filter((text) => text.includes(stated));
  assert.equal(texts.length, 1);
  const changed = replaceSanitiser(String(texts[0]), embedded, released);
  assert.ok(!changed.includes(stated));
  assert.equal(changed.split(`DOMPurify ${locked} |`).length, 2);
});
