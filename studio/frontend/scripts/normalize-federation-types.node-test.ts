// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reproducible federation declaration archive

/** Exercise real producer archives and the public command, with native Node coverage. */
import AdmZip from "adm-zip";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, test } from "node:test";
import { fileURLToPath } from "node:url";

const command = fileURLToPath(new URL("./normalize-federation-types.ts", import.meta.url));
const temporary: string[] = [];

/** Remove only temporary directories allocated by these acceptance cases. */
function cleanup(): void {
  for (const directory of temporary.splice(0)) rmSync(directory, { recursive: true, force: true });
}
afterEach(cleanup);

/**
 * Allocate one owned directory for a complete archive scenario.
 *
 * @returns The newly allocated absolute path.
 */
function directory(): string {
  const path = mkdtempSync(join(tmpdir(), "studio-type-archive-"));
  temporary.push(path);
  return path;
}

/**
 * Write declarations with controlled order, source time and POSIX permissions.
 *
 * @param path - Destination ZIP filename.
 * @param privateBuild - Use owner-only modes and reversed producer order.
 */
function producer(path: string, privateBuild: boolean): void {
  const zip = new AdmZip({ noSort: true });
  const names = ["compiled-types/", "compiled-types/panel.d.ts", "compiled-types/Panel.d.ts", "compiled-types/neurón.d.ts"];
  for (const name of privateBuild ? names.slice().reverse() : names) {
    const directoryEntry = name.endsWith("/");
    const body = directoryEntry ? Buffer.alloc(0) : Buffer.from(`// ${name}\nexport interface Panel { ready: boolean; }\n`);
    const mode = directoryEntry ? (privateBuild ? 0o700 : 0o755) : (privateBuild ? 0o600 : 0o644);
    const entry = zip.addFile(name, body, name, mode);
    entry.header.time = new Date(privateBuild ? 2024 : 2026, 5, 7, 8, 9, 10);
  }
  zip.addZipComment("sc_neurocore complete declaration contract");
  zip.writeZip(path);
}

/** Check source-order, mode and timezone independence, payload custody and idempotence. */
function reproducibility(): void {
  const root = directory();
  const first = join(root, "first.zip");
  const second = join(root, "second.zip");
  producer(first, true);
  producer(second, false);
  const inputNames = (path: string) => new AdmZip(path).getEntries().map(entry => entry.entryName);
  assert.notDeepEqual(inputNames(first), inputNames(second));
  const original = new AdmZip(first);
  execFileSync(process.execPath, [command, first], { env: { ...process.env, TZ: "Pacific/Honolulu" } });
  execFileSync(process.execPath, [command, second], { env: { ...process.env, TZ: "Europe/Zurich" } });
  const normalized = readFileSync(first);
  assert.deepEqual(normalized, readFileSync(second));
  const actual = new AdmZip(first);
  assert.equal(actual.getZipComment(), original.getZipComment());
  assert.deepEqual(actual.getEntries().map(entry => entry.entryName), [
    "compiled-types/", "compiled-types/Panel.d.ts", "compiled-types/neurón.d.ts", "compiled-types/panel.d.ts",
  ]);
  for (const entry of original.getEntries()) {
    const retained = actual.getEntry(entry.entryName);
    assert.ok(retained);
    assert.deepEqual(retained.getData(), entry.getData());
    assert.equal(retained.comment, entry.comment);
    assert.equal(retained.attr >>> 16, entry.isDirectory ? 0o40755 : 0o100644);
  }
  execFileSync(process.execPath, [command, first], { env: { ...process.env, TZ: "UTC" } });
  assert.deepEqual(readFileSync(first), normalized);
}
await test("normalizes order, modes and dates while preserving declarations and comments", reproducibility);

/**
 * Refuse invalid inputs without replacing archives or unrelated output.
 *
 * @param kind - Missing argument, absent archive or corrupt archive scenario.
 */
function refusal(kind: string): void {
  const root = directory();
  const archive = join(root, "types.zip");
  const sibling = join(root, "retained.txt");
  writeFileSync(sibling, "preserve unrelated output");
  if (kind === "corrupt") writeFileSync(archive, "invalid ZIP input");
  const args = kind === "argument" ? [command] : [command, archive];
  assert.throws(execFileSync.bind(null, process.execPath, args, { stdio: "pipe" }));
  assert.equal(readFileSync(sibling, "utf8"), "preserve unrelated output");
  if (kind === "corrupt") assert.equal(readFileSync(archive, "utf8"), "invalid ZIP input");
}
for (const kind of ["argument", "missing", "corrupt"]) {
  await test(`refuses ${kind} without replacing an archive or sibling`, refusal.bind(null, kind));
}
