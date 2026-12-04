// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Frontend coverage policy acceptance

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, test } from "node:test";
import { fileURLToPath } from "node:url";

import { CLASSIFIED_LEDGER_SCHEMA, LEDGER_SCHEMA } from "./coverage-ledger.ts";
import { main } from "./coverage-ratchet.ts";
import { supplementalCoverageSources } from "./coverage-scope.ts";
import type { CoverageCohort } from "./coverage-scope.ts";

const temporary: string[] = [];
const scopes = Object.keys(supplementalCoverageSources) as (keyof typeof supplementalCoverageSources)[];
const sources = [...new Set(["src/example.ts", "src/retained.ts", ...Object.values(supplementalCoverageSources).flat()])];
const cli = fileURLToPath(new URL("./coverage-ratchet.ts", import.meta.url));

/** Remove only the trees created by this test file. */
function clean(): void {
  for (const folder of temporary.splice(0)) rmSync(folder, { recursive: true, force: true });
}
afterEach(clean);

/**
 * Write a new file into the owned fixture worktree or report folder.
 *
 * @param path - Fixture path.
 * @param content - Exact bytes to write.
 */
function write(path: string, content: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

/**
 * Commit the current fixture as an exact Git object.
 *
 * @param root - The fixture checkout.
 * @returns The commit hash.
 */
function commit(root: string): string {
  execFileSync("git", ["add", "-A"], { cwd: root });
  execFileSync("git", ["-c", "user.name=Coverage test", "-c", "user.email=coverage@example.org",
    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "commit", "--quiet", "-m", "fixture"], { cwd: root });
  return execFileSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8" }).trim();
}

/**
 * Write one retained coverage floor for the fixture's deliberately partial file.
 *
 * @param root - Frontend path.
 * @param percent - Candidate percentage for the one retained partial file.
 * @param path - The path that owns the partial floor.
 */
function ledger(root: string, percent: number, path = "src/example.ts"): void {
  write(join(root, "coverage-ledger.json"), JSON.stringify({
    schema: LEDGER_SCHEMA,
    files: { [path]: { statements: percent, branches: percent } },
  }));
}

/**
 * Prepare a real checkout with the production cohort inventory.
 *
 * @returns The project location and accepted base SHA.
 */
function fixture(): { root: string; base: string; receipts: string } {
  const checkout = mkdtempSync(join(tmpdir(), "studio-coverage-ratchet-test-"));
  temporary.push(checkout);
  const root = join(checkout, "studio/frontend");
  const receipts = join(checkout, ".git/receipts");
  mkdirSync(receipts, { recursive: true });
  execFileSync("git", ["init", "--quiet", checkout]);
  for (const path of sources) write(join(root, path), "export const value = 1;\n");
  write(join(root, "src/example.ts"), "export const old = 1;\nexport const changed = 1;\n");
  ledger(root, 50);
  return { root, base: commit(root), receipts };
}

/**
 * Record the real command result without altering process exit state.
 *
 * @param root - Fixture frontend root.
 * @param args - Argument vector.
 * @returns Diagnostics and the public exit status.
 */
function run(root: string, ...args: string[]): { status: number; text: string } {
  const output: string[] = [];
  const status = main(args, root, (line) => { output.push(line); });
  return { status, text: output.join("\n") };
}

/**
 * Return raw report coordinates for a line in the fixed test input.
 *
 * @param line - Source line.
 * @returns The Istanbul location.
 */
function location(line: number) {
  return { start: { line, column: 0 }, end: { line, column: 5 } };
}

/**
 * Write coverage input in the public Vitest V8 report format and record it.
 *
 * @param root - Fixture frontend root.
 * @param receipts - Output directory.
 * @param cohort - Coverage profile being checked.
 * @param hit - Whether the edited executable line ran.
 * @param omit - A source whose counters are absent.
 * @returns The receipt producer's verdict.
 */
function record(root: string, receipts: string, cohort: CoverageCohort, hit: number, omit?: string) {
  const paths = cohort === "default" ? sources : supplementalCoverageSources[cohort];
  const rows = Object.fromEntries(paths.filter((path) => path !== omit).map((path) => {
    const partial = path === "src/example.ts";
    const line = location(1);
    const edited = location(2);
    return [join(root, path), {
      statementMap: partial ? { 0: line, 1: edited } : { 0: line },
      s: partial ? { 0: 1 - hit, 1: hit } : { 0: 1 },
      branchMap: partial ? { 0: { loc: edited, locations: [edited, { start: {}, end: {} }] } } : {},
      b: partial ? { 0: [hit, 1 - hit] } : {},
    }];
  }));
  const path = join(receipts, `${cohort}-raw.json`);
  write(path, JSON.stringify(rows));
  return run(root, "record", cohort, path, join(receipts, `${cohort}.json`));
}

/**
 * Write a coherent set of reports from each independent profile.
 *
 * @param root - Fixture frontend root.
 * @param receipts - Output directory.
 * @param hit - Whether the edited statement ran.
 */
function reports(root: string, receipts: string, hit: number): void {
  for (const cohort of ["default", ...scopes] as const) {
    assert.deepEqual(record(root, receipts, cohort, hit), { status: 0, text: "" });
  }
}

await test("the pre-push command rejects the lower floor even when the candidate selected it", () => {
  const { root, base } = fixture();
  ledger(root, 49);
  const head = commit(root);
  const command = spawnSync(process.execPath, [cli, "floors", base], { cwd: root, encoding: "utf8" });
  assert.equal(command.status, 1, command.stderr);
  assert.match(command.stdout, /branches floor fell from 50 % to 49 %/);
  assert.match(command.stdout, /statements floor fell from 50 % to 49 %/);
  assert.equal(run(root, "floors", head).status, 0);
});

await test("the published ledger may be classified without resetting floors or restoring an unclassified format", () => {
  const { root, base } = fixture();
  const classified = {
    schema: CLASSIFIED_LEDGER_SCHEMA,
    files: {
      "src/example.ts": {
        statements: 50,
        branches: 50,
        reason: "The accepted report leaves one conditional path unexercised.",
        todo: "Check the saved state after the conditional operation runs.",
      },
    },
  };
  write(join(root, "coverage-ledger.json"), JSON.stringify(classified));
  const classifiedRevision = commit(root);
  assert.equal(run(root, "floors", base).status, 0);

  ledger(root, 50);
  commit(root);
  const result = run(root, "floors", classifiedRevision);
  assert.equal(result.status, 1);
  assert.match(result.text, /removed frontend coverage debt classification/);
});

await test("the floors reject retirement of a retained source and a low new entry", () => {
  const { root, base } = fixture();
  ledger(root, 50, "src/retained.ts");
  commit(root);
  const result = run(root, "floors", base);
  assert.equal(result.status, 1);
  assert.match(result.text, /example\.ts: a retained source lost/);
  assert.match(result.text, /retained\.ts: a new coverage ledger entry requires 100 %/);
});

await test("moving production code into a test file does not retire its coverage", () => {
  const { root, base } = fixture();
  renameSync(join(root, "src/example.ts"), join(root, "src/example.test.ts"));
  ledger(root, 100, "src/retained.ts");
  commit(root);
  const result = run(root, "floors", base);
  assert.equal(result.status, 1);
  assert.match(result.text, /example\.ts: tracked production source was moved outside/);
});

await test("rewritten production code remains in the roster when moved beyond src", () => {
  const { root, receipts } = fixture();
  assert.equal(record(root, receipts, "default", 1).status, 0);
  rmSync(join(root, "src/example.ts"));
  write(join(root, "lib/pricing.ts"), "export function price(cost: number) { return Math.max(0, cost * 2); }\n");
  ledger(root, 100, "src/retained.ts");
  commit(root);
  const raw = join(receipts, "default-raw.json");
  const observed = JSON.parse(readFileSync(raw, "utf8")) as Record<string, unknown>;
  const before = join(root, "src/example.ts");
  const { [before]: old, ...remaining } = observed;
  assert.ok(old !== undefined);
  write(raw, JSON.stringify(remaining));
  const result = run(root, "record", "default", raw, join(receipts, "default.json"));
  assert.equal(result.status, 2);
  assert.match(result.text, /default: missing coverage for lib\/pricing\.ts/);
});

await test("the producer refuses an absent file and an uncommitted source", () => {
  const { root, receipts } = fixture();
  assert.match(record(root, receipts, "default", 0, "src/retained.ts").text, /missing coverage for src\/retained\.ts/);
  write(join(root, "src/retained.ts"), "export const dirty = 1;\n");
  assert.equal(record(root, receipts, "default", 0).status, 2);
});

await test("the final command catches changed statements and branches even when the percentage stays equal", () => {
  const { root, base, receipts } = fixture();
  write(join(root, "src/example.ts"), "export const old = 1;\nexport const changed = 2;\n");
  commit(root);
  reports(root, receipts, 0);
  const result = run(root, "verify", base, receipts);
  assert.equal(result.status, 1);
  assert.match(result.text, /example\.ts:2-2: uncovered changed statements/);
  assert.match(result.text, /example\.ts:2-2: uncovered changed branches/);
  assert.match(result.text, /exact supplemental files/);
});

await test("the final command accepts unchanged debt and fully exercised changes with all native cohorts", () => {
  const { root, base, receipts } = fixture();
  write(join(root, "src/example.ts"), "export const old = 1;\nexport const changed = 2;\n");
  commit(root);
  reports(root, receipts, 0);
  const rawPath = join(receipts, "default-raw.json");
  const rows = JSON.parse(readFileSync(rawPath, "utf8")) as Record<string, unknown>;
  const entry = join(root, "src/example.ts");
  rows[entry] = {
    statementMap: { 0: location(1), 1: location(2) },
    s: { 0: 0, 1: 1 },
    branchMap: { 0: { loc: location(1), locations: [location(1), { start: {}, end: {} }] } },
    b: { 0: [0, 1] },
  };
  write(rawPath, JSON.stringify(rows));
  assert.equal(run(root, "record", "default", rawPath, join(receipts, "default.json")).status, 0);
  const accepted = run(root, "verify", base, receipts);
  assert.equal(accepted.status, 0, accepted.text);
});

await test("a report for a prior commit and a missing native receipt both fail closed", () => {
  const { root, base, receipts } = fixture();
  reports(root, receipts, 0);
  write(join(root, "src/example.ts"), "// Changed without collecting new reports.\n");
  commit(root);
  assert.match(run(root, "verify", base, receipts).text, /does not match the candidate revision/);
  reports(root, receipts, 0);
  rmSync(join(receipts, "compiler.json"));
  assert.equal(run(root, "verify", base, receipts).status, 2);
});

await test("a no-op or missing base is never inferred from an invalid argument", () => {
  const { root } = fixture();
  assert.match(run(root, "floors", "0".repeat(40)).text, /full, nonzero base commit/);
  assert.equal(run(root).status, 2);
});

await test("only an actual source deletion can retire its ledger entry", () => {
  const { root, base } = fixture();
  rmSync(join(root, "src/example.ts"));
  ledger(root, 100, "src/retained.ts");
  commit(root);
  assert.equal(run(root, "floors", base).status, 0);
  ledger(root, 50, "src/example.ts");
  commit(root);
  assert.match(run(root, "floors", base).text, /example\.ts: coverage ledger entry has no tracked/);
});

await test("committed aggregate floors can only increase", () => {
  const { root, base } = fixture();
  const path = join(root, "coverage-aggregate.json");
  write(path, '{"statements": 90, "branches": 90}');
  const raised = commit(root);
  assert.equal(run(root, "floors", base).status, 0);
  write(path, '{"statements": 89, "branches": 90}');
  commit(root);
  assert.match(run(root, "floors", raised).text, /aggregate statements floor fell/);
  rmSync(path);
  commit(root);
  assert.match(run(root, "floors", raised).text, /removed the frontend aggregate floors/);
});

await test("actual default measurements must satisfy the accepted aggregate independently of native cohorts", () => {
  const { root, base, receipts } = fixture();
  write(join(root, "coverage-aggregate.json"), '{"statements": 100, "branches": 100}');
  commit(root);
  reports(root, receipts, 0);
  const result = run(root, "verify", base, receipts);
  assert.equal(result.status, 1);
  assert.match(result.text, /default statements: [\d.]+ % is below the aggregate floor 100 %/);
  assert.match(result.text, /default branches: 50 % is below the aggregate floor 100 %/);
});

await test("an old authenticated coverage receipt cannot substitute a different source object", () => {
  const { root, base, receipts } = fixture();
  reports(root, receipts, 0);
  const path = join(receipts, "default.json");
  const receipt = JSON.parse(readFileSync(path, "utf8")) as { files: Record<string, { blob: string }> };
  const entry = receipt.files["src/example.ts"];
  assert.ok(entry !== undefined);
  entry.blob = "1".repeat(40);
  write(path, JSON.stringify(receipt));
  assert.match(run(root, "verify", base, receipts).text, /incorrect Git source identity for src\/example\.ts/);
});

await test("the native receipt cannot lower a whole-file requirement", () => {
  const { root, receipts } = fixture();
  const raw = join(receipts, "hardware-raw.json");
  assert.equal(record(root, receipts, "hardware", 1).status, 0);
  const rows = JSON.parse(readFileSync(raw, "utf8")) as Record<string, { s: Record<string, number> }>;
  const entry = rows[join(root, supplementalCoverageSources.hardware[0])];
  assert.ok(entry !== undefined);
  entry.s["0"] = 0;
  write(raw, JSON.stringify(rows));
  assert.match(run(root, "record", "hardware", raw, join(receipts, "hardware.json")).text, /independent 100 % gate/);
});

await test("counter truncation, invalid source coordinates and extra report files are rejected", () => {
  const { root, receipts } = fixture();
  const raw = join(receipts, "default-raw.json");
  assert.equal(record(root, receipts, "default", 0).status, 0);
  const rows = JSON.parse(readFileSync(raw, "utf8")) as Record<string, unknown>;
  const file = join(root, "src/retained.ts");
  const rawRow = rows[file];
  const paths = join(receipts, "default.json");
  write(raw, JSON.stringify({ ...rows, [file]: {
    statementMap: { 0: location(1) }, s: { 0: 1, 1: 0 }, branchMap: {}, b: {},
  } }));
  assert.match(run(root, "record", "default", raw, paths).text, /counters and executable ranges disagree/);
  write(raw, JSON.stringify({ ...rows, [file]: {
    statementMap: { 0: location(0) }, s: { 0: 1 }, branchMap: {}, b: {},
  } }));
  assert.match(run(root, "record", "default", raw, paths).text, /invalid source bounds/);
  write(raw, JSON.stringify({ ...rows, [join(root, "src/untracked.ts")]: rawRow }));
  assert.match(run(root, "record", "default", raw, paths).text, /unexpected coverage source/);
});

await test("a focused cohort can qualify a touched file without lifting the default aggregate", () => {
  const { root, base, receipts } = fixture();
  const hardware = supplementalCoverageSources.hardware[0];
  write(join(root, hardware), "export const value = 2;\n");
  commit(root);
  reports(root, receipts, 0);
  const input = join(receipts, "default-raw.json");
  const rows = JSON.parse(readFileSync(input, "utf8")) as Record<string, { s: Record<string, number> }>;
  const entry = rows[join(root, hardware)];
  assert.ok(entry !== undefined);
  entry.s["0"] = 0;
  // The default roster has an implicit 100 % requirement for previously unlisted sources.
  write(input, JSON.stringify(rows));
  assert.equal(run(root, "record", "default", input, join(receipts, "default.json")).status, 0);
  const result = run(root, "verify", base, receipts);
  assert.equal(result.status, 1);
  assert.match(result.text, /HardwareCatalogue\.tsx: a file new to the ledger must be at 100 %/);
  assert.doesNotMatch(result.text, /HardwareCatalogue\.tsx:\d+-\d+: uncovered changed/);
});

await test("removing an operand still changes the enclosing executable statement", () => {
  const { root, receipts } = fixture();
  const source = join(root, "src/example.ts");
  write(source, "export const old = 1;\nexport const changed = (\n  old\n  + 1\n);\n");
  const base = commit(root);
  write(source, "export const old = 1;\nexport const changed = (\n  old\n);\n");
  commit(root);
  reports(root, receipts, 1);
  const raw = join(receipts, "default-raw.json");
  const rows = JSON.parse(readFileSync(raw, "utf8")) as Record<string, unknown>;
  rows[source] = { statementMap: { 0: location(1), 1: { start: { line: 2 }, end: { line: 5, column: 0 } } },
    s: { 0: 1, 1: 0 }, branchMap: {}, b: {} };
  write(raw, JSON.stringify(rows));
  assert.equal(run(root, "record", "default", raw, join(receipts, "default.json")).status, 0);
  assert.match(run(root, "verify", base, receipts).text, /example\.ts:2-4: uncovered changed statements/);
});

await test("a binary classification or a coverage suppression does not hide changed code", () => {
  const { root, base, receipts } = fixture();
  write(join(root, "src/example.ts"), "/* v8 ignore next */\nexport const changed = 2;\n");
  write(join(root, ".gitattributes"), "src/example.ts -diff\n");
  commit(root);
  reports(root, receipts, 0);
  assert.match(run(root, "verify", base, receipts).text, /changed source has no readable Git line ranges/);
  rmSync(join(root, ".gitattributes"));
  commit(root);
  reports(root, receipts, 0);
  assert.match(run(root, "verify", base, receipts).text, /changed production source contains a coverage suppression/);
});

await test("a declared production file may be executable but cannot become a symlink", () => {
  const { root, base } = fixture();
  const path = join(root, "src/retained.ts");
  chmodSync(path, 0o755);
  write(join(root, "src/readme.txt"), "Guide");
  write(join(root, "src/shapes.d.ts"), "export type Shape = string;");
  write(join(root, "src/plots/mockPlotContext.ts"), "export const fixture = 1;");
  commit(root);
  assert.equal(run(root, "floors", base).status, 0);
  rmSync(path);
  symlinkSync("example.ts", path);
  commit(root);
  assert.match(run(root, "floors", base).text, /tracked production source must be a regular file/);
});

await test("an empty production inventory cannot provide a coverage baseline", () => {
  const { root, base } = fixture();
  rmSync(join(root, "src"), { recursive: true });
  commit(root);
  assert.match(run(root, "floors", base).text, /tracked frontend production scope is empty/);
});

await test("aggregate floor metadata must contain two valid comparable numbers", () => {
  const { root, base } = fixture();
  const ledgerPath = join(root, "coverage-aggregate.json");
  for (const input of [null, {}, 100, { statements: 90 }]) {
    write(ledgerPath, JSON.stringify(input));
    commit(root);
    assert.match(run(root, "floors", base).text, /needs statement and branch floors/);
  }
  for (const [statements, branches] of [[80, 90], [101, 90], [90, 80], [90, 101], ["90", 90], [90, "90"]]) {
    write(ledgerPath, JSON.stringify({ statements, branches }));
    commit(root);
    assert.match(run(root, "floors", base).text, /must retain the original published floors/);
  }
});

await test("the receipt producer validates the public report object, counters and paths", () => {
  const { root, receipts } = fixture();
  const raw = join(receipts, "default-raw.json");
  assert.equal(record(root, receipts, "default", 0).status, 0);
  const rows = JSON.parse(readFileSync(raw, "utf8")) as Record<string, unknown>;
  const file = join(root, "src/retained.ts");
  const output = join(receipts, "default.json");
  for (const invalid of [null, 0, []]) {
    write(raw, JSON.stringify(invalid));
    assert.match(run(root, "record", "default", raw, output).text, /expected a coverage report object/);
  }
  for (const value of ["0", -1, 0.5]) {
    write(raw, JSON.stringify({ ...rows, [file]: {
      statementMap: { 0: location(1) }, s: { 0: value }, branchMap: {}, b: {},
    } }));
    assert.match(run(root, "record", "default", raw, output).text, /expected a nonnegative integer/);
  }
  write(raw, JSON.stringify({ ...rows, [file]: {
    statementMap: { 0: { start: { line: 2 }, end: { line: 1, column: 0 } } }, s: { 0: 1 }, branchMap: {}, b: {},
  } }));
  assert.match(run(root, "record", "default", raw, output).text, /invalid source bounds/);
  for (const invalid of ["src/retained.ts", "../outside.ts"]) {
    write(raw, JSON.stringify({ ...rows, [invalid]: rows[file] }));
    assert.match(run(root, "record", "default", raw, output).text, /outside the frontend or is duplicated/);
  }
  for (const [locations, hits] of [[null, [1]], [[location(1)], null], [[], []], [[location(1)], [1, 1]]]) {
    write(raw, JSON.stringify({ ...rows, [file]: {
      statementMap: {}, s: {}, branchMap: { 0: { loc: location(1), locations } }, b: { 0: hits },
    } }));
    assert.match(run(root, "record", "default", raw, output).text, /invalid coverage for decision/);
  }
});

await test("transported receipts must preserve all executable ranges", () => {
  const { root, base, receipts } = fixture();
  reports(root, receipts, 0);
  const path = join(receipts, "default.json");
  const receipt = JSON.parse(readFileSync(path, "utf8")) as {
    files: Record<string, { coverage: { statements: unknown } }>;
  };
  const entry = receipt.files["src/example.ts"];
  assert.ok(entry !== undefined);
  for (const [ranges, message] of [
    [null, /missing statements coverage ranges/],
    [[{ first: 0, last: 1, hits: 1 }], /invalid recorded source bounds/],
    [[{ first: 2, last: 1, hits: 1 }], /invalid recorded source bounds/],
  ] as const) {
    entry.coverage.statements = ranges;
    write(path, JSON.stringify(receipt));
    assert.match(run(root, "verify", base, receipts).text, message);
  }
});
