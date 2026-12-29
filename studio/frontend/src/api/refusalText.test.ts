// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a sentence for every code that the service refuses the page with

import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";

import { expect, it } from "vitest";

import { refusalText, tryAgainText } from "./refusalText";

const STUDIO = join(import.meta.dirname, "../../../../src/sc_neurocore/studio");
/** What only programs are answered with: the page never asks for it, or a browser never sends it. */
const FOR_PROGRAMS = [
  "hosted_job_admission_refused", "hosted_local_profile_unavailable", "invalid_content_length", "invalid_hosted_job_request",
  "invalid_purge_page", "job_cancellation_refused", "json_content_type_required", "unclassified_route",
];

/** The codes that the service's own sources refuse a request with. */
async function codes(): Promise<string[]> {
  const api = join(STUDIO, "api");
  const files = (await readdir(api)).filter((name) => name.endsWith(".py")).map((name) => join(api, name));
  const answers = (await Promise.all(files.map((file) => readFile(file, "utf8")))).join("\n");
  const rights = await readFile(join(STUDIO, "platform/policy_gateway.py"), "utf8");
  // The weights of a run are refused with the code that this module returns.
  const weights = await readFile(join(STUDIO, "_training_attach.py"), "utf8");
  const found = [
    ...answers.matchAll(/HTTPException\(\s*(?:status_code=)?\d{3},\s*(?:detail=)?"([a-z0-9]+(?:_[a-z0-9]+)+)"/g),
    ...answers.matchAll(/"detail": "([a-z0-9]+(?:_[a-z0-9]+)+)"/g),
    ...answers.matchAll(/AnalysisJobValidationError\("([a-z_]+)"\)/g),
    ...rights.matchAll(/"(missing_[a-z_]+)"/g),
    ...weights.matchAll(/\{"error": "([a-z_]+)"\}/g),
  ];
  return [...new Set(found.map((match) => match[1] ?? ""))].sort();
}

it("knows what every code of the service means that the page can be answered with", async () => {
  const known = await codes();
  // As many as there were when this was written; a pattern that finds none would pass everything.
  expect(known.length).toBeGreaterThan(45);
  expect(known).toEqual(expect.arrayContaining(["missing_principal", "missing_admin_role", "graph_job_not_found", "request_origin_refused", "browser_session_capacity"]));
  expect(known.filter((code) => refusalText(code) === code)).toEqual(FOR_PROGRAMS);
  const sentences = known.filter((code) => !FOR_PROGRAMS.includes(code)).map(refusalText);
  expect(sentences.filter((sentence) => !/^[A-Z].*[a-z]\.$/.test(sentence))).toEqual([]);
});

it("knows what every fault means that the service finds in an archive or its manifest", async () => {
  const source = await readFile(join(STUDIO, "platform/audit_quarantine_archive.py"), "utf8");
  const found = [...source.matchAll(/(?:errors\.append|raise ValueError)\("((?:archive|export|manifest)_[a-z_]+)"\)|"((?:archive|export|manifest)_not_json)"/g)]
    .map((match) => match[1] ?? match[2] ?? "");
  const faults = [...new Set(found)].sort();
  expect(faults.length).toBeGreaterThan(20);
  // These two end a request with a failure and never stand in the list of an archive's faults.
  expect(faults.filter((fault) => refusalText(fault) === fault)).toEqual(["archive_restore_validation_failed", "archive_retention_retain_latest_invalid"]);
  const sentences = faults.map(refusalText).filter((sentence) => sentence.includes(" "));
  expect(sentences.filter((sentence) => !/^[A-Z].*[a-z]\.$/.test(sentence))).toEqual([]);
  expect(new Set(sentences).size).toBe(sentences.length);
});

it("leaves a sentence of the service and a word it does not know as they are", () => {
  for (const said of ["Invalid input", "unsupported protocol", "some_later_code", "constructor", ""]) expect(refusalText(said)).toBe(said);
});

it("rounds short waits up to the next second or minute", () => {
  expect([0.2, 1, 1.5, 119, 119.5, 120, 121, 899.2, 900].map(tryAgainText)).toEqual([
    "Try again in 1 second.", "Try again in 1 second.", "Try again in 2 seconds.", "Try again in 119 seconds.", "Try again in 120 seconds.",
    "Try again in 2 minutes.", "Try again in 3 minutes.", "Try again in 15 minutes.", "Try again in 15 minutes.",
  ]);
});

it("gives hours and the remaining minutes without asking anyone to return early", () => {
  expect([3540, 3541, 3600, 3601, 7199, 7320, 43200].map(tryAgainText)).toEqual([
    "Try again in 59 minutes.", "Try again in 1 hour.", "Try again in 1 hour.",
    "Try again in 1 hour and 1 minute.", "Try again in 2 hours.",
    "Try again in 2 hours and 2 minutes.", "Try again in 12 hours.",
  ]);
});
