// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a sentence for every fault of the audit log, and for real ones on the live service

// @vitest-environment happy-dom

import { randomBytes } from "node:crypto";
import { readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { fetchStudioAuditStatus, loginStudioBrowserUser } from "./api/adminApi";
import { setStudioAuthToken } from "./api/http";
import { auditFaultText } from "./auditFaultText";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";

const PLATFORM = join(import.meta.dirname, "../../../src/sc_neurocore/studio/platform");

it("knows every fault that the service names itself, and names any other", async () => {
  const files = (await readdir(PLATFORM)).filter((name) => /^(?:policy_audit.*|audit_log_lock)\.py$/.test(name)).map((name) => join(PLATFORM, name));
  const sources = (await Promise.all(files.map((file) => readFile(file, "utf8")))).join("\n");
  const named = [...new Set([...sources.matchAll(/"(Audit[A-Z][A-Za-z]+)"/g)].map((match) => match[1] ?? ""))];
  // As many as there were when this was written; a pattern that finds none would pass everything.
  expect(named.length).toBeGreaterThanOrEqual(10);
  expect(named.filter((name) => auditFaultText(name).includes(name))).toEqual([]);
  expect(auditFaultText("PermissionError")).toBe("The service could not read or write its audit log (PermissionError).");
});

describe("the audit log of a running service", () => {
  const dom = window as unknown as Window, settings = dom.happyDOM.settings.fetch, original = settings.requestHeaders;
  const password = randomBytes(32).toString("base64url");
  let server: CandidateTestServer | undefined;

  beforeAll(async () => {
    server = await startCandidateTestServer(password, ["studio.admin"]);
    dom.happyDOM.setURL(server.origin);
    // The header a browser sends by itself with a page's own requests.
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
    setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
  }, 90_000);

  afterAll(async () => {
    setStudioAuthToken(null);
    settings.requestHeaders = original;
    await server?.stop();
  });

  it("is told to be changed, short of a record, or unreadable when it is", async () => {
    const path = join(server?.root ?? "", "audit.jsonl");
    /** What the page says of the log as it stands. */
    const said = async () => {
      const { last_error: fault } = await fetchStudioAuditStatus();
      return fault === null ? null : auditFaultText(fault);
    };
    // Each sign-in is a record of the log.
    for (let more = 0; more < 2; more += 1) await loginStudioBrowserUser("alice", password);
    expect(await said()).toBeNull();
    const sound = await readFile(path, "utf8"), lines = sound.trimEnd().split("\n");
    expect(lines.length).toBeGreaterThan(2);
    const changed: [string, string][] = [
      [[lines[0], (lines[1] ?? "").replace('"decision":"allow"', '"decision":"deny"'), ...lines.slice(2)].join("\n"),
        "A record of the audit log does not fit its own digest: it was changed or damaged after it was written."],
      [[lines[0], ...lines.slice(2)].join("\n"),
        "The records of the audit log do not follow one another: at least one was removed, added or moved."],
    ];
    for (const [log, sentence] of changed) {
      expect(`${log}\n`).not.toBe(sound);
      await writeFile(path, `${log}\n`);
      expect(await said()).toBe(sentence);
    }
  }, 60_000);
});
