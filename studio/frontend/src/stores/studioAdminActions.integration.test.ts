// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio administration against the live service's audit log, archives, jobs and accounts

// @vitest-environment happy-dom

import { createHash, randomUUID } from "node:crypto";
import { appendFile, readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { setStudioAuthToken } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
let started: CandidateTestServer | undefined;
/** Every request as it leaves: method, path with its query, and the body it sends. */
const requests: { call: string; body: unknown }[] = [];
const calls = () => requests.map((request) => request.call);
/** Requests made together leave in no promised order. */
const sorted = (list: readonly string[]) => [...list].sort();
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";
/** The page cannot reach the service any more once it has the answer to this request. */
let lostAfter = "";

const STATUS = "GET /api/studio/operator/status", JOBS = "GET /api/studio/jobs", EXPORT = "GET /api/studio/audit/export?limit=100";
const ACCOUNTS = "GET /api/studio/identity/service-accounts", USERS = "GET /api/studio/identity/browser-users";

/**
 * The live service.
 *
 * @returns It.
 */
function server(): CandidateTestServer {
  if (started === undefined) throw new Error("The service did not start.");
  return started;
}

beforeAll(async () => {
  started = await startCandidateTestServer(password, ["studio.admin"]);
  const stopped = await startCandidateTestServer();
  stoppedOrigin = stopped.origin;
  await stopped.stop();
  // A row from before the log kept hashes: the service cannot verify it, so it counts as quarantined.
  const log = join(started.root, "audit.jsonl");
  const later = await readFile(log, "utf-8").catch(() => "");
  await writeFile(log, `${JSON.stringify({
    action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "authorized",
    request_id: "req-legacy", route: "/api/legacy", schema_version: "studio.audit.v1",
    timestamp_utc: "2026-06-20T00:00:00Z",
  })}\n`);
  await appendFile(log, later);
  // A machine's account, which only an operator's file can add.
  const file = join(started.root, "identity.json");
  const identities = JSON.parse(await readFile(file, "utf-8")) as { service_accounts: unknown[] };
  identities.service_accounts.push({
    active: true, expires_at_utc: null, principal_id: "svc-1", roles: ["studio.viewer"],
    token_sha256: createHash("sha256").update(randomUUID()).digest("hex"),
  });
  await writeFile(file, JSON.stringify(identities));
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const { pathname, search } = new URL(request.url);
      const text = request.method === "GET" ? "" : await request.clone().text();
      requests.push({ call: `${request.method} ${pathname}${search}`, body: text === "" ? null : JSON.parse(text) as unknown });
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      const { pathname } = new URL(request.url);
      if (pathname === lostAfter) dom.happyDOM.setURL(stoppedOrigin);
      if (held?.path !== pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
});

/** Signing in reads the operator's view as well; leave the session alone, so that a case shows what its own action read. */
const signedInOnly = () => { useStudioStore.setState({ ...initial, authSession: get().authSession }, true); };

beforeEach(async () => {
  dom.happyDOM.setURL(server().origin);
  await get().loginBrowserUser("alice", password);
  expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "alice" });
  signedInOnly();
  requests.length = 0;
});

afterEach(() => {
  held = null;
  lostAfter = "";
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await started?.stop();
});

/**
 * Archive the quarantine and read back the archive the service stored.
 *
 * @returns The archive, its manifest and its job.
 */
async function archiveQuarantine() {
  await get().createAuditQuarantineArchive(5);
  const { auditArchive, auditError } = get();
  if (auditArchive === null) throw new Error(`No archive: ${String(auditError)}`);
  const jobs = join(server().root, "jobs");
  const stored = (await readdir(jobs, { recursive: true }))
    .find((entry) => entry.includes(auditArchive.job_id) && entry.endsWith("evidence/audit-quarantine/archive.json"));
  if (stored === undefined) throw new Error("The service stored no archive.");
  const archive = JSON.parse(await readFile(join(jobs, stored), "utf-8")) as Record<string, unknown>;
  return { archive, manifest: auditArchive.manifest, jobId: auditArchive.job_id };
}

/** The records the store holds, by job. */
const jobIds = () => get().jobRecords.map((record) => record.job_id);

describe("audit", () => {
  it("shows the audit status, which names the row the service cannot verify", async () => {
    await get().loadAuditStatus();
    expect(calls()).toStrictEqual(["GET /api/studio/audit/status"]);
    expect(get().auditStatus).toMatchObject({ configured: true, healthy: false, sink_type: "jsonl" });
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("reads the last hundred audit records for an export", async () => {
    await get().loadAuditExport();
    expect(calls()).toStrictEqual([EXPORT]);
    expect(get().auditExport?.events.map((event) => event.principal_id)).toContain("alice");
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("archives the quarantine and refreshes the operator status, the jobs and the export", async () => {
    const { jobId } = await archiveQuarantine();
    expect(requests[0]).toStrictEqual({ call: "POST /api/studio/audit/quarantine/archive", body: { limit: 5 } });
    expect(sorted(calls().slice(1))).toStrictEqual(sorted([STATUS, JOBS, EXPORT]));
    expect(jobIds()).toContain(jobId);
    expect(get().operatorStatus).not.toBeNull();
    expect(get().auditExport?.events.length).toBeGreaterThan(0);
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("reads the retention plan for the archives to keep", async () => {
    await get().loadAuditQuarantineArchiveRetention(3);
    expect(calls()).toStrictEqual(["GET /api/studio/audit/quarantine/archive/retention?retain_latest=3"]);
    expect(get().auditArchiveRetention).toMatchObject({ retain_latest: 3 });
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("validates an archive against its manifest, and finds one that was changed", async () => {
    const { archive, manifest } = await archiveQuarantine();
    await get().validateAuditQuarantineArchive(archive, manifest);
    expect(requests.at(-1)).toStrictEqual({ call: "POST /api/studio/audit/quarantine/archive/validate", body: { archive, manifest } });
    expect(get().auditArchiveValidation).toMatchObject({ valid: true, errors: [] });
    await get().validateAuditQuarantineArchive({ ...archive, archive_id: "another" }, manifest);
    expect(get().auditArchiveValidation?.valid).toBe(false);
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("restores an archive and refreshes the operator status and the jobs", async () => {
    const { archive, manifest } = await archiveQuarantine();
    useStudioStore.setState({ operatorStatus: null, jobRecords: [] });
    requests.length = 0;
    await get().restoreAuditQuarantineArchive(archive, manifest);
    expect(requests[0]).toStrictEqual({ call: "POST /api/studio/audit/quarantine/archive/restore", body: { archive, manifest } });
    expect(sorted(calls().slice(1))).toStrictEqual(sorted([STATUS, JOBS]));
    expect(get().auditArchiveRestore?.archive_id).toBe(archive.archive_id);
    expect(jobIds()).toContain(get().auditArchiveRestore?.job_id);
    expect(get().operatorStatus).not.toBeNull();
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("restores nothing from an archive that was changed, and says the service's reason in words", async () => {
    const { archive, manifest } = await archiveQuarantine();
    const changed = { ...archive, archive_id: "another" };
    await get().validateAuditQuarantineArchive(changed, manifest);
    expect(get().auditArchiveValidation?.errors).toStrictEqual(["manifest_archive_id_mismatch"]);
    await get().restoreAuditQuarantineArchive(changed, manifest);
    expect(get().auditError).toBe("The manifest belongs to another archive.");
    expect(get()).toMatchObject({ auditLoading: false, auditArchiveRestore: null });
  });

  it("purges by the retention plan and reads the plan again", async () => {
    const { jobId: older } = await archiveQuarantine();
    const { jobId: newest } = await archiveQuarantine();
    await get().loadAuditQuarantineArchiveRetention(1);
    const reviewed = (get().auditArchiveRetention?.entries ?? []).filter((entry) => entry.disposition === "prune_candidate").map((entry) => entry.job_id);
    requests.length = 0;
    await get().purgeAuditQuarantineArchiveRetention(1, reviewed);
    expect(requests[0]).toStrictEqual({ call: "POST /api/studio/audit/quarantine/archive/purge", body: { retain_latest: 1, reviewed_job_ids: reviewed } });
    expect(sorted(calls().slice(1)))
      .toStrictEqual(sorted([STATUS, JOBS, "GET /api/studio/audit/quarantine/archive/retention?retain_latest=1"]));
    expect(get().auditArchivePurge?.purged_entries.map((entry) => entry.job_id)).toContain(older);
    expect(get().auditArchiveRetention).toMatchObject({ archive_count: 1, retain_latest: 1, prune_candidate_count: 0 });
    expect(jobIds()).toContain(newest);
    expect(jobIds()).not.toContain(older);
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });
});

describe("an archive operation that has finished when the service cannot be reached any more", () => {
  const PATH = "/api/studio/audit/quarantine/archive";
  const unread = /, but the page could not read the new state of the service: \S/;

  it("shows the archive that was made", async () => {
    lostAfter = PATH;
    const { jobId } = await archiveQuarantine();
    expect(get().auditError).toMatch(/^The archive was made, /);
    expect(get().auditError).toMatch(unread);
    expect(get()).toMatchObject({ auditLoading: false, auditExport: null, operatorStatus: null, jobRecords: [] });
    dom.happyDOM.setURL(server().origin);
    await get().loadJobStatus();
    expect(jobIds()).toContain(jobId);
  });

  it("shows what was restored, and no longer the verdict from before", async () => {
    const { archive, manifest } = await archiveQuarantine();
    await get().validateAuditQuarantineArchive(archive, manifest);
    const before = jobIds();
    lostAfter = `${PATH}/restore`;
    await get().restoreAuditQuarantineArchive(archive, manifest);
    expect(get().auditArchiveRestore?.archive_id).toBe(archive.archive_id);
    expect(get().auditError).toMatch(/^The archive was restored, /);
    expect(get().auditError).toMatch(unread);
    expect(get()).toMatchObject({ auditLoading: false, auditArchiveValidation: null });
    expect(jobIds()).toStrictEqual(before);
  });

  it("shows what was purged, and no plan, because the one from before is not true any more", async () => {
    const { jobId: older } = await archiveQuarantine();
    await archiveQuarantine();
    await get().loadAuditQuarantineArchiveRetention(1);
    const reviewed = (get().auditArchiveRetention?.entries ?? []).filter((entry) => entry.disposition === "prune_candidate").map((entry) => entry.job_id);
    lostAfter = `${PATH}/purge`;
    await get().purgeAuditQuarantineArchiveRetention(1, reviewed);
    expect(get().auditArchivePurge?.purged_entries.map((entry) => entry.job_id)).toContain(older);
    expect(get().auditError).toMatch(/^The purge has finished, /);
    expect(get().auditError).toMatch(unread);
    expect(get()).toMatchObject({ auditLoading: false, auditArchiveRetention: null });
    dom.happyDOM.setURL(server().origin);
    await get().loadAuditQuarantineArchiveRetention(1);
    expect(get().auditArchiveRetention).toMatchObject({ archive_count: 1, prune_candidate_count: 0 });
  });
});

describe("jobs, identities and the operator", () => {
  it("shows the job status with the job list", async () => {
    const { jobId } = await archiveQuarantine();
    useStudioStore.setState({ jobStatus: null, jobRecords: [] });
    requests.length = 0;
    await get().loadJobStatus();
    expect(sorted(calls())).toStrictEqual(sorted([JOBS, "GET /api/studio/jobs/status"]));
    expect(get().jobStatus).not.toBeNull();
    expect(jobIds()).toContain(jobId);
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("lists the service accounts and the browser users", async () => {
    await get().loadIdentityServiceAccounts();
    expect(sorted(calls())).toStrictEqual(sorted([ACCOUNTS, USERS]));
    expect(get().identityServiceAccounts).toMatchObject([{ principal_id: "svc-1", roles: ["studio.viewer"] }]);
    expect(get().identityBrowserUsers.map((user) => user.username)).toEqual(expect.arrayContaining(["alice", "bob"]));
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("shows the operator status with the job list", async () => {
    const { jobId } = await archiveQuarantine();
    useStudioStore.setState({ operatorStatus: null, jobRecords: [] });
    requests.length = 0;
    await get().loadOperatorStatus();
    expect(sorted(calls())).toStrictEqual(sorted([STATUS, JOBS]));
    expect(get().operatorStatus).not.toBeNull();
    expect(jobIds()).toContain(jobId);
    expect(get()).toMatchObject({ auditLoading: false, auditError: null });
  });

  it("changes an account in each way it can, and refreshes both lists and the audit export every time", async () => {
    const refreshed = sorted([ACCOUNTS, USERS, EXPORT]);
    const user = (username: string) => get().identityBrowserUsers.find((entry) => entry.username === username);
    const first = randomUUID(), second = randomUUID();

    await get().createIdentityBrowserUser({
      active: true, expires_at_utc: null, password: first, principal_id: "ada", roles: ["studio.viewer"], username: "ada",
    });
    expect(get().auditError).toBeNull();
    expect(calls()[0]).toBe("POST /api/studio/identity/browser-users");
    expect(sorted(calls().slice(1))).toStrictEqual(refreshed);
    expect(user("ada")).toMatchObject({ active: true, roles: ["studio.viewer"] });
    expect(get().auditExport?.events.length).toBeGreaterThan(0);

    requests.length = 0;
    await get().updateIdentityBrowserUser("ada", { active: true, expires_at_utc: null, roles: ["studio.operator"] });
    expect(get().auditError).toBeNull();
    expect(calls()[0]).toBe("PATCH /api/studio/identity/browser-users/ada");
    expect(sorted(calls().slice(1))).toStrictEqual(refreshed);
    expect(user("ada")).toMatchObject({ roles: ["studio.operator"] });

    requests.length = 0;
    await get().updateIdentityServiceAccount("svc-1", { active: false, expires_at_utc: null, roles: ["studio.viewer"] });
    expect(get().auditError).toBeNull();
    expect(calls()[0]).toBe("PATCH /api/studio/identity/service-accounts/svc-1");
    expect(sorted(calls().slice(1))).toStrictEqual(refreshed);
    expect(get().identityServiceAccounts).toMatchObject([{ principal_id: "svc-1", active: false }]);

    requests.length = 0;
    await get().rotateIdentityBrowserUserPassword("ada", second);
    expect(get().auditError).toBeNull();
    expect(requests[0]?.body).toStrictEqual({ password: second });
    expect(sorted(calls().slice(1))).toStrictEqual(refreshed);
    expect(get().auditLoading).toBe(false);

    // The service holds the new password, and the old one no longer opens a session.
    await get().loginBrowserUser("ada", first);
    expect(get().authSession?.authenticated).toBe(false);
    await get().loginBrowserUser("ada", second);
    expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "ada" });
  });

  it("tells whether an account was changed: made, refused, made but no longer to be read, or too late for who asked", async () => {
    const own = { active: true, expires_at_utc: null, roles: ["studio.admin"] };
    const next = randomUUID();
    await get().createIdentityBrowserUser({ ...own, password: next, principal_id: "eve", username: "eve" });
    expect(await get().updateIdentityBrowserUser("eve", { ...own, roles: [] })).toBe(false);
    expect(get()).toMatchObject({ auditError: expect.stringMatching(/\S/) as string, auditLoading: false });
    expect(await get().rotateIdentityBrowserUserPassword("eve", "short")).toBe(false);
    expect(await get().createIdentityBrowserUser({ ...own, password: next, principal_id: "eve", username: "eve" })).toBe(false);
    expect(await get().updateIdentityServiceAccount("nobody", own)).toBe(false);
    expect(await get().updateIdentityBrowserUser("eve", own)).toBe(true);
    expect(get().auditError).toBeNull();

    // A person's own new password ends their sessions, so the page may not read the accounts any more.
    await get().loginBrowserUser("eve", next);
    expect(await get().rotateIdentityBrowserUserPassword("eve", randomUUID())).toBe(true);
    expect(get().auditError).toMatch(/^The change was made, but the accounts could not be read again: \S/);
    expect(get().auditLoading).toBe(false);

    await get().loginBrowserUser("alice", password);
    let release: () => void = () => undefined;
    held = { path: "/api/studio/identity/browser-users/eve", until: new Promise((resolve) => { release = resolve; }) };
    const late = get().updateIdentityBrowserUser("eve", { ...own, active: false });
    await expect.poll(() => held, { interval: 20 }).toBeNull();
    await get().logoutBrowserUser();
    release();
    expect(await late).toBe(false);
  });

  it("drops an answer that arrives after the operator has signed out", async () => {
    let release: () => void = () => undefined;
    held = { path: "/api/studio/audit/export", until: new Promise((resolve) => { release = resolve; }) };
    const reading = get().loadAuditExport();
    await expect.poll(() => held, { interval: 20 }).toBeNull();
    await get().logoutBrowserUser();
    release();
    await reading;
    expect(get()).toMatchObject({ auditExport: null, auditLoading: false });
  });
});

it("gives the reason when the audit status cannot be read, which every reader may see", async () => {
  const gone = await startCandidateTestServer();
  await gone.stop();
  dom.happyDOM.setURL(gone.origin);
  await get().loadAuditStatus();
  expect(get().auditError).toMatch(/\S/);
  expect(get().auditError).not.toBe("Audit status check failed");
  expect(get()).toMatchObject({ auditStatus: null, auditLoading: false });
});

it("asks for no compile bundle before anything was compiled", async () => {
  await get().exportCompileEvidenceBundle();
  expect(calls()).toStrictEqual([]);
});

describe("a reader without the right to administer", () => {
  it.each([
    ["loadAuditExport", () => get().loadAuditExport()],
    ["createAuditQuarantineArchive", () => get().createAuditQuarantineArchive(1)],
    ["loadAuditQuarantineArchiveRetention", () => get().loadAuditQuarantineArchiveRetention(1)],
    ["validateAuditQuarantineArchive", () => get().validateAuditQuarantineArchive({}, null)],
    ["restoreAuditQuarantineArchive", () => get().restoreAuditQuarantineArchive({}, null)],
    ["purgeAuditQuarantineArchiveRetention", () => get().purgeAuditQuarantineArchiveRetention(1, ["sj_0000000000000000"])],
    ["loadJobStatus", () => get().loadJobStatus()],
    ["loadIdentityServiceAccounts", () => get().loadIdentityServiceAccounts()],
    ["createIdentityBrowserUser", () => get().createIdentityBrowserUser({
      active: true, expires_at_utc: null, password: randomUUID(), principal_id: "eve", roles: ["studio.admin"], username: "eve",
    })],
    ["updateIdentityServiceAccount", () => get().updateIdentityServiceAccount("svc-1", { active: true, expires_at_utc: null, roles: ["studio.admin"] })],
    ["updateIdentityBrowserUser", () => get().updateIdentityBrowserUser("bob", { active: true, expires_at_utc: null, roles: ["studio.admin"] })],
    ["rotateIdentityBrowserUserPassword", () => get().rotateIdentityBrowserUserPassword("alice", randomUUID())],
    ["loadOperatorStatus", () => get().loadOperatorStatus()],
  ] as const)("is told why %s was refused", async (_, act) => {
    await get().loginBrowserUser("bob", password);
    expect(get().authSession).toMatchObject({ authenticated: true, principal_id: "bob" });
    signedInOnly();
    await act();
    expect(get().auditError).toBe("Only an administrator of this service may do this.");
    expect(get()).toMatchObject({
      auditLoading: false, auditStatus: null, auditExport: null, auditArchive: null, auditArchiveRetention: null,
      auditArchiveValidation: null, auditArchiveRestore: null, auditArchivePurge: null, jobStatus: null,
      operatorStatus: null, identityServiceAccounts: [], identityBrowserUsers: [],
    });
  });
});
