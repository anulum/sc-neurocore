// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Administration, evidence and analysis jobs in the browser against a real service

import { createHash, randomBytes } from "node:crypto";
import { appendFile, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type Locator, type Page } from "@playwright/test";

import type { StudioAuditQuarantineArchiveResult, StudioEvidenceBundleResponse, StudioOperatorStatus } from "../src/api/types";
import { startCandidateTestServer, type CandidateTestServer } from "../src/candidateTestServer";
import { signIn } from "./signIn";

// The test uses disposable credentials and keeps authentication response bodies out of traces.
test.use({ trace: "off" });

const password = randomBytes(32).toString("base64url");
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;

test.beforeAll(async () => {
  // The service finds no tool for synthesis, so one of its views is closed.
  server = await startCandidateTestServer(password, ["studio.admin"], "empty");
  stopServer = server.stop;
});
test.afterAll(async () => { await stopServer?.(); });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => { window.localStorage.setItem("sc-studio-onboarding-dismissed", "true"); });
  await page.goto(`${server.origin}/studios/sc-neurocore/`);
  await signIn(page, "alice", password);
});

/**
 * A section of the administration view.
 *
 * @param page - The built workbench.
 * @param heading - The heading of the section.
 * @returns The section.
 */
const section = (page: Page, heading: string) => page.locator("section.admin-section")
  .filter({ has: page.getByRole("heading", { exact: true, name: heading }) });

/**
 * A figure of a section.
 *
 * @param part - The section.
 * @param label - The label of the figure.
 * @returns The value beside the label.
 */
const figure = (part: Locator, label: string) => part.locator(".admin-metrics > div")
  .filter({ has: part.page().getByText(label, { exact: true }) }).locator("strong");

/**
 * Press a button and read what the service answers.
 *
 * @param page - The built workbench.
 * @param name - The name of the button.
 * @param path - The path that the button asks.
 * @returns The answer of the service.
 */
async function press(page: Page, name: string, path: string): Promise<unknown> {
  const answered = page.waitForResponse((reply) => new URL(reply.url()).pathname === path);
  await page.getByRole("button", { name, exact: true }).click();
  const reply = await answered;
  expect(reply.ok(), await reply.text()).toBe(true);
  return await reply.json() as unknown;
}

/**
 * Ask the service for something as the person who is signed in.
 *
 * @param page - The built workbench.
 * @param path - The path.
 * @param body - What to send.
 * @returns The answer of the service.
 */
const ask = (page: Page, path: string, body: object) => page.evaluate(async ({ path: address, text }) => {
  const token = sessionStorage.getItem("sc-neurocore-studio-auth-token") ?? "";
  const answer = await fetch(address, {
    method: "POST", body: text, headers: { "content-type": "application/json", authorization: `Bearer ${token}` },
  });
  if (!answer.ok) throw new Error(await answer.text());
  return await answer.json() as unknown;
}, { path, text: JSON.stringify(body) });

/**
 * Save a file of a bundle and compare it with the digest that the service gave for it.
 *
 * @param page - The built workbench.
 * @param button - The name of the button before the path of the file.
 * @param bundle - The bundle.
 * @param path - The file.
 */
async function savedAsMade(page: Page, button: string, bundle: StudioEvidenceBundleResponse, path: string): Promise<void> {
  const saving = page.waitForEvent("download");
  await page.getByRole("button", { name: `${button} ${path}`, exact: true }).click();
  const bytes = await readFile(await (await saving).path());
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(bundle.artifacts.find((file) => file.relative_path === path)?.sha256);
}

const BUNDLE = "/api/studio/evidence/bundle";
const ARCHIVE = "/api/studio/audit/quarantine/archive";
/** Rows from before the log kept digests: the service cannot verify them. */
const oldRows = (count: number) => Array.from({ length: count }, (_, row) => `${JSON.stringify({
  action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "legacy row", request_id: `req-legacy-${String(row)}`,
  route: "/api/legacy", schema_version: "studio.audit.v1", timestamp_utc: "2026-06-20T00:00:00Z",
})}\n`).join("");

test("the menu names the tool that the service lacks, and its view stays closed", async ({ page }) => {
  const menu = page.locator("details.capability-strip");
  await menu.locator("summary").click();
  const row = menu.locator(".capability-menu-row").filter({ hasText: "Synthesis Dashboard" });
  await expect(row).toContainText("yosys: executable not found on PATH");
  await expect(row.getByRole("link", { name: "Synthesis Dashboard documentation (opens in a new tab)" })).toBeVisible();
  await expect(page.getByRole("tab", { name: "FPGA synthesis", exact: true })).toBeDisabled();
  await expect(page.getByRole("tab", { name: "f-I curve", exact: true })).toBeEnabled();
});

test("an analysis of the open view runs as a job from the toolbar", async ({ page }) => {
  const host = page.getByTestId("analysis-job-host");
  const selection = host.getByTestId("analysis-job-control-selection");
  await expect(selection).toContainText("f-I");
  await page.getByRole("tab", { name: "Sensitivity", exact: true }).click();
  await expect(selection).toContainText("sensitivity");
  await page.getByRole("tab", { name: "f-I curve", exact: true }).click();
  await expect(selection).toContainText("f-I");

  const submit = host.getByTestId("analysis-job-control-submit");
  await expect(submit).toBeEnabled();
  await submit.click();
  await expect(host.getByTestId("analysis-job-control-completed-summary")).toBeVisible();
  await expect(host.getByTestId("analysis-job-meta-type")).toHaveText("fi_curve");
  await expect(host.getByTestId("analysis-job-meta-status")).toHaveText("completed");
  await expect(submit).toBeEnabled();
});

// Before the case about archives, whose rows the log cannot verify.
test("the administration shows what the service says of itself, each part anew when it is asked for", async ({ page }) => {
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  const status = await press(page, "Refresh operator status", "/api/studio/operator/status") as StudioOperatorStatus;
  const operator = section(page, "Operator");
  await expect(figure(operator, "Profile")).toHaveText(status.deployment_profile);
  await expect(figure(operator, "Routes")).toHaveText("enforced");
  await expect(figure(operator, "Route inventory"))
    .toHaveText(`${String(status.route_policies.total_count)} total / ${String(status.route_policies.protected_count)} protected`);

  const audit = section(page, "Audit");
  await press(page, "Refresh audit status", "/api/studio/audit/status");
  await expect(figure(audit, "Health")).toHaveText("ready");
  await expect(figure(audit, "Events")).toHaveText("unknown");
  const refused = await page.request.post(`${server.origin}/api/studio/auth/login`, {
    headers: { "Sec-Fetch-Site": "none" }, data: { username: "bob", password: "wrong" },
  });
  expect(refused.status()).toBe(401);
  await press(page, "Export audit events", "/api/studio/audit/export");
  await expect(figure(audit, "Auth denied")).toHaveText("1");
  await expect(audit.locator(".admin-audit-row").filter({ hasText: "invalid_browser_login" })).toHaveText("denystudio.auth.loginanonymous - invalid_browser_login");
  await appendFile(join(server.root, "audit.jsonl"), oldRows(1));
  await press(page, "Refresh audit status", "/api/studio/audit/status");
  await expect(figure(audit, "Health")).toHaveText("unhealthy");
  await expect(audit.getByRole("alert")).toHaveText("The audit log holds records without a digest, so nobody can tell whether they were changed.");

  const jobs = section(page, "Jobs");
  await press(page, "Refresh job status", "/api/studio/jobs/status");
  const completed = Number(await figure(jobs, "Completed").textContent());
  await ask(page, "/api/compile", { equations: ["dv/dt = -v"], init: { v: 1 } });
  await press(page, "Refresh job status", "/api/studio/jobs/status");
  await expect(figure(jobs, "Completed")).toHaveText(String(completed + 1));
});

test("a bundle holds what the form gave, and its files are saved as the service made them", async ({ page }) => {
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  const simulation = await ask(page, "/api/simulate", { equations: ["dv/dt = -v"], init: { v: 1 }, duration: 5 });
  await ask(page, "/api/compile", { equations: ["dv/dt = -v"], init: { v: 1 } });
  const { jobs } = await press(page, "Refresh job status", "/api/studio/jobs") as { jobs: { job_id: string; kind: string }[] };
  const compiler = jobs.find(({ kind }) => kind === "compiler");
  if (compiler === undefined) throw new Error("The service recorded no job of the compiler.");
  await page.getByRole("button", { name: `Add ${compiler.job_id} to evidence bundle`, exact: true }).click();
  await expect(page.getByRole("textbox", { name: "Evidence job IDs", exact: true })).toHaveValue(compiler.job_id);
  await page.getByRole("textbox", { name: "Evidence simulation JSON", exact: true }).fill(JSON.stringify(simulation));

  const bundle = await press(page, "Create evidence bundle", BUNDLE) as StudioEvidenceBundleResponse;
  const evidence = section(page, "Evidence");
  await expect(figure(evidence, "Bundle")).toHaveText(bundle.bundle_id);
  await expect(figure(evidence, "Sources")).toHaveText("1 - compiler:1");
  await expect(evidence.locator(".admin-manifest-row").filter({ hasText: "simulation_result" })).toContainText("evidence/simulations/000.json");
  await expect(evidence.locator(".admin-artifact-row")).toHaveCount(bundle.artifacts.length);
  for (const { relative_path: path, sha256 } of bundle.artifacts) {
    await expect(evidence.locator(".admin-artifact-row").filter({ has: page.getByText(path, { exact: true }) })).toContainText(`sha ${sha256.slice(0, 12)}`);
  }
  await savedAsMade(page, "Download evidence artefact", bundle, "evidence/simulations/000.json");
});

test("the evidence of a project stands apart from a bundle of the administration", async ({ page }) => {
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  const general = await press(page, "Create evidence bundle", BUNDLE) as StudioEvidenceBundleResponse;
  await expect(figure(section(page, "Evidence"), "Bundle")).toHaveText(general.bundle_id);

  await page.getByLabel("Save project", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save project", exact: true });
  await dialog.getByLabel("Project name").fill("saved-network");
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  const project = page.getByRole("group", { name: "Project evidence", exact: true });
  await expect(project).toContainText("project_workspace");
  await expect(project).toContainText("saved-network");
  await expect(project.getByRole("button")).toHaveCount(1);

  const own = await press(page, "Export saved-network project evidence bundle", BUNDLE) as StudioEvidenceBundleResponse;
  expect(own.bundle_id).not.toBe(general.bundle_id);
  await expect(project).toContainText(own.bundle_id);
  await expect(project.getByRole("button", { name: /^Download project evidence artefact / })).toHaveCount(own.artifacts.length);
  await savedAsMade(page, "Download project evidence artefact", own, "evidence/project.json");
});

test("an archive of the audit log is made, checked, restored and purged as reviewed", async ({ page }) => {
  await appendFile(join(server.root, "audit.jsonl"), oldRows(3));
  await page.getByRole("tab", { name: "Admin", exact: true }).click();
  const archives = section(page, "Audit archive");
  await archives.getByRole("spinbutton", { name: "Audit archive limit", exact: true }).fill("2");
  const older = await press(page, "Create audit quarantine archive", ARCHIVE) as StudioAuditQuarantineArchiveResult;
  await expect(figure(archives, "Latest archive")).toHaveText(older.archive_id);
  const newer = await press(page, "Create audit quarantine archive", ARCHIVE) as StudioAuditQuarantineArchiveResult;
  await expect(figure(archives, "Latest archive")).toHaveText(newer.archive_id);
  await expect(figure(archives, "Archived rows")).toHaveText("2");

  const jobs = join(server.root, "jobs");
  const files = (await readdir(jobs, { recursive: true })).filter((file) => file.includes(newer.job_id));
  for (const [field, name] of [["Audit archive JSON", "archive.json"], ["Audit archive manifest JSON", "manifest.json"]] as const) {
    const file = files.find((entry) => entry.endsWith(join("audit-quarantine", name)));
    if (file === undefined) throw new Error(`The service wrote no ${name}.`);
    await archives.getByRole("textbox", { name: field, exact: true }).fill(await readFile(join(jobs, file), "utf-8"));
  }
  await press(page, "Validate audit archive restore payload", `${ARCHIVE}/validate`);
  await expect(figure(archives, "Validation")).toHaveText("valid");
  await press(page, "Materialize audit archive restore", `${ARCHIVE}/restore`);
  await expect(figure(archives, "Restore archive")).toHaveText(newer.archive_id);
  await expect(figure(archives, "Restore rows")).toHaveText("2");

  await archives.getByRole("spinbutton", { name: "Audit archive retain latest", exact: true }).fill("1");
  await press(page, "Review audit archive retention", `${ARCHIVE}/retention`);
  await expect(archives.locator(".admin-audit-row").filter({ hasText: newer.archive_id })).toContainText("retain");
  await expect(archives.locator(".admin-audit-row").filter({ hasText: older.archive_id })).toContainText("prune_candidate");
  await press(page, "Purge audit archive prune candidates", `${ARCHIVE}/purge`);
  await expect(figure(archives, "Last purge")).toHaveText("1 purged / 1 retained");
  await expect(archives.locator(".admin-audit-row").filter({ hasText: older.archive_id })).toHaveCount(0);
});
