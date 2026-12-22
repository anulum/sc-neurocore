// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the administration panel on the running service

// @vitest-environment happy-dom

import { createHash, randomUUID } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { setStudioAuthToken } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import AdminPanel from "./AdminPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
let server: CandidateTestServer;
/** Every request as it leaves: its method and path, and the body it sends. */
const requests: { call: string; body: unknown }[] = [];
let root: Root;
let host: HTMLDivElement;

/** What these cases read of an account in the service's own file. */
interface IdentityOnDisk { principal_id: string; roles: string[]; active: boolean; expires_at_utc: string | null }

beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  dom.happyDOM.setURL(server.origin);
  // A row from before the log kept hashes: the service cannot verify it, so it counts as quarantined.
  const log = join(server.root, "audit.jsonl");
  const later = await readFile(log, "utf-8").catch(() => "");
  await writeFile(log, `${JSON.stringify({
    action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "authorized",
    request_id: "req-legacy", route: "/api/legacy", schema_version: "studio.audit.v1",
    timestamp_utc: "2026-06-20T00:00:00Z",
  })}\n${later}`);
  // Two machines' accounts, which only an operator's file can add, and a user; one of each ends on a day.
  const file = join(server.root, "identity.json");
  const identities = JSON.parse(await readFile(file, "utf-8")) as { service_accounts: unknown[]; browser_users: Record<string, unknown>[] };
  const lasting = { active: true, expires_at_utc: LAST_DAY, roles: ["studio.viewer"] };
  for (const [principal_id, expires_at_utc] of [["svc-1", LAST_DAY], ["svc-2", null]] as const) {
    identities.service_accounts.push({ ...lasting, principal_id, expires_at_utc, token_sha256: createHash("sha256").update(randomUUID()).digest("hex") });
  }
  identities.browser_users.push({ ...identities.browser_users.find((user) => user.username === "bob"), ...lasting, principal_id: "visitor", username: "visitor" });
  await writeFile(file, JSON.stringify(identities));
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const text = request.method === "GET" ? "" : await request.clone().text();
      requests.push({ call: `${request.method} ${new URL(request.url).pathname}`, body: text === "" ? null : JSON.parse(text) as unknown });
    },
  };
}, 90_000);

beforeEach(async () => {
  dom.happyDOM.setURL(server.origin);
  await get().loginBrowserUser("alice", password);
  // Signing in reads the operator's view as well; leave the session alone, so that a case shows what its own action read.
  useStudioStore.setState({ ...initial, authSession: get().authSession }, true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<AdminPanel />);
  await shows(() => host.querySelector(".admin-panel") !== null);
  requests.length = 0;
}, 60_000);

afterEach(() => {
  root.unmount();
  document.body.replaceChildren();
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server.stop();
});

/**
 * Wait until the page shows something.
 *
 * @param seen - Whether it does.
 */
const shows = async (seen: () => boolean) => { await expect.poll(seen, { timeout: 60_000, interval: 20 }).toBe(true); };

/**
 * A field by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The field.
 */
function field(name: string): HTMLInputElement | HTMLTextAreaElement {
  const found = host.querySelector(`[aria-label="${name}"]`);
  if (!(found instanceof HTMLInputElement || found instanceof HTMLTextAreaElement)) throw new Error(`No field is named ${name}.`);
  return found;
}

/**
 * Type into a field, as React hears it.
 *
 * @param name - The field's aria-label.
 * @param text - What to type.
 */
function type(name: string, text: string): void {
  const target = field(name);
  const prototype = target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(target, text);
  target.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * A button by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The button.
 */
function button(name: string): HTMLButtonElement {
  const found = host.querySelector(`button[aria-label="${name}"]`);
  if (!(found instanceof HTMLButtonElement)) throw new Error(`No button is named ${name}.`);
  return found;
}

/** Every warning on the panel, in its order. */
const warnings = () => [...host.querySelectorAll(".admin-warning")].map((warning) => warning.textContent);
/** Wait until the panel's own request is over: its controls are locked while one is on its way. */
const settled = () => shows(() => !button("Refresh audit status").disabled && !get().auditLoading);
/** The requests that change something. */
const changes = () => requests.filter((request) => !request.call.startsWith("GET "));
/** The day on which the two temporary accounts end. */
const LAST_DAY = "2099-06-30T00:00:00Z";

/**
 * An account as the service has it on disk.
 *
 * @param principal - Its principal.
 * @returns The account.
 */
async function stored(principal: string): Promise<IdentityOnDisk> {
  const { service_accounts, browser_users } = JSON.parse(await readFile(join(server.root, "identity.json"), "utf-8")) as Record<string, IdentityOnDisk[]>;
  const found = [...(service_accounts ?? []), ...(browser_users ?? [])].find((account) => account.principal_id === principal);
  if (found === undefined) throw new Error(`The service has no account ${principal}.`);
  return found;
}

describe("an account that ends on a day", () => {
  it.each([
    ["a machine's account", "svc-1", "svc-1 roles", "Save svc-1 identity"],
    ["a user", "visitor", "visitor browser roles", "Save visitor browser user"],
  ])("still ends on it after its roles were changed: %s", async (_kind, principal, roles, save) => {
    button("Refresh identity accounts").click();
    await shows(() => host.querySelector(`[aria-label="${roles}"]`) !== null);
    await settled();
    expect(await stored(principal)).toMatchObject({ roles: ["studio.viewer"], expires_at_utc: LAST_DAY });
    type(roles, "studio.viewer, studio.operator");
    button(save).click();
    await shows(() => changes().length === 1 && !get().auditLoading);
    expect(warnings()).toEqual([]);
    expect(await stored(principal)).toMatchObject({ roles: ["studio.operator", "studio.viewer"], expires_at_utc: LAST_DAY });
    // The page shows the day, and an account without one as one that never ends.
    const ends = Object.fromEntries([...host.querySelectorAll("form.admin-identity-row")].map((row): [string, string] => [
      row.querySelector("strong")?.textContent ?? "", row.querySelector("small")?.textContent ?? "",
    ]));
    expect(ends).toMatchObject({ "svc-1": LAST_DAY, "svc-2": "never", visitor: `visitor - ${LAST_DAY}`, bob: "bob - never" });
  }, 90_000);
});
