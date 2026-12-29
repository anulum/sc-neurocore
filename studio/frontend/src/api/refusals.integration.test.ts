// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what a person reads when the live service refuses a request with a code

// @vitest-environment happy-dom

import { randomBytes } from "node:crypto";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { fetchStudioOperatorStatus, loginStudioBrowserUser, logoutStudioBrowserUser } from "./adminApi";
import { StudioRequestError, setStudioAuthToken } from "./http";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const password = randomBytes(32).toString("base64url");
/** A service with the accounts alice, an administrator, and bob, who has no role that counts; and one without accounts. */
let accounts: CandidateTestServer | undefined, open: CandidateTestServer | undefined;

beforeAll(async () => {
  accounts = await startCandidateTestServer(password, ["studio.admin"]);
  open = await startCandidateTestServer();
});

beforeEach(() => {
  dom.happyDOM.setURL(accounts?.origin ?? "");
  // The header a browser sends by itself with a page's own requests.
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

afterEach(() => {
  setStudioAuthToken(null);
  settings.requestHeaders = original;
});

afterAll(async () => {
  await accounts?.stop();
  await open?.stop();
});

/**
 * How the service refuses a request.
 *
 * @param request - The request.
 * @returns The status, the code that programs read, and what a person reads.
 */
async function refusal(request: Promise<unknown>): Promise<[number, unknown, string]> {
  const error: unknown = await request.then(() => null, (reason: unknown) => reason);
  if (!(error instanceof StudioRequestError)) throw new Error("The service did not refuse the request.");
  return [error.status, error.detail, error.message];
}

describe("a refusal by a code alone", () => {
  it("asks a person who is not signed in to sign in", async () => {
    expect(await refusal(fetchStudioOperatorStatus())).toEqual([401, "missing_principal", "Sign in to do this."]);
  });

  it("tells a wrong password from a locked sign-in, and says when to try again", async () => {
    const wrong = (name: string) => refusal(loginStudioBrowserUser(name, "not the password"));
    const plain = [401, "invalid_browser_login", "The user name or the password is wrong, or the account is not active."];
    expect(await wrong("bob")).toEqual(plain);
    // A name without an account reads the same, so that nobody learns which names have one.
    let last = await wrong("nobody");
    expect(last).toEqual(plain);
    for (let tries = 0; last[0] === 401 && tries < 10; tries += 1) last = await wrong("nobody");
    expect(last).toEqual([429, "browser_login_throttled", "Too many sign-ins have failed. Try again in 15 minutes."]);
  });

  it("explains a full service and how long to wait for a session", async () => {
    const limited = await startCandidateTestServer({ password, sessionLimit: 1 });
    try {
      dom.happyDOM.setURL(limited.origin);
      await loginStudioBrowserUser("alice", password);
      const [status, detail, message] = await refusal(loginStudioBrowserUser("bob", password));
      expect([status, detail]).toEqual([503, "browser_session_capacity"]);
      expect(message).toMatch(
        /^All browser sessions are in use\. Try again in [1-9]\d* hours?(?: and [1-9]\d* minutes?)?\.$/,
      );
    } finally {
      await limited.stop();
    }
  });

  it("says that a session has ended", async () => {
    const { access_token: token } = await loginStudioBrowserUser("alice", password);
    setStudioAuthToken(token);
    await logoutStudioBrowserUser();
    expect(await refusal(fetchStudioOperatorStatus())).toEqual([401, "invalid_identity_token", "Your session has ended. Sign in again."]);
  });

  it("says that a service has no accounts, and that it takes requests only from the pages it was set up for", async () => {
    dom.happyDOM.setURL(open?.origin ?? "");
    expect(await refusal(loginStudioBrowserUser("alice", password)))
      .toEqual([409, "identity_store_unavailable", "This service keeps no accounts."]);
    settings.requestHeaders = [];
    expect(await refusal(loginStudioBrowserUser("alice", password))).toEqual([403, "request_origin_refused",
      "The service takes requests only from the pages it was set up for, and the address of this page is not among them. Whoever runs the service can add it."]);
  });

  it("says that something is left to administrators", async () => {
    const { access_token: token } = await loginStudioBrowserUser("bob", password);
    setStudioAuthToken(token);
    expect(await refusal(fetchStudioOperatorStatus()))
      .toEqual([403, "missing_admin_role", "Only an administrator of this service may do this."]);
  });
});
