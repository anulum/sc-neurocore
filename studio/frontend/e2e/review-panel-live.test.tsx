// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Revision-bound review threads with real workspace storage
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";
import { addReviewComment, listReviewComments, saveProject } from "../src/api/projectApi";
import { startCandidateTestServer } from "../src/candidateTestServer";
import ReviewPanel from "../src/components/ReviewPanel";
import { useStudioStore } from "../src/stores/studio";

it("keeps discussions, draft replies and delayed requests on their saved revision", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const previous = settings.interceptor;
  const initial = useStudioStore.getState();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  /** The identity the service gave each project. */
  const ids = new Map<string, string | null>();
  /** The digest of each state that was saved. */
  const states = new Map<string, string>();
  const save = async (name: string, current: number, revision: number | null = null) => {
    const saved = await saveProject(name, { current }, revision, ids.get(name) ?? null);
    ids.set(name, saved.project_id);
    states.set(`${name} ${String(saved.revision)}`, saved.state_sha256);
  };
  const open = (name: string, revision = 1) => {
    act(() => { useStudioStore.setState({ projectRevision: {
      name, revision, projectId: ids.get(name) ?? null, stateSha256: states.get(`${name} ${String(revision)}`) ?? null,
    } }); });
  };
  const settle = async () => {
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
  };
  const button = (label: string) => {
    const control = Array.from(host.querySelectorAll("button")).find(item => item.textContent === label);
    if (!control) throw new Error(`No ${label} in ${host.textContent}`);
    return control;
  };
  const field = () => {
    const input = host.querySelector("textarea");
    if (!input) throw new Error("Missing review draft");
    return input;
  };
  const write = (value: string) => {
    act(() => {
      const input = field();
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(input, value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  };
  const click = (label: string) => { act(() => { button(label).click(); }); };
  let release!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; });
  let releasePost!: () => void;
  const postHold = new Promise<void>(resolve => { releasePost = resolve; });
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    await save("alpha", 1);
    await save("alpha", 2, 1);
    await save("beta", 3);
    await addReviewComment("alpha", 1, "Check the drive", null);
    await addReviewComment("beta", 1, "Check the seed", null);
    act(() => { root.render(<ReviewPanel />); });
    expect(host.textContent).toContain("Save or open a project");
    open("alpha");
    await settle();
    expect(host.textContent).toContain("Check the drive");
    click("Reply");
    write("Only for revision one");
    open("alpha", 2);
    expect(field().value).toBe("");
    expect(host.textContent).not.toContain("Check the drive");
    expect(host.textContent).not.toContain("Cancel reply");
    await settle();
    expect(host.textContent).toContain("No comments on this revision yet.");
    write("   ");
    expect(button("Add comment").disabled).toBe(true);

    let receivedBeta = false;
    let held = false;
    let posted = false;
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (request.url.endsWith("/beta/comments?revision=1") && response.ok) receivedBeta = true;
        if (request.url.endsWith("/alpha/comments?revision=1") && response.ok) {
          held = true;
          await hold;
        }
        if (request.method === "POST" && response.ok) {
          posted = true;
          await postHold;
        }
      },
    };
    open("alpha");
    // What was written on this revision is still here.
    expect(field().value).toBe("Only for revision one");
    await expect.poll(() => held).toBe(true);
    open("beta");
    await act(async () => { await expect.poll(() => receivedBeta).toBe(true); });
    expect(host.textContent).toContain("Check the seed");
    write("Beta only");
    release();
    await settle();
    expect(host.textContent).not.toContain("Check the drive");
    expect(field().value).toBe("Beta only");
    click("Add comment");
    await expect.poll(() => posted).toBe(true);
    expect(button("Add comment").disabled).toBe(true);
    expect(field().disabled).toBe(true);
    open("alpha", 2);
    write("New revision");
    releasePost();
    await settle();
    expect(field().value).toBe("New revision");
    expect(host.textContent).not.toContain("Beta only");
    expect((await listReviewComments("beta", 1)).comments.map(row => row.body))
      .toEqual(["Check the seed", "Beta only"]);
    settings.interceptor = previous;
    click("Add comment");
    await settle();
    await settle(); // The committed POST starts a fresh GET in the next effect.
    expect(field().value).toBe("");
    click("Reply");
    click("Cancel reply");
    expect(host.textContent).toContain("Comment on this revision");
    click("Reply");
    write("x".repeat(4001));
    click("Add reply");
    await settle();
    expect(host.querySelector('[role="alert"]')?.textContent).toMatch(/^(?!\w*(?:Error|Exception): )\S/);
    expect(field().value).toHaveLength(4001);
    write("Confirmed");
    click("Add reply");
    await settle();
    await settle();
    expect(host.querySelector("li ul li")?.textContent).toContain("Confirmed");
    expect(host.querySelector('[role="alert"]')).toBeNull();
    const { comments } = await listReviewComments("alpha", 2);
    expect(comments.map(row => row.body)).toEqual(["New revision", "Confirmed"]);
    expect(comments[1]?.reply_to).toBe(comments[0]?.comment_id);
    expect(comments[1]?.state_sha256).toBe(comments[0]?.state_sha256);
    open("later");
    await settle();
    expect(host.querySelector('[role="alert"]')?.textContent).toMatch(/^(?!\w*(?:Error|Exception): )\S/);
    expect(host.textContent).not.toContain("No comments");
    await save("later", 4);
    await addReviewComment("later", 1, "First", null);
    await addReviewComment("later", 1, "Second", null);
    click("Retry");
    await settle();
    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(Array.from(host.querySelectorAll("li p"), p => p.textContent)).toEqual(["First", "Second"]);
    write("Private draft");
    act(() => { useStudioStore.setState({ authSession: { authenticated: true, principal_id: "next", roles: [] } }); });
    expect(field().value).toBe("");
    await settle();
  } finally {
    release();
    releasePost();
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
    await server.stop();
  }
}, 90_000);
