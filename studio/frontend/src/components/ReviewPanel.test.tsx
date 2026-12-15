// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Review threads remain bound to their saved project revision
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import { addReviewComment, listReviewComments, saveProject } from "../api/projectApi";
import { startCandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ReviewPanel from "./ReviewPanel";

it("shows a persisted reply under its parent and keeps it off a different revision", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const initialHeaders = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
      headers: { "sec-fetch-site": "same-origin" },
    }];

    const name = "revision-review";
    const first = await saveProject(name, { duration: 120 });
    const { comment_id } = await addReviewComment(name, first.revision, "Why was the run window extended?", null);
    const response = "The additional interval captures the full oscillation.";
    await addReviewComment(name, first.revision, response, comment_id);

    await act(async () => {
      useStudioStore.setState({ projectRevision: { name, revision: first.revision } });
      root.render(<ReviewPanel />);
    });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const rootComment = container.querySelector('ul[aria-label="Comments"] > li');
    expect(rootComment?.textContent).toContain("Why was the run window extended?");
    expect(rootComment?.querySelector("ul > li")?.textContent).toContain(response);

    const updated = await saveProject(name, { duration: 180 }, first.revision);
    await act(async () => {
      useStudioStore.setState({ projectRevision: { name, revision: updated.revision } });
    });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(container.querySelector("h2")?.textContent).toBe(`Review of ${name}, revision 2`);
    expect(container.textContent).toContain("No comments on this revision yet.");
    expect(container.textContent).not.toContain(response);

    const original = await listReviewComments(name, first.revision);
    expect(original.comments).toContainEqual(expect.objectContaining({ body: response, reply_to: comment_id }));
  } finally {
    await act(async () => { root.unmount(); });
    container.remove();
    useStudioStore.setState(initial, true);
    settings.requestHeaders = initialHeaders;
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 65_000);
