// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Isolated compiler page with a live service and native workers

import type { Window } from "happy-dom";
import { observeCandidateRequests, startCandidateTestServer } from "../src/candidateTestServer";
import { defaultEquationIrConfiguration } from "../src/equationIrConfig";
import { useStudioStore } from "../src/stores/studio";

/**
 * Connect a test file's page to a private Studio service and its native compiler.
 *
 * @returns Setup hooks with matching cleanup, plus observation of real requests.
 */
export function compilerTestPage() {
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const initial = useStudioStore.getState();
  const traffic = observeCandidateRequests();

  /**
   * Send same-origin requests to this file's own server.
   *
   * @returns Teardown that restores the page and stops the server.
   */
  async function connect() {
    const { requestHeaders, interceptor } = settings;
    const url = dom.location.href;
    const server = await startCandidateTestServer();
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
      headers: { "sec-fetch-site": "same-origin" },
    }];
    settings.interceptor = traffic.interceptor;
    return async () => {
      settings.interceptor = interceptor;
      settings.requestHeaders = requestHeaders;
      dom.happyDOM.setURL(url);
      await server.stop();
    };
  }

  /**
   * Begin with the original integration equation and no result.
   *
   * @returns Teardown that drains pending answers before restoring the store.
   */
  function newDraft() {
    traffic.requests.length = 0;
    useStudioStore.setState({
      sourceMode: "ode", equations: ["dv/dt = I"], threshold: "", reset: "",
      odeParams: {}, odeInit: { v: 0 }, dt: 0.5, equationIrConfig: defaultEquationIrConfiguration(),
    });
    return async () => {
      traffic.releaseAnswers();
      await dom.happyDOM.waitUntilComplete();
      useStudioStore.setState(initial, true);
    };
  }

  /**
   * Examine the store while a real reply waits for delivery. If the action
   * finishes without that request, fail immediately instead of waiting for it.
   *
   * @param line - Method and path of the response to hold.
   * @param start - Start the operation through its public action.
   * @param inspect - Check or edit the page before delivering the response.
   */
  async function duringReply(
    line: string, start: () => Promise<void>, inspect: () => void | Promise<void>,
  ): Promise<void> {
    const answer = traffic.holdAnswer(line);
    const pending = start();
    try {
      await Promise.race([
        answer.answered,
        pending.then(() => { throw new Error(`The action finished before the response from ${line}.`); }),
      ]);
      await inspect();
    } finally {
      answer.release();
      await pending;
    }
  }

  return { connect, newDraft, requests: traffic.requests, holdAnswer: traffic.holdAnswer, duringReply };
}
