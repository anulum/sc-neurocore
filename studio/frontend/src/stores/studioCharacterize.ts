// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Characterisation transport ownership

import { connectProgress, fetchCharacterize, type ProgressMessage } from "../api/client";
import { characterizeFailureState, characterizeProgressMessageState,
  characterizeRequestConfig, characterizeRunStartState } from "../characterizeStoreState";
import { studioAnalysisErrorState, studioRunRefusalState } from "../studioAnalysisState";
import { studioExperimentKey } from "../studioExperimentKey";
import { withResultInputs } from "../studioResultInputs";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import type { StudioState } from "./studioTypes";

/**
 * How long the progress socket may take to open before the run falls back to
 * HTTP. A socket the server never answers (a development proxy that does not
 * forward `/ws`, a gateway that drops upgrades) used to leave the run at
 * "Starting characterisation... 0%" until the browser gave up on the
 * handshake, minutes later.
 */
export const PROGRESS_OPEN_TIMEOUT_MS = 5_000;

/**
 * Characterise one captured experiment, using HTTP only before socket submission.
 *
 * Terminal or obsolete requests detach their socket; both transports validate
 * results identically and can publish only to the captured experiment.
 *
 * @param get - Read live experiment state.
 * @param set - Patch state without replacing unrelated results.
 */
export function runStoreCharacterize(
  get: () => StudioState,
  set: (patch: Partial<StudioState>) => void,
): void {
  const state = get();
  const refusal = studioRunRefusalState(state);
  if (refusal !== null) {
    set(refusal);
    return;
  }
  if (!state.selectedModelName) {
    set(studioAnalysisErrorState("Characterisation runs a model from the catalogue; choose one first."));
    return;
  }
  set({ ...characterizeRunStartState(), ...runBegunState("characterize", state), analysisExperimentKey: null });
  let socket: WebSocket | undefined;
  let done = false;
  let fallbackStarted = false;
  let openTimer: ReturnType<typeof setTimeout> | undefined;
  const detach = (): void => {
    if (openTimer !== undefined) {
      clearTimeout(openTimer);
      openTimer = undefined;
    }
    if (!socket) return;
    socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
    socket.close();
    socket = undefined;
  };
  try {
    const key = studioExperimentKey(studioSimulationConfigInput(state));
    const config = characterizeRequestConfig(state);
    const current = (): boolean => {
      if (done) return false;
      try {
        if (studioExperimentKey(studioSimulationConfigInput(get())) === key) return true;
        set({ ...runWithdrawnState("characterize", get()), progressPct: 0, progressMsg: "" });
      } catch (error: unknown) {
        set(characterizeFailureState(error));
      }
      done = true;
      detach();
      return false;
    };
    const receive = (message: ProgressMessage): void => {
      if (!current()) return;
      const patch = characterizeProgressMessageState(message);
      if (!patch) return;
      if ("isSimulating" in patch) {
        done = true;
        detach();
        set("charResult" in patch ? { ...withResultInputs(patch, key, get()), analysisExperimentKey: key }
          : { ...patch, analysisExperimentKey: null });
      } else set(patch);
    };
    const fallback = (): void => {
      if (fallbackStarted || !current()) return;
      fallbackStarted = true;
      detach();
      void fetchCharacterize(config).then(
        (result) => { receive({ type: "complete", result }); },
        (error: unknown) => {
          receive({ type: "error", msg: characterizeFailureState(error).error });
        },
      );
    };
    try {
      socket = connectProgress("characterize", config, (message) => {
        if (!fallbackStarted) receive(message);
      });
      let submitted = false;
      const disconnected = (): void => {
        if (submitted) {
          receive({ type: "error", msg: "Progress connection lost after submission. The result is unknown. Select Characterize to start a new run." });
        } else fallback();
      };
      socket.onerror = disconnected;
      socket.onclose = disconnected;
      const sendConfig = socket.onopen;
      socket.onopen = function (this: WebSocket, event: Event) {
        if (fallbackStarted || !current()) return;
        if (openTimer !== undefined) {
          clearTimeout(openTimer);
          openTimer = undefined;
        }
        if (!sendConfig) { fallback(); return; }
        try {
          sendConfig.call(this, event);
          submitted = true;
        } catch { fallback(); }
      };
      openTimer = setTimeout(() => {
        openTimer = undefined;
        if (!submitted) fallback();
      }, PROGRESS_OPEN_TIMEOUT_MS);
    } catch { fallback(); }
  } catch (error: unknown) {
    done = true;
    detach();
    set(characterizeFailureState(error));
  }
}
