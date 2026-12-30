// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio training actions

import {
  StudioRequestError,
  fetchStudioJobArtifact,
  fetchSurrogates as apiFetchSurrogates,
  fetchTargetProfiles as apiFetchTargetProfiles,
  fetchTrainingJobs as apiFetchTrainingJobs,
  fetchTrainingStatus as apiFetchTrainingStatus,
  startTraining as apiStartTraining,
  stopTraining as apiStopTraining,
  downloadTrainingCheckpoint,
  importTrainingCheckpoint as apiImportTrainingCheckpoint,
  restoreTrainingWeights as apiRestoreTrainingWeights,
  attachTrainingWeights as apiAttachTrainingWeights,
  attachTrainingWeightsLive as apiAttachTrainingWeightsLive,
} from "../api/client";
import { parseTrainingCheckpointPayload } from "../trainingCheckpoint";
import { verifyTrainingWeightArtifactBlob } from "../trainingRestore";
import {
  connectStudioTrainingEventSource,
  type StudioTrainingStreamEventSource,
} from "../studioTrainingStream";
import {
  decodeTrainingJobSummaries,
  decodeTrainingRecoveryStatus,
  decodeTrainingAttachment,
  decodeTrainingStopResult,
  isTrainingTerminalStatus,
  observedTrainingConfig,
  readTrainingArtifacts,
} from "../studioTrainingRecovery";
import { readTrainingPreregistrationVerdict } from "../trainingPreregistration";
import { readTrainingTargetProfiles, trainingRequestBody } from "../trainingRequest";
import { readTrainingConversionResult } from "../trainingConversion";
import {
  trainingCheckpointExportPlan,
  trainingWeightRestoreVerificationExportPlan,
} from "../trainingExports";
import {
  trainingCheckpointImportedState,
  trainingJobsLoadedState,
  trainingRecoveredState,
  trainingConfigUpdatedState,
  trainingEpochAppendedState,
  trainingExportSuccessState,
  trainingFailureState,
  trainingPreconditionErrorState,
  trainingStartedState,
  trainingStartState,
  trainingStopResultState,
  trainingStreamDisconnectedState,
  trainingStreamErrorState,
  trainingSurrogatesLoadedState,
  trainingTerminalState,
  trainingWeightRestoreVerificationLoadedState,
  trainingWeightMaterializationLoadedState,
  trainingWeightAttachLoadedState,
  trainingWeightLiveAttachLoadedState,
  trainingWeightRestoreVerificationStartState,
} from "../trainingStoreState";
import { studioTrainingKey } from "../studioExperimentKey";
import { listLoad } from "./studioListLoad";
import type { StudioState, StudioStoreActions } from "./studioTypes";
import { errorText, failureText } from "../failureText";
import { epochsToContinue } from "../trainingResume";

/** How many times a finished run is read in quick succession, until the service has recorded its end. */
const TRAINING_PROMPT_READS = 40;

/** The pause after each of these reads. */
const TRAINING_PROMPT_READ_INTERVAL_MS = 250;

/** The pause after each later read, when a busy service takes longer. */
const TRAINING_LATE_READ_INTERVAL_MS = 2_000;

/**
 * Wait before a finished run is read again.
 *
 * @param reads - How often it has been read so far.
 * @returns A promise that settles when the pause is over.
 */
const pauseAfterRead = (reads: number): Promise<void> => new Promise((resolve) => {
  setTimeout(resolve, reads < TRAINING_PROMPT_READS ? TRAINING_PROMPT_READ_INTERVAL_MS : TRAINING_LATE_READ_INTERVAL_MS);
});

/** The training actions: surrogates, target profiles, training jobs, their checkpoints and their weights. */
export type StudioTrainingActions = Pick<StudioStoreActions,
  "loadSurrogates" | "loadTargetProfiles" | "loadTrainingJobs" | "selectTrainingJob" | "startTraining" | "stopTraining" | "exportTrainingCheckpoint" | "importTrainingCheckpointText" | "verifyTrainingWeightRestoreArtifact" | "exportTrainingWeightRestoreVerification" | "materializeTrainingWeights" | "attachTrainingWeights" | "liveAttachTrainingWeights" | "setTrainingConfig">;

/** The training actions, and the hook that forgets the training job a session was following. */
export interface StudioTrainingActionBinding {
  /** The actions the store exposes. */
  readonly actions: StudioTrainingActions;
  /**
   * Stop following the selected training job: close its event stream and outdate every
   * selection and list reply still on its way, so none of them lands after sign-out. A run
   * that was started or attached just before is not listed either.
   */
  readonly releaseTrainingSession: () => void;
}

/**
 * Bind the training actions to the Studio store.
 *
 * Training jobs are listed, selected, started and stopped here; a selected job's event
 * stream is followed and its sealed verdict read once the stream reports the end; and
 * checkpoints and trained weights are exported, imported, verified and attached. The
 * stream and the version counters that outdate late replies live in this closure, which
 * is why signing out reaches them through `releaseTrainingSession`.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @returns The actions and the release hook.
 */
export function createStudioTrainingActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
): StudioTrainingActionBinding {
  let trainingStream: StudioTrainingStreamEventSource | null = null;
  let trainingSelectionVersion = 0;
  let trainingListVersion = 0;
  let importVersion = 0;
  // Counts the sign-outs: what the service still answers then belongs to nobody at this page. An answer on weights
  // may still come after another run was chosen, but not after a sign-out.
  let trainingSession = 0;

  /**
   * Identify the settings a run would start under, or tell the reader why they cannot be.
   *
   * Asked before anything starts, so a refusal sends nothing and leaves the run on screen as it was.
   *
   * @param config - The training settings.
   * @param fallback - What to say when the refusal has no text of its own.
   * @returns The key a finished run is compared by, or `null` once the refusal is shown.
   */
  const identifyTraining = (config: StudioState["trainingConfig"], fallback: string): string | null => {
    try {
      return studioTrainingKey(config);
    } catch (error: unknown) {
      set(trainingFailureState(error, fallback));
      return null;
    }
  };

  const observeTrainingStream = (jobId: string): void => {
    trainingStream?.close();
    const version = trainingSelectionVersion;
    const stillSelected = (): boolean =>
      version === trainingSelectionVersion && get().trainingJobId === jobId;
    trainingStream = connectStudioTrainingEventSource(jobId, {
      onDisconnected: () => {
        if (stillSelected() && !isTrainingTerminalStatus(get().trainingStatus)) {
          set(trainingStreamDisconnectedState());
        }
      },
      onEpoch: (metrics) => {
        if (stillSelected()) {
          set((prev) => trainingEpochAppendedState(prev.trainingEpochs, metrics));
        }
      },
      onLiveAttach: (trainingLiveAttachOutcome) => {
        if (stillSelected()) set({ trainingLiveAttachOutcome });
      },
      onError: (message) => {
        if (!stillSelected()) return;
        if (!isTrainingTerminalStatus(get().trainingStatus)) {
          set(trainingStreamErrorState(message));
        }
        void listUntilTerminal(jobId, stillSelected);
      },
      onTerminal: (status) => {
        if (!stillSelected()) return;
        if (!isTrainingTerminalStatus(get().trainingStatus)) {
          set(trainingTerminalState(status));
        }
        void readSealedTrainingJob(jobId, stillSelected, status === "completed");
      },
    });
  };

  // The verdict is part of the finished job's status, not of the event stream.
  // The worker writes its terminal event before the job manager seals the
  // job record, so the status route can still say "running" when the event
  // arrives: it is read again until the record is terminal. The run list is
  // reloaded only then; reloading it on the event listed the finished run as
  // "running" until the reader pressed Refresh.
  // The run list is a second record: it can still say "running" after the
  // status route has turned terminal, so it is read until it agrees.
  // Neither read has a last attempt. On a busy host the service can take
  // minutes to record an end, and a page that gave up kept the run as
  // "running" and never showed its verdict. The service ends every job at a
  // deadline, so the record does turn terminal; a service that cannot be
  // reached ends the reading with its error.
  const listUntilTerminal = async (jobId: string, stillSelected: () => boolean): Promise<void> => {
    for (let reads = 1; stillSelected(); reads += 1) {
      await get().loadTrainingJobs();
      const listed = get().trainingJobs.find((job) => job.job_id === jobId);
      if (listed === undefined || isTrainingTerminalStatus(listed.status)) return;
      if (reads >= TRAINING_PROMPT_READS && get().trainingJobsError !== null) return;
      await pauseAfterRead(reads);
    }
  };

  const readSealedTrainingJob = async (
    jobId: string,
    stillSelected: () => boolean,
    completed: boolean,
  ): Promise<void> => {
    try {
      for (let reads = 1; stillSelected(); reads += 1) {
        const status = await apiFetchTrainingStatus(jobId);
        if (isTrainingTerminalStatus(decodeTrainingRecoveryStatus(status, jobId))) {
          if (stillSelected() && completed) {
            set({
              trainingPreregistrationVerdict: readTrainingPreregistrationVerdict(status.preregistration_verdict),
              trainingConversionResult: readTrainingConversionResult(status.final_metrics),
            });
          }
          await listUntilTerminal(jobId, stillSelected);
          return;
        }
        // Not recorded soon: list what the server says meanwhile, and go on more slowly.
        if (reads === TRAINING_PROMPT_READS && stillSelected()) void get().loadTrainingJobs();
        await pauseAfterRead(reads);
      }
    } catch (error) {
      if (stillSelected()) set({ trainingJobsError: failureText(error) });
    }
  };

  const actions: StudioTrainingActions = {
  loadSurrogates: listLoad(set, "trainingSurrogatesError",
    async () => trainingSurrogatesLoadedState(await apiFetchSurrogates())),

  loadTargetProfiles: listLoad(set, "trainingTargetProfilesError",
    async () => ({ trainingTargetProfiles: readTrainingTargetProfiles(await apiFetchTargetProfiles()) })),

  loadTrainingJobs: async () => {
    const version = ++trainingListVersion;
    set({ trainingJobsLoading: true, trainingJobsError: null });
    try {
      const jobs = decodeTrainingJobSummaries(await apiFetchTrainingJobs());
      if (version !== trainingListVersion) return;
      set(trainingJobsLoadedState(jobs));
      const latest = jobs.at(-1);
      const currentJobId = get().trainingJobId;
      if (get().trainingStatus === "disconnected"
        && currentJobId !== null
        && jobs.some((job) => job.job_id === currentJobId)) {
        await get().selectTrainingJob(currentJobId);
      } else if (currentJobId === null && get().trainingStatus === "idle" && latest) {
        await get().selectTrainingJob(latest.job_id);
      }
    } catch (error) {
      if (version === trainingListVersion) {
        set({ trainingJobsLoading: false, trainingJobsError: failureText(error) });
      }
    }
  },

  selectTrainingJob: async (jobId) => {
    const selected = get().trainingJobs.find((job) => job.job_id === jobId);
    if (!selected) {
      set({ trainingJobsError: "Training job is not in the retained list" });
      return;
    }
    const version = ++trainingSelectionVersion;
    const listAtSelection = trainingListVersion;
    try {
      const retained = await apiFetchTrainingStatus(jobId);
      const status = decodeTrainingRecoveryStatus(retained, jobId);
      if (version !== trainingSelectionVersion) return;
      const observedConfig = observedTrainingConfig(selected.config);
      const verdict = readTrainingPreregistrationVerdict(retained.preregistration_verdict);
      const conversion = readTrainingConversionResult(retained.final_metrics);
      const artifacts = readTrainingArtifacts(retained.artifacts);
      set({
        ...trainingRecoveredState(jobId, status, observedConfig, verdict, conversion, retained.error),
        // A list refresh replaces the row. Keep its newer inventory if this reply came late.
        trainingJobs: get().trainingJobs.map((row) => row === selected ? { ...row, status, artifacts } : row),
        // A status reply cannot clear the error from a newer list request.
        trainingJobsError: listAtSelection === trainingListVersion ? null : get().trainingJobsError,
      });
      observeTrainingStream(jobId);
    } catch (error) {
      if (version === trainingSelectionVersion) set({ trainingJobsError: failureText(error) });
    }
  },

  startTraining: async () => {
    const s = get();
    if (s.trainingStatus === "running") return;
    const trainingExperimentKey = identifyTraining(s.trainingConfig, "Training start failed");
    if (trainingExperimentKey === null) return;
    // Recorded at the start rather than at the end: what makes a finished run
    // stale is a change to what was trained, and the reader can change that
    // while the run is going.
    const version = ++trainingSelectionVersion;
    const session = trainingSession;
    trainingStream?.close();
    trainingStream = null;
    set({ ...trainingStartState(), trainingExperimentKey });
    try {
      const result = await apiStartTraining(trainingRequestBody(s.trainingConfig));
      if (version !== trainingSelectionVersion) {
        if (session === trainingSession) void get().loadTrainingJobs();
        return;
      }
      set({ ...trainingStartedState(result.job_id), trainingObservedConfig: s.trainingConfig });
      observeTrainingStream(result.job_id);
      void get().loadTrainingJobs();
    } catch (e) {
      if (version === trainingSelectionVersion) {
        set(trainingFailureState(e, "Training start failed", { markFailed: true }));
      }
    }
  },

  stopTraining: async () => {
    const s = get();
    if (!s.trainingJobId) return;
    const jobId = s.trainingJobId;
    const version = trainingSelectionVersion;
    try {
      const result = decodeTrainingStopResult(await apiStopTraining(jobId), jobId);
      if (version !== trainingSelectionVersion || get().trainingJobId !== jobId) return;
      if (!isTrainingTerminalStatus(get().trainingStatus)) {
        set(trainingStopResultState(result));
      }
    } catch (e) {
      if (version === trainingSelectionVersion && get().trainingJobId === jobId) {
        set(trainingFailureState(e, "Training stop failed"));
      }
    }
  },

  exportTrainingCheckpoint: async () => {
    const s = get();
    if (!s.trainingJobId) return;
    const session = trainingSession;
    try {
      const blob = await downloadTrainingCheckpoint(s.trainingJobId);
      // A file asked for before a sign-out is not saved for whoever sits at the page after it.
      if (session !== trainingSession) return;
      trainingCheckpointExportPlan({ job_id: s.trainingJobId, blob }).writeExport();
    } catch (e) {
      if (session === trainingSession) set(trainingFailureState(e, "Training checkpoint export failed"));
    }
  },

  importTrainingCheckpointText: async (checkpointJson) => {
    // Claim the selection before file I/O. A failed import leaves the current
    // stream intact, while a successful one retires even a same-job stream.
    const version = ++importVersion;
    const selection = trainingSelectionVersion;
    const current = () => version === importVersion && selection === trainingSelectionVersion;
    try {
      const text = await checkpointJson;
      if (!current()) return;
      parseTrainingCheckpointPayload(text);
      const imported = await apiImportTrainingCheckpoint(text);
      if (!current()) return;
      const patch = trainingCheckpointImportedState(get().trainingConfig, imported);
      trainingSelectionVersion++;
      trainingStream?.close();
      trainingStream = null;
      set(patch);
    } catch (e) {
      if (!current()) return;
      // Opening the catalogue starts a simulation that clears the general error.
      // The reader must still be able to see why this file was refused.
      const trainingCheckpointNotice = e instanceof StudioRequestError && e.status === 422
        ? "Studio could not validate this checkpoint. Your settings are unchanged. Try the original JSON file exported by Studio."
        : errorText(e, "Training checkpoint import failed");
      set({ trainingCheckpointNotice });
    }
  },

  verifyTrainingWeightRestoreArtifact: async () => {
    const restorePlan = get().trainingWeightRestorePlan;
    if (restorePlan === null) {
      set(trainingPreconditionErrorState("No training weight restore plan is available."));
      return;
    }
    set(trainingWeightRestoreVerificationStartState());
    // A verification belongs to its plan: once another plan, or none, is on screen, it says nothing any more.
    const stillPlanned = (): boolean => get().trainingWeightRestorePlan === restorePlan;
    try {
      const payload = await fetchStudioJobArtifact(
        restorePlan.source_job_id,
        restorePlan.weights_artifact.relative_path,
      );
      const verification = await verifyTrainingWeightArtifactBlob(restorePlan, payload);
      if (stillPlanned()) set(trainingWeightRestoreVerificationLoadedState(verification));
    } catch (error: unknown) {
      if (stillPlanned()) set(trainingFailureState(error, "Training weight artefact verification failed"));
    }
  },

  exportTrainingWeightRestoreVerification: () => {
    const { trainingWeightRestorePlan, trainingWeightRestoreVerification } = get();
    try {
      const plan = trainingWeightRestoreVerificationExportPlan(
        trainingWeightRestorePlan,
        trainingWeightRestoreVerification,
      );
      if (!plan.available) {
        set(trainingPreconditionErrorState(plan.message));
        return;
      }
      plan.writeExport();
      set(trainingExportSuccessState());
    } catch (error: unknown) {
      set(trainingFailureState(error, "Training weight restore verification export failed"));
    }
  },

  materializeTrainingWeights: async () => {
    const s = get();
    if (!s.trainingJobId) {
      set(trainingPreconditionErrorState("No completed training job is available."));
      return;
    }
    const session = trainingSession;
    try {
      const materialization = await apiRestoreTrainingWeights(s.trainingJobId);
      if (session === trainingSession) set(trainingWeightMaterializationLoadedState(materialization));
    } catch (error: unknown) {
      if (session === trainingSession) set(trainingFailureState(error, "Training weight materialization failed"));
    }
  },

  attachTrainingWeights: async (mode = "warm_start") => {
    const s = get();
    if (!s.trainingJobId) {
      set(trainingPreconditionErrorState("No completed training job is available."));
      return;
    }
    if (["starting", "running", "stopping", "unknown", "disconnected"].includes(s.trainingStatus)) return;
    const epochsNeeded = mode === "exact_resume" ? epochsToContinue(s) : null;
    if (epochsNeeded !== null) {
      set(trainingPreconditionErrorState(epochsNeeded));
      return;
    }
    const trainingExperimentKey = identifyTraining(s.trainingConfig, "Training weight attach failed");
    if (trainingExperimentKey === null) return;
    const version = ++trainingSelectionVersion;
    const session = trainingSession;
    trainingStream?.close();
    trainingStream = null;
    set({ trainingStatus: "starting", error: null });
    try {
      const answer = await apiAttachTrainingWeights(
        s.trainingJobId, trainingRequestBody(s.trainingConfig), undefined, mode,
      );
      if (version !== trainingSelectionVersion) {
        if (session === trainingSession) void get().loadTrainingJobs();
        return;
      }
      const attach = decodeTrainingAttachment(answer, s.trainingJobId, mode);
      set({
        ...trainingStartState(), ...trainingStartedState(attach.job_id),
        ...trainingWeightAttachLoadedState(attach),
        trainingExperimentKey,
        trainingObservedConfig: s.trainingConfig,
      });
      observeTrainingStream(attach.job_id);
      void get().loadTrainingJobs();
    } catch (error: unknown) {
      if (version === trainingSelectionVersion) {
        set({ ...trainingFailureState(error, "Training weight attach failed"), trainingStatus: s.trainingStatus });
      }
    }
  },

  liveAttachTrainingWeights: async () => {
    const s = get();
    const sourceJobId = s.trainingWeightMaterialization?.source_job_id;
    if (!s.trainingJobId || !sourceJobId) {
      set(
        trainingPreconditionErrorState(
          "A running target job and a verified source are required.",
        ),
      );
      return;
    }
    const session = trainingSession;
    const former = s.trainingLiveAttachOutcome;
    try {
      const attach = await apiAttachTrainingWeightsLive(s.trainingJobId, sourceJobId);
      // The page tells it of the run it shows; another run's own events say it once that run is chosen.
      if (session !== trainingSession || get().trainingJobId !== s.trainingJobId) return;
      // The run can have taken the weights before the service's answer is read.
      const { trainingLiveAttachOutcome } = get();
      set({
        ...trainingWeightLiveAttachLoadedState(attach),
        ...(trainingLiveAttachOutcome !== former && { trainingLiveAttachOutcome }),
      });
    } catch (error: unknown) {
      if (session === trainingSession) set(trainingFailureState(error, "Training weight live attach failed"));
    }
  },

  setTrainingConfig: (key, value) => {
    set((s) => trainingConfigUpdatedState(s.trainingConfig, key, value));
  },
  };

  return {
    actions,
    releaseTrainingSession: () => {
      trainingSelectionVersion += 1;
      trainingListVersion += 1;
      trainingSession += 1;
      trainingStream?.close();
      trainingStream = null;
    },
  };
}
