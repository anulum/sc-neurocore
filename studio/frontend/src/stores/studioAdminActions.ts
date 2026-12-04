// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio operator administration actions

import { createStoreArtifactDownloader } from "./studioArtifactDownload";
import {
  createStudioAuditQuarantineArchive,
  fetchStudioIdentityServiceAccounts,
  fetchStudioAuditQuarantineArchiveRetention,
  fetchStudioAuditExport,
  fetchStudioAuditStatus,
  fetchStudioJobs,
  fetchStudioJobStatus,
  fetchStudioOperatorStatus,
  fetchStudioIdentityBrowserUsers,
  purgeStudioAuditQuarantineArchiveRetention,
  restoreStudioAuditQuarantineArchive,
  rotateStudioIdentityBrowserUserPassword,
  createStudioIdentityBrowserUser,
  updateStudioIdentityBrowserUser,
  updateStudioIdentityServiceAccount,
  validateStudioAuditQuarantineArchive,
} from "../api/client";
import {
  auditArchiveCreatedState,
  auditArchivePurgedState,
  auditArchiveRestoredState,
  auditArchiveRetentionLoadedState,
  auditArchiveValidationLoadedState,
  auditExportLoadedState,
  auditFailureState,
  auditLoadingState,
  auditStatusLoadedState,
} from "../auditShell";
import {
  adminBusyState,
  adminFailureState,
  identityAccountsLoadedState,
  identityAccountsMutatedState,
  jobStatusLoadedState,
  operatorStatusLoadedState,
} from "../adminStoreState";
import { runStoreBundle } from "./studioBundle";
import { compileEvidenceRequest } from "../compileEvidenceRequest";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/** The operator's administration of the Studio server. */
export type StudioAdminActions = Pick<StudioStoreActions,
  "exportCompileEvidenceBundle" |
  "loadAuditStatus" | "loadAuditExport" | "createAuditQuarantineArchive" | "loadAuditQuarantineArchiveRetention" | "validateAuditQuarantineArchive" | "restoreAuditQuarantineArchive" | "purgeAuditQuarantineArchiveRetention" | "createEvidenceBundle" | "createEvidenceBundleForSurface" | "downloadEvidenceBundleArtifact" | "downloadEvidenceBundleArtifactForSurface" | "loadJobStatus" | "loadIdentityServiceAccounts" | "createIdentityBrowserUser" | "updateIdentityServiceAccount" | "updateIdentityBrowserUser" | "rotateIdentityBrowserUserPassword" | "loadOperatorStatus">;

/**
 * Bind these actions to the Studio store.
 *
 * The operator's administration of the Studio server. The audit log and its quarantine archives are read, exported, validated, restored and purged; evidence bundles are built and downloaded; the job and operator status are read; and the identity service's accounts are listed, created, updated and given new passwords. Every action asks the server and writes the answer, or the refusal, into the store.
 *
 * @param commit - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @returns The actions.
 */
export function createStudioAdminActions(
  commit: (patch: Partial<StudioState>) => void,
  get: () => StudioState,
): StudioAdminActions {
  /**
   * Accept a pending administrative response only in the browser session that started it.
   *
   * @param work - The action with a session-bound writer.
   * @returns The original action signature, bound to the current session when called.
   */
  function sessionAction<Args extends unknown[]>(
    work: (set: typeof commit, ...args: Args) => Promise<void>,
  ): (...args: Args) => Promise<void> {
    return (...args) => {
      const owner = get().authSession;
      return work((patch) => {
        if (get().authSession === owner) commit(patch);
      }, ...args);
    };
  }

  return {
  loadAuditStatus: sessionAction(async (set) => {
    set(auditLoadingState());
    try {
      const auditStatus = await fetchStudioAuditStatus();
      set(auditStatusLoadedState(auditStatus));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit status check failed"));
    }
  }),
  loadAuditExport: sessionAction(async (set) => {
    set(auditLoadingState());
    try {
      const auditExport = await fetchStudioAuditExport(100);
      set(auditExportLoadedState(auditExport));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit export failed"));
    }
  }),
  createAuditQuarantineArchive: sessionAction(async (set, limit) => {
    set(auditLoadingState());
    try {
      const auditArchive = await createStudioAuditQuarantineArchive(limit);
      const [operatorStatus, jobList, auditExport] = await Promise.all([
        fetchStudioOperatorStatus(),
        fetchStudioJobs(),
        fetchStudioAuditExport(100),
      ]);
      set(auditArchiveCreatedState(auditArchive, auditExport, operatorStatus, jobList));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit archive creation failed"));
    }
  }),
  loadAuditQuarantineArchiveRetention: sessionAction(async (set, retainLatest) => {
    set(auditLoadingState());
    try {
      const auditArchiveRetention = await fetchStudioAuditQuarantineArchiveRetention(retainLatest);
      set(auditArchiveRetentionLoadedState(auditArchiveRetention));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit archive retention check failed"));
    }
  }),
  validateAuditQuarantineArchive: sessionAction(async (set, archive, manifest) => {
    set(auditLoadingState());
    try {
      const auditArchiveValidation = await validateStudioAuditQuarantineArchive(archive, manifest);
      set(auditArchiveValidationLoadedState(auditArchiveValidation));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit archive validation failed"));
    }
  }),
  restoreAuditQuarantineArchive: sessionAction(async (set, archive, manifest) => {
    set(auditLoadingState());
    try {
      const auditArchiveRestore = await restoreStudioAuditQuarantineArchive(archive, manifest);
      const [operatorStatus, jobList] = await Promise.all([
        fetchStudioOperatorStatus(),
        fetchStudioJobs(),
      ]);
      set(auditArchiveRestoredState(auditArchiveRestore, operatorStatus, jobList));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit archive restore failed"));
    }
  }),
  purgeAuditQuarantineArchiveRetention: sessionAction(async (set, retainLatest) => {
    set(auditLoadingState());
    try {
      const auditArchivePurge = await purgeStudioAuditQuarantineArchiveRetention(retainLatest);
      const [operatorStatus, jobList, auditArchiveRetention] = await Promise.all([
        fetchStudioOperatorStatus(),
        fetchStudioJobs(),
        fetchStudioAuditQuarantineArchiveRetention(retainLatest),
      ]);
      set(auditArchivePurgedState(
        auditArchivePurge,
        auditArchiveRetention,
        operatorStatus,
        jobList,
      ));
    } catch (error: unknown) {
      set(auditFailureState(error, "Audit archive retention purge failed"));
    }
  }),
  createEvidenceBundle: sessionAction((set, request) => runStoreBundle("admin", request, get, set)),
  createEvidenceBundleForSurface: sessionAction((set, surface, request) => runStoreBundle(surface, request, get, set)),
  exportCompileEvidenceBundle: sessionAction(async (set) => {
    const request = compileEvidenceRequest(get());
    if (request !== null) await runStoreBundle("compile", request, get, set);
  }),
  downloadEvidenceBundleArtifact: async (relativePath) => {
    await get().downloadEvidenceBundleArtifactForSurface("admin", relativePath);
  },
  downloadEvidenceBundleArtifactForSurface: createStoreArtifactDownloader(get, commit),
  loadJobStatus: sessionAction(async (set) => {
    set(adminBusyState());
    try {
      const [jobStatus, jobList] = await Promise.all([
        fetchStudioJobStatus(),
        fetchStudioJobs(),
      ]);
      set(jobStatusLoadedState(jobStatus, jobList));
    } catch (error: unknown) {
      set(adminFailureState(error, "Job status check failed"));
    }
  }),
  loadIdentityServiceAccounts: sessionAction(async (set) => {
    set(adminBusyState());
    try {
      const [accountsResponse, usersResponse] = await Promise.all([
        fetchStudioIdentityServiceAccounts(),
        fetchStudioIdentityBrowserUsers(),
      ]);
      set(identityAccountsLoadedState(accountsResponse, usersResponse));
    } catch (error: unknown) {
      set(adminFailureState(error, "Identity account check failed"));
    }
  }),
  createIdentityBrowserUser: sessionAction(async (set, create) => {
    set(adminBusyState());
    try {
      await createStudioIdentityBrowserUser(create);
      const [accountsResponse, usersResponse, auditExport] = await Promise.all([
        fetchStudioIdentityServiceAccounts(),
        fetchStudioIdentityBrowserUsers(),
        fetchStudioAuditExport(100),
      ]);
      set(identityAccountsMutatedState(accountsResponse, usersResponse, auditExport));
    } catch (error: unknown) {
      set(adminFailureState(error, "Browser user creation failed"));
    }
  }),
  updateIdentityServiceAccount: sessionAction(async (set, principalId, update) => {
    set(adminBusyState());
    try {
      await updateStudioIdentityServiceAccount(principalId, update);
      const [accountsResponse, usersResponse, auditExport] = await Promise.all([
        fetchStudioIdentityServiceAccounts(),
        fetchStudioIdentityBrowserUsers(),
        fetchStudioAuditExport(100),
      ]);
      set(identityAccountsMutatedState(accountsResponse, usersResponse, auditExport));
    } catch (error: unknown) {
      set(adminFailureState(error, "Identity account update failed"));
    }
  }),
  updateIdentityBrowserUser: sessionAction(async (set, username, update) => {
    set(adminBusyState());
    try {
      await updateStudioIdentityBrowserUser(username, update);
      const [accountsResponse, usersResponse, auditExport] = await Promise.all([
        fetchStudioIdentityServiceAccounts(),
        fetchStudioIdentityBrowserUsers(),
        fetchStudioAuditExport(100),
      ]);
      set(identityAccountsMutatedState(accountsResponse, usersResponse, auditExport));
    } catch (error: unknown) {
      set(adminFailureState(error, "Browser user update failed"));
    }
  }),
  rotateIdentityBrowserUserPassword: sessionAction(async (set, username, password) => {
    set(adminBusyState());
    try {
      await rotateStudioIdentityBrowserUserPassword(username, { password });
      const [accountsResponse, usersResponse, auditExport] = await Promise.all([
        fetchStudioIdentityServiceAccounts(),
        fetchStudioIdentityBrowserUsers(),
        fetchStudioAuditExport(100),
      ]);
      set(identityAccountsMutatedState(accountsResponse, usersResponse, auditExport));
    } catch (error: unknown) {
      set(adminFailureState(error, "Browser user secret rotation failed"));
    }
  }),
  loadOperatorStatus: sessionAction(async (set) => {
    set(adminBusyState());
    try {
      const [operatorStatus, jobList] = await Promise.all([
        fetchStudioOperatorStatus(),
        fetchStudioJobs(),
      ]);
      set(operatorStatusLoadedState(operatorStatus, jobList));
    } catch (error: unknown) {
      set({ operatorStatus: null, ...adminFailureState(error, "Operator status check failed") });
    }
  }),
  };
}
