// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useState, type SyntheticEvent } from "react";

import type { AdminIdentityAccountModel, AdminIdentityBrowserUserModel, AdminShellModel } from "../adminShell";
import type { StudioEvidenceBundleRequest } from "../api/client";
import {
  evidenceBundleRequestFromForm,
  identityUpdateFromForm,
  formText,
  textList,
} from "../adminFormParsers";
import AdminAuditArchiveSection from "./AdminAuditArchiveSection";
import StudioReadinessPanel from "./StudioReadinessPanel";

/** Everything the admin panel shows and every action it can invoke. */
export interface AdminPanelViewProps {
  auditLoading: boolean;
  model: AdminShellModel;
  onCreateIdentityBrowserUser: (
    create: {
      active: boolean;
      expires_at_utc: string | null;
      password: string;
      principal_id: string;
      roles: string[];
      username: string;
    },
  ) => Promise<boolean>;
  onCreateAuditArchive: (limit: number) => Promise<void>;
  onCreateEvidenceBundle: (request: StudioEvidenceBundleRequest) => Promise<void>;
  onDownloadEvidenceArtifact: (relativePath: string) => Promise<void>;
  onLoadAuditExport: () => Promise<void>;
  onLoadAuditArchiveRetention: (retainLatest: number) => Promise<void>;
  onLoadAuditStatus: () => Promise<void>;
  onLoadIdentityServiceAccounts: () => Promise<void>;
  onLoadJobStatus: () => Promise<void>;
  onLoadOperatorStatus: () => Promise<void>;
  onPurgeAuditArchiveRetention: (retainLatest: number, reviewedJobIds: readonly string[]) => Promise<void>;
  onRestoreAuditArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
  onRotateIdentityBrowserUserPassword: (username: string, password: string) => Promise<boolean>;
  onUpdateIdentityServiceAccount: (
    principalId: string,
    update: { active: boolean; expires_at_utc: string | null; roles: string[] },
  ) => Promise<boolean>;
  onUpdateIdentityBrowserUser: (
    username: string,
    update: { active: boolean; expires_at_utc: string | null; roles: string[] },
  ) => Promise<boolean>;
  onValidateAuditArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
}

/**
 * The admin panel: status, identity, jobs, audit and evidence.
 *
 * A view rather than a container: every action arrives as a prop, so the panel
 * can be rendered against fixed state in a test without a store.
 *
 * @param props - The state to show and the actions to invoke.
 * @returns The panel.
 */
export default function AdminPanelView({
  auditLoading,
  model,
  onCreateAuditArchive,
  onCreateEvidenceBundle,
  onCreateIdentityBrowserUser,
  onDownloadEvidenceArtifact,
  onLoadAuditExport,
  onLoadAuditArchiveRetention,
  onLoadAuditStatus,
  onLoadIdentityServiceAccounts,
  onLoadJobStatus,
  onLoadOperatorStatus,
  onPurgeAuditArchiveRetention,
  onRestoreAuditArchive,
  onRotateIdentityBrowserUserPassword,
  onUpdateIdentityBrowserUser,
  onUpdateIdentityServiceAccount,
  onValidateAuditArchive,
}: AdminPanelViewProps) {
  const [evidenceJobIds, setEvidenceJobIds] = useState("");
  /** Why the evidence form was not sent, naming each field that cannot be read. */
  const [evidenceInputError, setEvidenceInputError] = useState<string | null>(null);

  /**
   * Change one service account's roles or activity.
   *
   * @param event - The submission.
   * @param account - The account being changed.
   */
  function submitIdentityUpdate(event: SyntheticEvent<HTMLFormElement>, account: AdminIdentityAccountModel) {
    event.preventDefault();
    void onUpdateIdentityServiceAccount(
      account.principalId,
      identityUpdateFromForm(new FormData(event.currentTarget), account.expiresAt),
    );
  }

  /**
   * Create a browser user, then clear the form for the next one.
   *
   * A form the service refused stays as it was typed, so that it can be corrected.
   *
   * @param event - The submission.
   */
  function submitBrowserUserCreate(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const formElement = event.currentTarget;
    const form = new FormData(formElement);
    void (async () => {
      const created = await onCreateIdentityBrowserUser({
        active: form.get("active") === "on",
        expires_at_utc: null,
        password: formText(form.get("password")),
        principal_id: formText(form.get("principalId")).trim(),
        roles: textList(form.get("roles")),
        username: formText(form.get("username")).trim(),
      });
      if (!created) return;
      formElement.reset();
      const activeInput = formElement.elements.namedItem("active");
      if (activeInput instanceof HTMLInputElement) {
        activeInput.checked = true;
      }
    })();
  }

  /**
   * Change one browser user, rotating the password only if one was typed.
   *
   * The rotation is a second call rather than a field on the update, so a
   * credential is never changed as a side effect of editing roles. It follows
   * only an update the service made: a refused one stays on the page with its
   * reason, and the typed secret stays in its field.
   *
   * @param event - The submission.
   * @param user - The user being changed.
   */
  function submitBrowserUserUpdate(event: SyntheticEvent<HTMLFormElement>, user: AdminIdentityBrowserUserModel) {
    event.preventDefault();
    const formElement = event.currentTarget;
    const form = new FormData(formElement);
    const nextSecret = formText(form.get("newSecret"));
    void (async () => {
      const updated = await onUpdateIdentityBrowserUser(user.username, identityUpdateFromForm(form, user.expiresAt));
      if (!updated || nextSecret.length === 0) return;
      const rotated = await onRotateIdentityBrowserUserPassword(user.username, nextSecret);
      const secretInput = formElement.elements.namedItem("newSecret");
      if (rotated && secretInput instanceof HTMLInputElement) {
        secretInput.value = "";
      }
    })();
  }

  /**
   * Gather the requested evidence into a bundle, or say which fields cannot be read.
   *
   * @param event - The submission.
   */
  function submitEvidenceBundle(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const read = evidenceBundleRequestFromForm(new FormData(event.currentTarget));
    if ("refused" in read) {
      setEvidenceInputError(read.refused);
      return;
    }
    setEvidenceInputError(null);
    void onCreateEvidenceBundle(read.request);
  }

  /**
   * Add a job to the bundle's list from the jobs table.
   *
   * @param jobId - The job to include.
   */
  function addEvidenceJobId(jobId: string) {
    setEvidenceJobIds((current) => {
      const selected = current
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean);
      if (!selected.includes(jobId)) {
        selected.push(jobId);
      }
      return selected.join(", ");
    });
  }

  // A figure nobody has asked for is unknown, not zero: the log's come with its export, the queue's with its status.
  const logged = (value: number | string) => model.audit.exported ? value : "unknown";
  const queued = (value: number | string) => model.jobs.asked ? value : "unknown";

  return (
    <div className="admin-panel">
      <section className="admin-section">
        <div className="admin-section-header">
          <h2>Operator</h2>
          <div className="admin-actions">
            <button
              aria-label="Refresh operator status"
              onClick={() => void onLoadOperatorStatus()}
              disabled={auditLoading}
            >
              Status
            </button>
          </div>
        </div>
        <div className="admin-metrics">
          <div><span>Profile</span><strong>{model.operator.deploymentProfile}</strong></div>
          <div><span>Routes</span><strong>{model.operator.routePolicyLabel}</strong></div>
          <div><span>Route inventory</span><strong>{model.operator.routePolicyInventory}</strong></div>
          <div><span>Route audit</span><strong>{model.operator.routePolicyAuditLabel}</strong></div>
          <div><span>Identity</span><strong>{model.operator.identityMode}</strong></div>
          <div><span>EDA CPU</span><strong>{model.operator.edaCpuLimit}</strong></div>
          <div><span>EDA memory</span><strong>{model.operator.edaMemoryLimit}</strong></div>
          <div><span>EDA limits</span><strong>{model.operator.edaLimitSupport}</strong></div>
          <div><span>Job timeout</span><strong>{model.operator.jobTimeout}</strong></div>
          <div><span>Artefact cap</span><strong>{model.operator.jobArtifactLimit}</strong></div>
          <div><span>Login limit</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginLimit}</span></div>
          <div><span>Login window</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginWindow}</span></div>
          <div><span>Login cooldown</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginCooldown}</span></div>
          <div><span>Login buckets</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginActiveBuckets}</span></div>
          <div><span>Login locked</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginLockedBuckets}</span></div>
          <div><span>Max retry</span><span style={{ fontWeight: 700 }}>{model.operator.browserLoginMaxRetryAfter}</span></div>
        </div>
        <StudioReadinessPanel
          model={model.readiness}
          onOpenAdmin={() => void onLoadOperatorStatus()}
          onRefresh={() => void onLoadOperatorStatus()}
          primaryActionLabel="Refresh status"
        />
        <div className="admin-audit-list">
          <div className="admin-audit-row">
            <span>schema</span>
            <strong>{model.operator.schemaVersion}</strong>
            <small>Operator status contract version</small>
          </div>
        </div>
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <h2>Identity</h2>
          <div className="admin-actions">
            <button
              aria-label="Refresh identity accounts"
              onClick={() => void onLoadIdentityServiceAccounts()}
              disabled={auditLoading}
            >
              Accounts
            </button>
          </div>
        </div>
        <div className="admin-audit-list">
          {model.identityAccounts.length === 0 ? (
            <div className="admin-audit-row">
              <span>unknown</span>
              <strong>No persistent accounts loaded</strong>
              <small>Press Accounts to read them; there may be none</small>
            </div>
          ) : model.identityAccounts.map((account) => (
            <form
              key={account.principalId}
              className="admin-audit-row admin-identity-row"
              onSubmit={(event) => { submitIdentityUpdate(event, account); }}
            >
              <span>{account.activeLabel}</span>
              <strong>{account.principalId}</strong>
              <label>
                Roles
                <input
                  aria-label={`${account.principalId} roles`}
                  name="roles"
                  defaultValue={account.rolesText}
                  disabled={auditLoading}
                />
              </label>
              <label>
                <input
                  aria-label={`${account.principalId} active`}
                  name="active"
                  type="checkbox"
                  defaultChecked={account.active}
                  disabled={auditLoading}
                />
                Active
              </label>
              <small>{account.expiresAt ?? "never"}</small>
              <button
                aria-label={`Save ${account.principalId} identity`}
                disabled={auditLoading}
                type="submit"
              >
                Save
              </button>
            </form>
          ))}
          <form
            className="admin-audit-row admin-identity-row"
            onSubmit={submitBrowserUserCreate}
          >
            <span>new</span>
            <strong>Browser user</strong>
            <label>
              Username
              <input
                aria-label="New browser username"
                name="username"
                disabled={auditLoading}
                required
              />
            </label>
            <label>
              Principal
              <input
                aria-label="New browser principal"
                name="principalId"
                disabled={auditLoading}
                required
              />
            </label>
            <label>
              Roles
              <input
                aria-label="New browser roles"
                name="roles"
                defaultValue="studio.viewer"
                disabled={auditLoading}
                required
              />
            </label>
            <label>
              Secret
              <input
                aria-label="New browser secret"
                autoComplete="new-password"
                name="password"
                type="password"
                disabled={auditLoading}
                required
              />
            </label>
            <label>
              <input
                aria-label="New browser active"
                name="active"
                type="checkbox"
                defaultChecked
                disabled={auditLoading}
              />
              Active
            </label>
            <small>pending</small>
            <button
              aria-label="Create browser user"
              disabled={auditLoading}
              type="submit"
            >
              Create
            </button>
          </form>
          {model.identityBrowserUsers.length === 0 ? (
            <div className="admin-audit-row">
              <span>unknown</span>
              <strong>No browser users loaded</strong>
              <small>Press Accounts to read them; there may be none</small>
            </div>
          ) : model.identityBrowserUsers.map((user) => (
            <form
              key={user.username}
              className="admin-audit-row admin-identity-row"
              onSubmit={(event) => { submitBrowserUserUpdate(event, user); }}
            >
              <span>{user.activeLabel}</span>
              <strong>{user.username}</strong>
              <label>
                Roles
                <input
                  aria-label={`${user.username} browser roles`}
                  name="roles"
                  defaultValue={user.rolesText}
                  disabled={auditLoading}
                />
              </label>
              <label>
                <input
                  aria-label={`${user.username} browser active`}
                  name="active"
                  type="checkbox"
                  defaultChecked={user.active}
                  disabled={auditLoading}
                />
                Active
              </label>
              <small>{user.principalId} - {user.expiresAt ?? "never"}</small>
              <label>
                New secret
                <input
                  aria-label={`${user.username} new secret`}
                  autoComplete="new-password"
                  name="newSecret"
                  type="password"
                  disabled={auditLoading}
                />
              </label>
              <button
                aria-label={`Save ${user.username} browser user`}
                disabled={auditLoading}
                type="submit"
              >
                Save
              </button>
            </form>
          ))}
        </div>
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <h2>Audit</h2>
          <div className="admin-actions">
            <button
              aria-label="Refresh audit status"
              onClick={() => void onLoadAuditStatus()}
              disabled={auditLoading}
            >
              Status
            </button>
            <button
              aria-label="Export audit events"
              onClick={() => void onLoadAuditExport()}
              disabled={auditLoading}
            >
              Export
            </button>
          </div>
        </div>
        <div className="admin-metrics">
          <div><span>Sink</span><strong>{model.audit.sinkType}</strong></div>
          <div><span>Health</span><strong>{model.audit.healthLabel}</strong></div>
          <div><span>Events</span><strong>{logged(model.audit.total)}</strong></div>
          <div><span>Denied</span><strong>{logged(model.audit.denied)}</strong></div>
          <div><span>Browser auth</span><span style={{ fontWeight: 700 }}>{logged(model.audit.browserAuth)}</span></div>
          <div><span>Auth allowed</span><span style={{ fontWeight: 700 }}>{logged(model.audit.browserAuthAllowed)}</span></div>
          <div><span>Auth denied</span><span style={{ fontWeight: 700 }}>{logged(model.audit.browserAuthDenied)}</span></div>
          <div><span>Latest auth</span><span style={{ fontWeight: 700 }}>{logged(model.audit.latestBrowserAuthAction ?? "none")}</span></div>
          <div><span>Identity lifecycle</span><span style={{ fontWeight: 700 }}>{logged(model.audit.identityLifecycle)}</span></div>
          <div><span>Identity allowed</span><span style={{ fontWeight: 700 }}>{logged(model.audit.identityLifecycleAllowed)}</span></div>
          <div><span>Identity denied</span><span style={{ fontWeight: 700 }}>{logged(model.audit.identityLifecycleDenied)}</span></div>
          <div><span>Latest identity</span><span style={{ fontWeight: 700 }}>{logged(model.audit.latestIdentityLifecycleAction ?? "none")}</span></div>
        </div>
        {model.audit.error && <div className="admin-warning">{model.audit.error}</div>}
        {model.audit.lastError && <div className="admin-warning">{model.audit.lastError}</div>}
        {model.recentAuditEvents.length > 0 && (
          <div className="admin-audit-list">
            {/* By place: a log written before its events had digests can hold equal events, and a row keeps no state. */}
            {model.recentAuditEvents.map((event, place) => (
              <div key={place} className="admin-audit-row">
                <span>{event.decision}</span>
                <strong>{event.action}</strong>
                <small>{event.principal_id ?? "anonymous"} - {event.reason}</small>
              </div>
            ))}
          </div>
        )}
      </section>

      <AdminAuditArchiveSection
        archive={model.auditArchive}
        auditLoading={auditLoading}
        onCreateAuditArchive={onCreateAuditArchive}
        onLoadAuditArchiveRetention={onLoadAuditArchiveRetention}
        onPurgeAuditArchiveRetention={onPurgeAuditArchiveRetention}
        onRestoreAuditArchive={onRestoreAuditArchive}
        onValidateAuditArchive={onValidateAuditArchive}
      />

      <section className="admin-section">
        <div className="admin-section-header">
          <h2>Jobs</h2>
          <div className="admin-actions">
            <button
              aria-label="Refresh job status"
              onClick={() => void onLoadJobStatus()}
              disabled={auditLoading}
            >
              Status
            </button>
          </div>
        </div>
        <div className="admin-metrics">
          <div><span>Health</span><strong>{model.jobs.healthLabel}</strong></div>
          <div><span>Active</span><strong>{queued(model.jobs.active)}</strong></div>
          <div><span>Waiting</span><strong>{queued(model.jobs.waiting)}</strong></div>
          <div><span>Refused</span><strong>{queued(model.jobs.refused)}</strong></div>
          <div><span>Completed</span><strong>{queued(model.jobs.completed)}</strong></div>
          <div><span>Failed</span><strong>{queued(model.jobs.failed)}</strong></div>
          <div><span>Timed out</span><strong>{queued(model.jobs.timedOut)}</strong></div>
          <div><span>Interrupted</span><strong>{queued(model.jobs.interrupted)}</strong></div>
          <div><span>Unknown outcome</span><strong>{queued(model.jobs.unknownOutcome)}</strong></div>
          <div><span>Unfinished purges</span><strong>{queued(model.jobs.pendingPurges)}</strong></div>
          <div><span>Process</span><strong>{queued(model.jobs.processCount)}</strong></div>
          <div><span>Thread</span><strong>{queued(model.jobs.threadCount)}</strong></div>
        </div>
        <div className="admin-audit-list">
          <div className="admin-audit-row">
            <span>{queued(model.jobs.configured ? "configured" : "unconfigured")}</span>
            <strong>{model.jobs.allowedKinds}</strong>
            <small>
              {model.jobs.asked
                ? "job kinds the local worker manager accepts"
                : "Press Status to ask the local worker manager"}
            </small>
          </div>
          {model.jobs.unreapedWorkers.map((jobId) => (
            <div key={jobId} className="admin-audit-row">
              <span>worker left running</span>
              <strong>{jobId}</strong>
              <small>the job has ended, but its worker had not</small>
            </div>
          ))}
          {model.jobs.recovered.map((job) => (
            <div key={job.jobId} className="admin-audit-row">
              <span>{job.status}</span>
              <strong>{job.jobId}</strong>
              <small>{job.detail}</small>
            </div>
          ))}
          {model.jobs.resourceProfiles.map((profile) => (
            <div key={profile} className="admin-audit-row">
              <span>profile</span>
              <strong>{profile}</strong>
              <small>default timeout, artefact ceiling, and execution model</small>
            </div>
          ))}
          {model.jobRecords.map((job) => (
            <div key={job.jobId} className="admin-audit-row admin-job-row">
              <span>{job.status}</span>
              <strong>{job.kind} - {job.jobId}</strong>
              <small>
                {job.owner} - {job.executionModel} - {job.finishedAt} - {job.artifactCount} artefacts
                {" - "}{job.evidenceArtifactCount} evidence
                {job.error ? ` - ${job.error}` : ""}
              </small>
              <small title={job.artifactPaths}>{job.artifactPaths}</small>
              <button
                aria-label={`Add ${job.jobId} to evidence bundle`}
                disabled={model.evidenceBundle.loading}
                onClick={() => { addEvidenceJobId(job.jobId); }}
                type="button"
              >
                Bundle
              </button>
            </div>
          ))}
        </div>
      </section>

      <section className="admin-section admin-evidence-section">
        <div className="admin-section-header">
          <h2>Evidence</h2>
          <span>{model.evidenceBundle.loading ? "exporting" : "ready"}</span>
        </div>
        <div className="admin-metrics">
          <div><span>Bundle</span><strong>{model.evidenceBundle.bundleId}</strong></div>
          <div><span>Job</span><strong>{model.evidenceBundle.jobId}</strong></div>
          <div><span>Artefacts</span><strong>{model.evidenceBundle.artifactCount}</strong></div>
          <div><span>Entries</span><strong>{model.evidenceBundle.manifestEntryCount}</strong></div>
          <div><span>Types</span><strong>{model.evidenceBundle.entryTypes}</strong></div>
          <div><span>Classes</span><strong>{model.evidenceBundle.evidenceClasses}</strong></div>
          <div><span>Sources</span><strong>{model.evidenceBundle.sourceJobs}</strong></div>
        </div>
        {evidenceInputError !== null && <div className="admin-warning" role="alert">{evidenceInputError}</div>}
        {model.evidenceBundle.error && (
          <div className="admin-warning">{model.evidenceBundle.error}</div>
        )}
        {model.evidenceBundle.entries.length > 0 && (
          <div className="admin-audit-list">
            {model.evidenceBundle.entries.map((entry) => (
              <div
                key={`${entry.index}-${entry.type}-${entry.detail}`}
                className="admin-audit-row admin-manifest-row"
              >
                <span>{entry.type}</span>
                <strong title={entry.source}>{entry.source}</strong>
                <small>{entry.classification} - {entry.detail}</small>
              </div>
            ))}
          </div>
        )}
        {model.evidenceBundle.artifacts.length > 0 && (
          <div className="admin-audit-list">
            {model.evidenceBundle.artifacts.map((artifact) => (
              <div key={artifact.relativePath} className="admin-audit-row admin-artifact-row">
                <span>file</span>
                <strong title={artifact.relativePath}>{artifact.relativePath}</strong>
                <small>{artifact.sizeLabel} - sha {artifact.sha256Label}</small>
                <button
                  aria-label={`Download evidence artefact ${artifact.relativePath}`}
                  disabled={model.evidenceBundle.loading}
                  onClick={() => void onDownloadEvidenceArtifact(artifact.relativePath)}
                  type="button"
                >
                  Download
                </button>
              </div>
            ))}
          </div>
        )}
        <form className="admin-evidence-form" onSubmit={submitEvidenceBundle}>
          <label>
            Project
            <input
              aria-label="Evidence project name"
              name="projectName"
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Job IDs
            <input
              aria-label="Evidence job IDs"
              name="jobIds"
              onChange={(event) => { setEvidenceJobIds(event.currentTarget.value); }}
              value={evidenceJobIds}
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label className="admin-evidence-wide">
            Simulation JSON
            <textarea
              aria-label="Evidence simulation JSON"
              name="simulationResults"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Analysis JSON
            <textarea
              aria-label="Evidence analysis JSON"
              name="analysisResults"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Model Scan JSON
            <textarea
              aria-label="Evidence model-scan JSON"
              name="modelScanResults"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Weight Restore JSON
            <textarea
              aria-label="Evidence weight-restore JSON"
              name="weightRestoreResults"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Weight Restore Attach JSON
            <textarea
              aria-label="Evidence weight-restore attach JSON"
              name="weightRestoreAttachResults"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Flow Run JSON
            <textarea
              aria-label="Evidence default-flow run JSON"
              name="defaultFlowRuns"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label className="admin-evidence-wide">
            Flow Attestation JSON
            <textarea
              aria-label="Evidence default-flow attestation JSON"
              name="defaultFlowAttestations"
              disabled={model.evidenceBundle.loading}
              rows={4}
            />
          </label>
          <label>
            Audit
            <input
              aria-label="Include audit export"
              name="includeAudit"
              type="checkbox"
              defaultChecked
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Limit
            <input
              aria-label="Evidence audit limit"
              name="auditLimit"
              type="number"
              min={1}
              max={1000}
              defaultValue={100}
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Method
            <input
              aria-label="Evidence replay method"
              name="replayMethod"
              placeholder="POST"
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Route
            <input
              aria-label="Evidence replay route"
              name="replayRoute"
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Request SHA
            <input
              aria-label="Evidence request SHA-256"
              name="requestSha256"
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <label>
            Note
            <input
              aria-label="Evidence operator note"
              name="operatorNote"
              disabled={model.evidenceBundle.loading}
            />
          </label>
          <button
            aria-label="Create evidence bundle"
            className="admin-evidence-submit"
            disabled={model.evidenceBundle.loading}
            type="submit"
          >
            Export
          </button>
        </form>
      </section>

      <section className="admin-section">
        <div className="admin-section-header">
          <h2>Capabilities</h2>
          <span>{model.capabilities.healthLabel === "unknown" ? "unknown" : `${model.capabilities.registered} registered`}</span>
        </div>
        <div className="admin-audit-list">
          {!model.capabilities.loaded ? (
            <div className="admin-audit-row">
              <span>unknown</span>
              <strong>No capability registry loaded</strong>
              <small>The service has not said what it can do</small>
            </div>
          ) : model.unhealthyCapabilities.length === 0 ? (
            <div className="admin-audit-row">
              <span>ready</span>
              <strong>All registered capabilities healthy</strong>
              <small>Capability registry loaded from backend contract</small>
            </div>
          ) : model.unhealthyCapabilities.map((capability) => (
            <div key={capability.capability_id} className="admin-audit-row">
              <span>{capability.status}</span>
              <strong>{capability.title}</strong>
              <small>{capability.message}</small>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
