// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useState, type SyntheticEvent } from "react";

import { formText } from "../adminFormParsers";
import type { AdminAuditArchiveModel } from "../adminShell";

/** What the quarantine-archive section needs to show and act on archives. */
export interface AdminAuditArchiveSectionProps {
  auditLoading: boolean;
  archive: AdminAuditArchiveModel;
  onCreateAuditArchive: (limit: number) => Promise<void>;
  onLoadAuditArchiveRetention: (retainLatest: number) => Promise<void>;
  onPurgeAuditArchiveRetention: (retainLatest: number, reviewedJobIds: readonly string[]) => Promise<void>;
  onRestoreAuditArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
  onValidateAuditArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
}

/**
 * The admin controls for quarantined audit records.
 *
 * Creating, validating, restoring and purging are four separate submissions
 * rather than one form, because each is a different decision about records the
 * audit log could not accept, and a purge is irreversible.
 *
 * @param props - The archive state and the actions to invoke.
 * @returns The section.
 */
export default function AdminAuditArchiveSection({
  archive,
  auditLoading,
  onCreateAuditArchive,
  onLoadAuditArchiveRetention,
  onPurgeAuditArchiveRetention,
  onRestoreAuditArchive,
  onValidateAuditArchive,
}: AdminAuditArchiveSectionProps) {
  const [retainLatest, setRetainLatest] = useState(String(archive.retainLatest));
  const [archiveJson, setArchiveJson] = useState("");
  const [manifestJson, setManifestJson] = useState("");
  const [restoreInputError, setRestoreInputError] = useState<string | null>(null);
  // A plan is for one number. With another in the field, the reader has not seen what a purge would take.
  const reviewed = Number(retainLatest) === archive.retainLatest;

  /**
   * Read a count from the form, clamped to what the server will accept.
   *
   * @param value - The field's value.
   * @param fallback - What to use when it is empty or not a number.
   * @returns A whole number between 1 and 1000.
   */
  function boundedInteger(value: FormDataEntryValue | null, fallback: number): number {
    const text = formText(value).trim();
    const parsed = Number(text);
    if (text === "" || !Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(Math.max(Math.trunc(parsed), 1), 1000);
  }

  /**
   * Archive the quarantined records, up to the requested limit.
   *
   * @param event - The submission.
   */
  function submitArchive(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    void onCreateAuditArchive(boundedInteger(form.get("archiveLimit"), 100));
  }

  /**
   * Ask what a purge would remove, without removing anything.
   *
   * @param event - The submission.
   */
  function submitRetention(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const nextRetainLatest = boundedInteger(form.get("retainLatest"), archive.retainLatest);
    setRetainLatest(String(nextRetainLatest));
    void onLoadAuditArchiveRetention(nextRetainLatest);
  }

  /**
   * Carry out the purge the retention plan describes.
   *
   * The number is the plan's own, never the one in the field, and the archives
   * are named one by one: a purge cannot be undone, and the plan is what the
   * reader has seen. The service leaves alone what became a candidate since.
   *
   * @param event - The submission.
   */
  function submitPurge(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    void onPurgeAuditArchiveRetention(archive.retainLatest, archive.purgeJobIds);
  }

  /**
   * Read a pasted JSON object, reporting where it was not one.
   *
   * The label is the field's own name, so a malformed archive and a malformed
   * manifest do not produce the same message.
   *
   * @param value - The pasted text.
   * @param label - The field's name, for the message.
   * @returns The object, or `null` when the text was not one.
   */
  function parseObjectJson(value: string, label: string): Record<string, unknown> | null {
    const text = value.trim();
    if (text.length === 0) {
      setRestoreInputError(`${label} is required`);
      return null;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      setRestoreInputError(`${label} must be valid JSON`);
      return null;
    }
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      setRestoreInputError(`${label} must be a JSON object`);
      return null;
    }
    return parsed as Record<string, unknown>;
  }

  /**
   * Read the archive and its manifest out of the form.
   *
   * @returns The pair, with `null` for whichever could not be read.
   */
  function archiveRestorePayload(): {
    archivePayload: Record<string, unknown>;
    manifestPayload: Record<string, unknown> | null;
  } | null {
    setRestoreInputError(null);
    const archivePayload = parseObjectJson(archiveJson, "Audit archive JSON");
    if (archivePayload === null) {
      return null;
    }
    let manifestPayload: Record<string, unknown> | null = null;
    if (manifestJson.trim().length > 0) {
      manifestPayload = parseObjectJson(manifestJson, "Audit archive manifest JSON");
      if (manifestPayload === null) {
        return null;
      }
    }
    return { archivePayload, manifestPayload };
  }

  /**
   * Check an archive against its manifest without restoring it.
   *
   * @param event - The submission.
   */
  function submitValidation(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const payload = archiveRestorePayload();
    if (payload !== null) {
      void onValidateAuditArchive(payload.archivePayload, payload.manifestPayload);
    }
  }

  /**
   * Put an archive's records back into the live audit log.
   *
   * @param event - The submission.
   */
  function submitRestore(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    const payload = archiveRestorePayload();
    if (payload !== null) {
      void onRestoreAuditArchive(payload.archivePayload, payload.manifestPayload);
    }
  }

  return (
    <section className="admin-section">
      <div className="admin-section-header">
        <h2>Audit archive</h2>
        <span>{archive.archiveCount} archives</span>
      </div>
      <div className="admin-metrics">
        <div><span>Latest archive</span><strong>{archive.archiveId}</strong></div>
        <div><span>Archived rows</span><strong>{archive.archivedEventCount}</strong></div>
        <div><span>Archive artefacts</span><strong>{archive.artifactCount}</strong></div>
        <div><span>Reasons</span><strong>{archive.reasonCounts}</strong></div>
        <div><span>Retain</span><strong>{archive.retainCount}</strong></div>
        <div><span>Prune candidates</span><strong>{archive.pruneCandidateCount}</strong></div>
        <div><span>Skipped</span><strong>{archive.skippedRecordCount}</strong></div>
        <div><span>Last purge</span><strong>{archive.lastPurge}</strong></div>
        <div><span>Validation</span><strong>{archive.validationStatus}</strong></div>
        <div><span>Validation archive</span><strong>{archive.validationArchiveId}</strong></div>
        <div><span>Restore archive</span><strong>{archive.restoreArchiveId}</strong></div>
        <div><span>Restore artefacts</span><strong>{archive.restoreArtifactCount}</strong></div>
        <div><span>Restore rows</span><strong>{archive.restoreRows}</strong></div>
        <div><span>Restore job</span><strong>{archive.restoreJobId}</strong></div>
      </div>
      {archive.error && <div className="admin-warning" role="alert">{archive.error}</div>}
      {restoreInputError !== null && <div className="admin-warning" role="alert">{restoreInputError}</div>}
      {archive.validationErrors !== "none" && (
        <div className="admin-warning" role="alert">{archive.validationErrors}</div>
      )}
      {archive.validationWarnings !== "none" && (
        <div className="admin-warning" role="alert">{archive.validationWarnings}</div>
      )}
      {archive.notPurged.map(({ jobId, message }) => (
        <div key={jobId} className="admin-warning" role="alert">{message}</div>
      ))}
      <div className="admin-audit-list">
        {archive.listedEntries.length === 0 ? (
          <div className="admin-audit-row">
            <span>unavailable</span>
            <strong>No archive retention inventory loaded</strong>
            <small>review retention before executing a purge</small>
          </div>
        ) : archive.listedEntries.map((entry) => (
          <div key={entry.jobId} className="admin-audit-row">
            <span>{entry.disposition}</span>
            <strong>{entry.archiveId}</strong>
            <small>
              {entry.jobId} - {entry.eventCount} rows - {entry.retainedEventCount} retained -
              {" "}{entry.finishedAt}
            </small>
          </div>
        ))}
        {archive.unlistedCount > 0 && <small>{`Kept and not listed: ${archive.unlistedCount}`}</small>}
      </div>
      <form className="admin-evidence-form" onSubmit={submitArchive}>
        <label>
          Archive limit
          <input
            aria-label="Audit archive limit"
            defaultValue={100}
            disabled={auditLoading}
            max={1000}
            min={1}
            name="archiveLimit"
            type="number"
          />
        </label>
        <button
          aria-label="Create audit quarantine archive"
          disabled={auditLoading}
          type="submit"
        >
          Archive
        </button>
      </form>
      <form className="admin-evidence-form" onSubmit={submitRetention}>
        <label>
          Retain latest
          <input
            aria-label="Audit archive retain latest"
            disabled={auditLoading}
            max={1000}
            min={1}
            name="retainLatest"
            onChange={(event) => { setRetainLatest(event.currentTarget.value); }}
            type="number"
            value={retainLatest}
          />
        </label>
        <button
          aria-label="Review audit archive retention"
          disabled={auditLoading}
          type="submit"
        >
          Review
        </button>
      </form>
      <form className="admin-evidence-form" onSubmit={submitPurge}>
        <button
          aria-label="Purge audit archive prune candidates"
          disabled={auditLoading || archive.pruneCandidateCount === 0 || !reviewed}
          type="submit"
        >
          Purge
        </button>
        {archive.pruneCandidateCount > 0 && !reviewed && (
          <small role="status">
            {`The reviewed plan keeps the latest ${archive.retainLatest}. Review again before a purge.`}
          </small>
        )}
        {archive.pruneCandidateCount > archive.purgeJobIds.length && (
          <small>{`One purge takes the ${archive.purgeJobIds.length} oldest of the ${archive.pruneCandidateCount} candidates.`}</small>
        )}
      </form>
      <form className="admin-evidence-form" onSubmit={submitValidation}>
        <label>
          Audit archive JSON
          <textarea
            aria-label="Audit archive JSON"
            disabled={auditLoading}
            name="archiveJson"
            onChange={(event) => { setArchiveJson(event.currentTarget.value); }}
            rows={8}
            value={archiveJson}
          />
        </label>
        <label>
          Audit archive manifest JSON
          <textarea
            aria-label="Audit archive manifest JSON"
            disabled={auditLoading}
            name="manifestJson"
            onChange={(event) => { setManifestJson(event.currentTarget.value); }}
            rows={6}
            value={manifestJson}
          />
        </label>
        <button
          aria-label="Validate audit archive restore payload"
          disabled={auditLoading}
          type="submit"
        >
          Validate
        </button>
      </form>
      <form className="admin-evidence-form" onSubmit={submitRestore}>
        <button
          aria-label="Materialize audit archive restore"
          disabled={auditLoading}
          type="submit"
        >
          Restore
        </button>
      </form>
    </section>
  );
}
