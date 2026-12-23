// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what is wrong with the audit log, in words

/** The faults that the service names itself. A digest of every record holds the one before it, so both kinds of change show. */
const FAULTS: ReadonlyMap<string, string> = new Map(Object.entries({
  AuditPathIsDirectory: "The audit log cannot be written: a folder stands where its file should be.",
  AuditParentIsNotDirectory: "The audit log cannot be written: a file stands where its folder should be.",
  AuditExportInvalidRow: "The audit log holds a line that is not a record.",
  AuditExportInvalidJson: "The audit log holds a line that cannot be read.",
  AuditLastRowUnreadable: "The last line of the audit log cannot be read, so the service cannot add another record.",
  AuditLogBusy: "The audit log was in use for too long, so the service gave up waiting for it.",
  AuditLogLockUnavailable: "The service cannot keep other processes from writing to the audit log at the same time.",
  AuditIntegrityHashMismatch: "A record of the audit log does not fit its own digest: it was changed or damaged after it was written.",
  AuditIntegrityChainMismatch: "The records of the audit log do not follow one another: at least one was removed, added or moved.",
  AuditIntegrityMissingHash: "The audit log holds records without a digest, so nobody can tell whether they were changed.",
}));

/**
 * Say in words what is wrong with the audit log.
 *
 * @param fault - The name the service gives: one of its own, or the class of an error of the operating system.
 * @returns The sentence; a fault that this page does not know is named in it.
 */
export function auditFaultText(fault: string): string {
  return FAULTS.get(fault) ?? `The service could not read or write its audit log (${fault}).`;
}
