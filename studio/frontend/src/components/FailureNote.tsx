// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — says why a part of a panel is not there

/**
 * Say why a part of a panel is not there.
 *
 * @param props - What could not be done, and why.
 * @param props.what - The sentence that names the part.
 * @param props.reason - The reason, or null while nothing has failed.
 * @returns The note, or nothing.
 */
export default function FailureNote({ what, reason }: { what: string; reason: string | null }) {
  if (reason === null) return null;
  return (
    <p role="alert" style={{ fontSize: "var(--fs-body)", color: "var(--warning)", margin: "4px 0" }}>
      {what} Reason: {reason}
    </p>
  );
}
