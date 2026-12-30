// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browser session persistence feedback

import type { StudioSessionWriteResult } from "../studioSessionEntries";

/**
 * Tell the reader whether the browser holds what the list of sessions shows.
 *
 * @param props - The outcome of the last change, if there was one, and whether a session stands on this page alone.
 * @returns An accessible message, or nothing before the first change.
 */
export default function SessionStorageStatus({ result, pageOnly }: {
  result: StudioSessionWriteResult | null;
  pageOnly: boolean;
}) {
  if (result === null) return null;
  const saved = result.status === "ok";
  return (
    <p role={saved ? "status" : "alert"} data-testid="session-storage-status"
      style={{ fontSize: "var(--fs-body)", color: saved ? "var(--text-secondary)" : "var(--warning)" }}>
      {saved ? "Session changes saved in this browser." : (
        <>{result.message}{pageOnly && <> A session marked “this page only” is lost when the page is reloaded.
          {" "}Studio tries to store it again at the next change to the sessions.</>}
          {!result.captureFailed && <> Save a server project to keep a separate copy of the current experiment.</>}</>
      )}
    </p>
  );
}
