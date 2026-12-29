// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio browser artefact download helper

/**
 * Handing a file to the browser to save.
 *
 * The anchor is placed in the document for the click, as browsers expect of a
 * download link, and taken out again in a `finally`; the object URL is revoked
 * likewise, so a click handler that throws still releases the blob rather than
 * leaking it for the life of the document.
 */

/**
 * Name the file a server artefact is saved as.
 *
 * @param relativePath - The artefact's path on the server.
 * @returns Its last path segment, or a generic name when the path has no
 *   segments -- a file must be saved under some name.
 */
export function artefactDownloadName(relativePath: string): string {
  return relativePath.split("/").filter(Boolean).pop() ?? "studio-artefact";
}

/**
 * Click a download link.
 *
 * The link is in the document for the click alone, also when a click handler throws.
 *
 * @param href - Where the content is: an object URL or a data URL.
 * @param filename - The name the file is saved under.
 */
export function clickDownloadLink(href: string, filename: string): void {
  const anchor = document.createElement("a");
  try {
    anchor.href = href;
    anchor.download = filename;
    document.body.append(anchor);
    anchor.click();
  } finally {
    anchor.remove();
  }
}

/**
 * Save a payload to the reader's disk.
 *
 * @param payload - The bytes.
 * @param relativePath - The artefact's path, which names the file.
 */
export function downloadBrowserArtefact(payload: Blob, relativePath: string): void {
  const url = URL.createObjectURL(payload);
  try {
    clickDownloadLink(url, artefactDownloadName(relativePath));
  } finally {
    URL.revokeObjectURL(url);
  }
}
