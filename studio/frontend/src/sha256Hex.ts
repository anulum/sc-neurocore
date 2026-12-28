// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — SHA-256 digests of the page, and why a page over plain http has none

/**
 * Compute the SHA-256 digest of some bytes.
 *
 * @param bytes - The bytes.
 * @returns The digest, as lower-case hexadecimal.
 * @throws {Error} When the browser computes no digests for this page, in words for the person at it.
 */
export async function sha256Hex(bytes: BufferSource): Promise<string> {
  if (!("subtle" in crypto)) {
    throw new Error("This needs a checksum, which the browser computes only for a page that came over https or from this machine. Open the Studio that way.");
  }
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
