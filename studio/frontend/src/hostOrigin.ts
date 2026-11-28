// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — strict host origin resolution for parent postMessage channels

/**
 * Parse a candidate URL or origin and accept only concrete HTTP(S) origins.
 *
 * Rejects wildcard ``"*"``, opaque ``"null"``, non-HTTP(S) schemes, and
 * malformed strings so bridge messages never target an unconstrained receiver.
 *
 * @param candidate - Configured origin, ancestor origin, referrer, or location origin.
 * @returns Normalised ``scheme://host[:port]`` origin, or ``null`` when invalid.
 */
export function parseAllowedHostOrigin(candidate: string | null | undefined): string | null {
  if (typeof candidate !== "string") return null;
  const trimmed = candidate.trim();
  if (trimmed === "" || trimmed === "*" || trimmed === "null") return null;
  try {
    const parsed = new URL(trimmed);
    if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || parsed.origin === "null") {
      return null;
    }
    return parsed.origin;
  } catch {
    return null;
  }
}

/**
 * Read the immediate ancestor origin when the browser exposes ``ancestorOrigins``.
 *
 * @returns Immediate parent origin string, or ``null`` when unavailable.
 */
function firstAncestorOrigin(): string | undefined {
  const ancestors = Reflect.get(window.location, "ancestorOrigins") as
    | ArrayLike<string>
    | undefined;
  return ancestors && ancestors.length > 0 ? ancestors[0] : undefined;
}

/**
 * Resolve the concrete parent origin for federated ``postMessage`` exchanges.
 *
 * Checks explicit caller configuration, the document ``data-host-origin``
 * attribute, browser ``location.ancestorOrigins[0]``, ``document.referrer``,
 * and same-origin ``window.location.origin`` in order, failing closed with
 * ``null`` when no explicit HTTP(S) host origin is available.
 *
 * @param explicitOrigin - Optional caller-supplied host origin override.
 * @returns Concrete HTTP(S) target origin, or ``null`` when unavailable.
 */
export function resolveHostOrigin(explicitOrigin?: string): string | null {
  const candidates: (string | null | undefined)[] = [
    explicitOrigin,
    document.documentElement.dataset.hostOrigin,
    firstAncestorOrigin(),
    document.referrer,
    window.location.origin,
  ];
  for (const candidate of candidates) {
    const origin = parseAllowedHostOrigin(candidate);
    if (origin !== null) return origin;
  }
  return null;
}
