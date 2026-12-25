// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Leaving the page to the next person

/**
 * Leaving the page to the next person.
 *
 * What a person worked on is held by the store, by the panels themselves, by requests still on
 * their way and by this tab's session storage. A page that is loaded afresh holds none of it, so a
 * sign-out ends in one instead of asking every part to forget.
 */

/** Tells the next page that it follows a sign-out. It holds the reason of one the service did not confirm, or nothing. */
const SIGNED_OUT_KEY = "sc-neurocore-studio-signed-out";

/** Stands for a reason that found no room in the tab. */
const NO_ROOM = "?";

/** What the next page says when the service did not confirm the sign-out. */
const UNCONFIRMED = "This page has signed out, but the service did not confirm it";

/** Everything the Studio keeps in this tab's session storage begins with one of these. */
const OWN_KEYS = ["sc-neurocore-", "sc-studio-"];

/** Remove everything the Studio keeps in this tab's session storage, and nothing of anybody else. */
function forgetTab(): void {
  for (const key of Object.keys(sessionStorage)) {
    if (OWN_KEYS.some((prefix) => key.startsWith(prefix))) sessionStorage.removeItem(key);
  }
}

/**
 * Load the Studio afresh, without anything this tab remembers of the work.
 *
 * The address keeps no fragment, because a share link carries an experiment in it. The page takes
 * the place of the one before in the history, so the browser's Back button does not return to it.
 * The way out comes first: the browser follows it once this call is over, also when the tab's
 * storage has no room left for the mark. The mark comes before its reason: it is shorter than any
 * receipt, so where a late answer still finds room for one, the next page knows that it has to go.
 *
 * @param refusal - Why the service did not confirm the sign-out, or `null` when it did.
 */
export function openFreshPage(refusal: string | null): void {
  window.location.replace(window.location.pathname + window.location.search);
  forgetTab();
  sessionStorage.setItem(SIGNED_OUT_KEY, refusal === null ? "" : NO_ROOM);
  if (refusal === null) return;
  try { sessionStorage.setItem(SIGNED_OUT_KEY, `${UNCONFIRMED}: ${refusal}`); }
  catch { /* The short mark stays, and the next page says that there was no confirmation. */ }
}

/**
 * Begin a page that may follow a sign-out.
 *
 * The page before went on running until this one arrived, so an answer could still have stored its
 * receipt in the tab. That is removed as well, together with the mark: a reload is an ordinary start.
 * Starting does not depend on the storage: whoever has none has not signed out here either.
 *
 * @returns What there is to say about the sign-out, or `null`.
 */
export function beginPage(): string | null {
  let notice: string | null;
  try { notice = sessionStorage.getItem(SIGNED_OUT_KEY); }
  catch { return null; }
  if (notice === null) return null;
  forgetTab();
  if (notice === "") return null;
  return notice === NO_ROOM ? `${UNCONFIRMED}.` : notice;
}
