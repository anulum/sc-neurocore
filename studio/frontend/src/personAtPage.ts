// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — whose requests the page is still working on

/**
 * Tell whether the page is still that of the person who asked for something.
 *
 * The service can answer after that person has asked to sign out, and even when another one is at the
 * page. This is the one place that knows a sign-out has begun: whatever waits for the service, a list,
 * a project or a file to save, notes here who asks and looks again when the answer has come.
 */

/** Changes with every sign-out, when it begins; until it ends, nobody is noted. */
let signOuts = 0;
/** Whether the person at the page is on the way out. */
let leaving = false;

/** A sign-out begins: what the person has asked for until now, and asks for until it ends, is for nobody any more. */
export function signOutBegins(): void {
  signOuts += 1;
  leaving = true;
}

/** The sign-out has ended, whether the service has confirmed it or not. */
export function signOutEnds(): void {
  leaving = false;
}

/**
 * Note who asks now.
 *
 * @returns Tells whether the page is still that person's; never for one who is on the way out.
 */
export function askedNow(): () => boolean {
  if (leaving) return () => false;
  const asker = signOuts;
  return () => signOuts === asker;
}

/**
 * Ask the service for something, and use the answer only for the person who asked.
 *
 * @param ask - Makes the request.
 * @param use - Uses what came.
 * @param refuse - Says why nothing came, or why it could not be used.
 */
export async function forWhoAsked<Made>(
  ask: () => Promise<Made>, use: (made: Made) => void, refuse: (failure: unknown) => void,
): Promise<void> {
  const theirs = askedNow();
  try {
    const made = await ask();
    if (theirs()) use(made);
  } catch (failure) {
    if (theirs()) refuse(failure);
  }
}
