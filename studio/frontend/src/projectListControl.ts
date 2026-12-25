// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The look of a list entry that is a button

/** A project-list control drawn as the text it replaced, but a real button. */
export const projectListControl = {
  background: "transparent", border: "none", color: "var(--text-secondary)",
  cursor: "pointer", fontSize: "var(--fs-body)", padding: 0, textAlign: "left" as const,
};
