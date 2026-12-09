// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — documentation site: keyboard access to tables wider than the page (WCAG 2.1.1)

// A table wider than its column scrolls inside its wrapper; a keyboard user can only scroll it once the
// wrapper can take focus. Each overflowing wrapper becomes a focusable, named region on every page load,
// including the theme's instant navigation (document$).
document$.subscribe(() => {
  for (const region of document.querySelectorAll(".md-typeset__scrollwrap")) {
    if (region.scrollWidth > region.clientWidth && !region.hasAttribute("tabindex")) {
      region.tabIndex = 0;
      region.setAttribute("role", "region");
      region.setAttribute("aria-label", "Scrollable table");
    }
  }
});
