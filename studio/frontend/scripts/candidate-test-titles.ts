// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Keep one unambiguous JUnit name for each candidate or graph case

import { beforeEach } from "vitest";

// This setup runs separately in each file. A retry of the same test keeps
// its id. A second case with the same suite path and title is ambiguous in JUnit.
const cases = new Map<string, string>();
beforeEach(({ task }) => {
  const title = task.fullTestName;
  const previous = cases.get(title);
  if (previous !== undefined && previous !== task.id) {
    throw new Error(`Duplicate test title in ${task.file.name}: ${title.slice(0, 200)}`);
  }
  cases.set(title, task.id);
});
