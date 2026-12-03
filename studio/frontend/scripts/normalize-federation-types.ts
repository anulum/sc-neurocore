// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reproducible federation declaration archive

/** Give generated declarations a stable ZIP representation across independent builds. */
import AdmZip from "adm-zip";
import { resolve } from "node:path";

const archiveName = process.argv[2];
if (!archiveName) {
  throw new Error("Provide the generated federation types ZIP path.");
}
const archivePath = resolve(archiveName);
const archive = new AdmZip(archivePath);
// The library's default ordering folds case. Use the full UTF-8 name so files
// such as Panel.d.ts and panel.d.ts keep a deterministic order.
const output = new AdmZip({ noSort: true });
output.addZipComment(archive.getZipComment());
const entries = archive.getEntries().sort((left, right) => left.rawEntryName.compare(right.rawEntryName));
for (const entry of entries) {
  const stored = output.addFile(entry.entryName, entry.getData(), entry.comment, entry.isDirectory ? 0o755 : 0o644);
  // ZIP uses local calendar fields, so local midnight yields the same DOS date.
  stored.header.time = new Date(1980, 0, 1);
}
output.writeZip(archivePath);
