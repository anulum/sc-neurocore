// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the deleted projects that can be brought back

import type { DeletedProjectSummary } from "../api/client";

/** One deleted project in the words a reader tells it apart by. */
interface DeletedProject {
  token: string;
  label: string;
}

/**
 * Name every deleted project so that no two of them read alike.
 *
 * A name can be deleted, used again and deleted again. The time of the deletion
 * tells such projects apart, and where it is the same or unknown, so does their
 * place among those of that name and time.
 *
 * @param projects - The deleted projects, newest first as the service lists them.
 * @returns A label for each, in the same order.
 */
function labelled(projects: readonly DeletedProjectSummary[]): DeletedProject[] {
  const named = projects.map(({ deleted_at: at, name, token }) => ({
    token,
    label: `${name}, deleted ${at === null ? "at an unknown time" : `${new Date(at * 1000).toISOString().replace("T", " ").slice(0, 19)} UTC`}`,
  }));
  return named.map(({ token, label }, index) => {
    const alike = named.filter((other) => other.label === label);
    if (alike.length === 1) return { token, label };
    const place = named.slice(0, index + 1).filter((other) => other.label === label).length;
    return { token, label: `${label} (${String(place)} of ${String(alike.length)})` };
  });
}

/**
 * The deleted projects, each with the control that brings it back.
 *
 * @param props - The projects, and what to do with the token of the chosen one.
 * @returns The list.
 */
export default function DeletedProjects({ projects, restore }: {
  projects: readonly DeletedProjectSummary[]; restore: (token: string) => void;
}) {
  return (
    <div style={{ maxHeight: 60, overflowY: "auto", marginTop: 4 }}>
      <div style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)" }}>Deleted (restorable)</div>
      {labelled(projects).map(({ token, label }) => (
        <div key={token} style={{
          display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 6,
          fontSize: "var(--fs-body)", padding: "1px 4px", color: "var(--text-secondary)",
        }}>
          <span style={{ overflowWrap: "anywhere", minWidth: 0 }}>{label}</span>
          <button type="button" aria-label={`Restore ${label}`}
            style={{ background: "transparent", border: "none", color: "var(--text-muted)", cursor: "pointer", fontSize: "var(--fs-body)", padding: 0 }}
            onClick={() => { restore(token); }}>restore</button>
        </div>
      ))}
    </div>
  );
}
