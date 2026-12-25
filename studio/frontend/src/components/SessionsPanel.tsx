// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The sessions that this browser keeps

import { useEffect } from "react";

import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { projectListControl } from "../projectListControl";
import { useStudioStore } from "../stores/studio";
import type { StudioSavedSession } from "../studioSessionEntries";
import SessionStorageStatus from "./SessionStorageStatus";

/**
 * What the list calls a session.
 *
 * Two tabs can have saved one name. The time then says which session a control means.
 *
 * @param session - The session.
 * @param sessions - All sessions on view.
 * @returns The name, with the time where another one has the same name, and a mark when it stands on this page alone.
 */
function sessionLabel(session: StudioSavedSession, sessions: StudioSavedSession[]): string {
  const { name, savedAt, pageOnly } = session;
  const shared = sessions.some((other) => other !== session && other.name === name);
  const time = shared && savedAt !== null ? `, ${new Date(savedAt).toLocaleString()}` : "";
  return `${name}${time}${pageOnly ? ", this page only" : ""}`;
}

/**
 * The saved sessions: save, open and delete them, and deal with those that cannot be read.
 *
 * The list follows the other tabs of this browser. Each one tells the rest when it
 * changes the storage, and the list is read again then.
 *
 * @param props - How to ask for the name of a new session.
 * @returns The section of the side panel.
 */
export default function SessionsPanel({ onSave }: { onSave: () => void }) {
  const {
    savedSessions, unreadSessions, sessionWriteResult,
    loadSession, deleteSession, refreshSessions, removeUnreadSessions,
  } = useStudioStore();
  useEffect(() => {
    window.addEventListener("storage", refreshSessions);
    return () => { window.removeEventListener("storage", refreshSessions); };
  }, [refreshSessions]);
  const download = () => {
    const text = unreadSessions.map((entry) => entry.text).join("\n");
    downloadBrowserArtefact(new Blob([text], { type: "text/plain" }), "unread-sessions.txt");
  };
  const muted = { ...projectListControl, color: "var(--text-muted)" };
  return (
    <div className="panel-section">
      <h2 className="panel-header">Sessions</h2>
      <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
        <button aria-label="Save session" onClick={onSave} style={{
          fontSize: "var(--fs-body)", padding: "2px 6px", background: "var(--bg-tertiary)",
          color: "var(--text-secondary)", border: "1px solid var(--control-border)",
          borderRadius: 3, cursor: "pointer",
        }}>Save</button>
      </div>
      <SessionStorageStatus result={sessionWriteResult} pageOnly={savedSessions.some(({ pageOnly }) => pageOnly)} />
      {savedSessions.length > 0 && (
        <div style={{ maxHeight: 60, overflowY: "auto" }}>
          {savedSessions.map((session) => {
            const label = sessionLabel(session, savedSessions);
            return (
              <div key={session.id} style={{
                display: "flex", justifyContent: "space-between", fontSize: "var(--fs-body)",
                padding: "1px 4px", color: "var(--text-secondary)",
              }}>
                {/* Buttons, as for projects: a session is opened and deleted
                    by keyboard too, and each control names its session. */}
                <button type="button" style={projectListControl} aria-label={`Open session ${label}`}
                  onClick={() => { loadSession(session.id); }}>{label}</button>
                <button type="button" style={muted} aria-label={`Delete session ${label}`}
                  onClick={() => { deleteSession(session.id); }}>x</button>
              </div>
            );
          })}
        </div>
      )}
      {unreadSessions.length > 0 && (
        <div role="group" aria-label="Unreadable sessions"
          style={{ fontSize: "var(--fs-body)", color: "var(--warning)" }}>
          <p>
            {unreadSessions.length === 1 ? "One stored session" : `${String(unreadSessions.length)} stored sessions`}
            {" "}cannot be read. Studio leaves the stored text as it is until you remove it.
          </p>
          <button type="button" style={projectListControl} onClick={download}>Download the text</button>
          {" · "}
          <button type="button" style={muted} onClick={removeUnreadSessions}>Remove from this browser</button>
        </div>
      )}
    </div>
  );
}
