// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Help dialog for the keyboard shortcuts

import { useEffect, useRef } from "react";

import { allowsCharacterShortcut, hasOpenModal, isTextEntryTarget } from "../workbenchKeyboard";

const SHORTCUTS = [
  ["Space", "Run simulation"],
  ["1", "Trace view"],
  ["2", "Phase plane"],
  ["3", "f-I curve"],
  ["4", "Bifurcation"],
  ["5", "Sensitivity"],
  ["← →", "Previous / next view (in the view switcher)"],
  ["Home End", "First / last view (in the view switcher)"],
  ["Scroll", "Zoom trace (time axis)"],
  ["Drag", "Pan trace"],
  ["Dbl-click", "Reset zoom"],
  ["?", "Toggle this help"],
];

/**
 * The native shortcut help. Its dialog owns focus and Escape while it is on top.
 *
 * @returns The overlay.
 */
export default function KeyboardHelp() {
  const dialog = useRef<HTMLDialogElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const panel = dialog.current;
      if (panel === null || event.defaultPrevented || !allowsCharacterShortcut(event)) return;
      if (event.key === "Tab" && panel.open && !hasOpenModal(panel.ownerDocument, panel)) {
        event.preventDefault();
        closeButton.current?.focus();
        return;
      }
      if (event.key !== "?" && event.key !== "/") return;
      if (event.repeat || hasOpenModal(panel.ownerDocument) || isTextEntryTarget(event.target)) return;
      event.preventDefault();
      panel.showModal();
      closeButton.current?.focus();
    };
    window.addEventListener("keydown", handler);
    return () => { window.removeEventListener("keydown", handler); };
  }, []);

  return (
    <dialog ref={dialog} className="keyboard-help" aria-modal="true"
      aria-labelledby="keyboard-help-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) event.currentTarget.close();
      }}
      onKeyDown={(event) => {
        if ((event.key === "?" || event.key === "/") && allowsCharacterShortcut(event.nativeEvent)) {
          event.preventDefault();
          if (!event.repeat) event.currentTarget.close();
        }
      }}>
      <div className="keyboard-help-panel">
        <h2 id="keyboard-help-title" style={{ fontSize: 13, fontWeight: 600, marginBottom: 12, color: "var(--text-primary)" }}>
          Keyboard shortcuts
        </h2>
        {SHORTCUTS.map(([key, desc]) => (
          <div key={key} style={{
            display: "flex", justifyContent: "space-between", gap: 16,
            padding: "3px 0", fontSize: "var(--fs-body)",
          }}>
            <kbd style={{
              background: "var(--bg-tertiary)", border: "1px solid var(--border)",
              borderRadius: 3, padding: "1px 6px", fontFamily: "var(--font-mono)",
              fontSize: "var(--fs-body)", color: "var(--accent)",
            }}>{key}</kbd>
            <span style={{ color: "var(--text-secondary)" }}>{desc}</span>
          </div>
        ))}
        <div style={{ marginTop: 8, fontSize: "var(--fs-meta)", color: "var(--text-muted)", textAlign: "center" }}>
          Press ? or Esc to close
        </div>
        <div className="text-prompt-actions">
          <button ref={closeButton} type="button" className="btn-simulate btn btn--ghost"
            onClick={() => { dialog.current?.close(); }}>
            Close keyboard shortcuts
          </button>
        </div>
      </div>
    </dialog>
  );
}
