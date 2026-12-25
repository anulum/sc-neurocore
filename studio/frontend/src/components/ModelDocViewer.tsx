// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useEffect, useState } from "react";
import { fetchModelDoc, StudioRequestError } from "../api/client";
import { failureText } from "../failureText";
import { useStudioStore } from "../stores/studio";

/** What is known about a model's reference page. */
type DocState =
  | { status: "loading" }
  | { status: "ready"; markdown: string }
  | { status: "absent" }
  | { status: "failed"; reason: string };

const line = { fontSize: "var(--fs-body)", color: "var(--text-muted)" };

/**
 * Render a model document's Markdown.
 *
 * @param props - The document and its model.
 * @param props.name - The model's name.
 * @param props.markdown - The document text.
 * @returns The rendered document, which the keyboard can scroll.
 */
export function ModelDocMarkdown({ name, markdown }: { name: string; markdown: string }) {
  return (
    <pre
      role="region"
      aria-label={`Reference documentation of ${name}`}
      tabIndex={0}
      style={{
        maxHeight: 320, overflowY: "auto", margin: 0, padding: 8,
        fontSize: "var(--fs-body)", lineHeight: 1.5, whiteSpace: "pre-wrap", wordBreak: "break-word",
        background: "var(--bg-primary)", color: "var(--text-secondary)",
        border: "1px solid var(--border)", borderRadius: "var(--radius)",
        fontFamily: "var(--font-mono)",
      }}
    >
      {markdown}
    </pre>
  );
}

/**
 * Load one model's reference page and show it.
 *
 * A model without a page and a page that could not be loaded are different answers: an installation without any
 * pages, a lost connection and a refusal say nothing about the model.
 *
 * @param props - The model.
 * @param props.name - The model's name.
 * @returns The page, or why there is none to show.
 */
function ModelDoc({ name }: { name: string }) {
  const [state, setState] = useState<DocState>({ status: "loading" });

  useEffect(() => {
    fetchModelDoc(name).then(
      ({ markdown }) => { setState({ status: "ready", markdown }); },
      (failure: unknown) => {
        setState(failure instanceof StudioRequestError && failure.status === 404
          ? { status: "absent" } : { status: "failed", reason: failureText(failure) });
      },
    );
  }, [name]);

  switch (state.status) {
    case "loading":
      return <div style={line}>Loading…</div>;
    case "absent":
      return <div style={line}>No reference page for this model yet.</div>;
    case "failed":
      return (
        <div role="alert" style={line}>
          The reference page could not be loaded. Open the section again to try once more. Reason: {state.reason}
        </div>
      );
    case "ready":
      return <ModelDocMarkdown name={name} markdown={state.markdown} />;
  }
}

/**
 * The folded section of one model's reference page, which is asked for each time the section is opened.
 *
 * @param props - The model.
 * @param props.name - The model's name.
 * @returns The section.
 */
function ModelDocSection({ name }: { name: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="panel-section">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => { setOpen((v) => !v); }}
        style={{
          width: "100%", textAlign: "left", fontSize: "var(--fs-body)", padding: "3px 4px",
          background: "var(--bg-tertiary)", color: "var(--text-secondary)",
          border: "1px solid var(--control-border)", borderRadius: "var(--radius)", cursor: "pointer",
        }}
      >
        <span aria-hidden="true">{open ? "▾" : "▸"}</span> Reference documentation
      </button>
      {open && <div style={{ marginTop: 4 }}><ModelDoc name={name} /></div>}
    </div>
  );
}

/**
 * The selected model's prose documentation. Another model starts folded again.
 *
 * @returns The viewer, or nothing while no model is selected.
 */
export default function ModelDocViewer() {
  const { sourceMode, selectedModelName } = useStudioStore();
  if (sourceMode !== "model" || !selectedModelName) return null;
  return <ModelDocSection key={selectedModelName} name={selectedModelName} />;
}
