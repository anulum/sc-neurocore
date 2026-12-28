// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — editor of the custom equations, with a note on what its text leaves out

import Editor from "@monaco-editor/react";
import { useRef } from "react";
import { useStudioStore } from "../stores/studio";
import { ODE_LANGUAGE_ID, registerODELanguage } from "../ode-language";
import { equationText } from "../studioEquationText";
import { carryTypedEquations, type TypedEquations } from "../studioTypedEquations";
import EquationTextNote from "./EquationTextNote";

/**
 * Register the Studio's ODE language once the editor is up.
 *
 * @param monaco - The editor module, as the wrapper hands it over.
 */
function handleEditorMount(monaco: typeof import("monaco-editor")) {
  // The wrapper's own `Monaco` type is `any`, so taking it here would make
  // everything downstream unchecked. Naming the editor's module type instead
  // is narrower than what the prop supplies, which is allowed, and it is what
  // `registerODELanguage` actually requires.
  registerODELanguage(monaco);
}

/**
 * The custom-ODE editor, with the Studio's own language registered, and a note
 * on what its text leaves out.
 *
 * The editor's text is the store's rendering, except while a person is
 * typing. The store keeps only what the text means (the lines without the
 * blanks around them, the threshold, the reset and how spikes are counted), so its rendering differs
 * from the typed text. Handing that rendering back would replace the text
 * under the caret and move the caret to the end, and the rest of the typing
 * would land in the reset line. So the typed text stays for as long as the
 * store holds what was handed over for it. A template, a project or a session
 * brings a list of its own, also when it says the same: it is shown, and the
 * typed text with its remarks is over, since it belongs to the work before.
 *
 * Undo and redo stay within one work as well. An editor that took other
 * equations over would keep the texts from before, and undo would bring one
 * back beside the parameters, the start and the name of the other work. So
 * each work that is not typed here begins with an editor of its own.
 *
 * The typed text is a ref, written in the change handler before the store's
 * setters run. Every render after that keystroke reads it, however React
 * schedules the store's update and this component's own, so no render can
 * see the store's new text without it.
 *
 * @returns The editor and its note.
 */
export default function EquationEditor() {
  const { equations, threshold, reset, detection } = useStudioStore();
  const typed = useRef<TypedEquations | null>(null);
  const shown = useRef({ equations, threshold, reset, detection, work: 0 });

  // Other work ends the typed text for good. Dropping it is the same in every
  // render of this state, so a render React repeats or discards changes nothing.
  if (typed.current !== null && typed.current.equations !== null && (typed.current.equations !== equations
    || typed.current.threshold !== threshold || typed.current.reset !== reset
    || typed.current.detection !== detection)) typed.current = null;
  // A change that was not typed here is other work.
  if (shown.current.equations !== equations || shown.current.threshold !== threshold || shown.current.reset !== reset
    || shown.current.detection !== detection) {
    shown.current = { equations, threshold, reset, detection, work: shown.current.work + (typed.current === null ? 1 : 0) };
  }
  const text = typed.current === null ? equationText(equations, threshold, reset, detection) : typed.current.text;

  return (
    <>
      <div className="monaco-wrapper">
        <Editor
          key={shown.current.work}
          height="180px"
          defaultLanguage={ODE_LANGUAGE_ID}
          value={text}
          onChange={(value) => { carryTypedEquations(typed, value, useStudioStore.getState); }}
          beforeMount={handleEditorMount}
          options={{
            minimap: { enabled: false },
            lineNumbers: "off",
            fontSize: 13,
            fontFamily: "var(--font-mono)",
            scrollBeyondLastLine: false,
            wordWrap: "on",
            padding: { top: 8, bottom: 8 },
            renderLineHighlight: "none",
            overviewRulerLanes: 0,
            hideCursorInOverviewRuler: true,
            scrollbar: { vertical: "hidden", horizontal: "hidden" },
            // Tab and Shift+Tab move focus, as everywhere else in the Studio:
            // Monaco otherwise keeps them, and only its own Ctrl+M toggle let a
            // keyboard reader out (WCAG 2.1.2). Equations need no tab characters.
            tabFocusMode: true,
            // Named after the visible "Equations" heading, in place of Monaco's
            // generic "Editor content".
            ariaLabel: "Equations",
          }}
          theme="sc-ode-dark"
        />
      </div>
      <EquationTextNote text={text} equations={equations} threshold={threshold} reset={reset} detection={detection} />
    </>
  );
}
