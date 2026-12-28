// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the equation editor's text leaves out or cannot say

import {
  brokenEquationText, CROSSING_BESIDE_RESET, DETECTION_FORMS, EQUATION_FORM, type EventDetection, readEquationText,
  unknownDetection,
} from "../studioEquationText";

/** The text on view and the rules in force. */
export interface EquationTextNoteProps {
  /** The editor's whole text. */
  text: string;
  /** The equations the next run uses. */
  equations: readonly string[];
  /** The threshold the next run uses, empty when there is none. */
  threshold: string;
  /** The reset the next run uses, empty when there is none. */
  reset: string;
  /** Which steps the next run counts as a spike. */
  detection: EventDetection;
}

/**
 * Put into words where the text on view and the next run part.
 *
 * The first line that is no equation is quoted outside the announced
 * sentences: quoted within them, every key typed into that line would have
 * them read out again.
 *
 * @param props - The text and the rules in force.
 * @returns The note, empty when the text says everything a run uses.
 */
export default function EquationTextNote({ text, equations, threshold, reset, detection }: EquationTextNoteProps) {
  const { equations: written, unread, doubled, ...stated } = readEquationText(text);
  const broken = brokenEquationText({ equations, threshold, reset }), unknown = unknownDetection(written) !== undefined;
  const [first] = unread;
  const said: string[] = [];
  if (written.length === 0) {
    said.push(`There is no equation. Nothing is run or saved until there is one, written as ${EQUATION_FORM}`);
  } else if (first !== undefined) {
    said.push(`${unread.length === 1 ? `Line ${first.line} is not an equation.`
      : `${unread.length} lines are not equations, the first is line ${first.line}.`
    } Nothing is run or saved until every line is written as ${EQUATION_FORM} or begins with # as a remark.`);
  }
  if (doubled.length > 0) {
    said.push(`There is more than one line for ${doubled.join(", ")}. Nothing is run or saved until each has one.`);
  }
  if (unknown) {
    said.push(`The line for the detection names no known way to count spikes. ${DETECTION_FORMS} Nothing is run or saved until then.`);
  }
  if (detection === "crossing" && reset !== "") said.push(`Nothing is run or saved: ${CROSSING_BESIDE_RESET}`);
  // Every other reason is gone only with an edit, and an edit ends this one as well.
  if (broken !== undefined && said.length === 0) {
    said.push(`"${broken}" is stored as one text with a line break, and earlier versions may have used only its first line. `
      + "Nothing is run or saved until you edit the text; each line then counts by itself.");
  }
  for (const [name, inForce] of [["threshold", threshold], ["reset", reset]] as const) {
    if (stated[name] === null && inForce !== "") {
      said.push(`The text does not state the ${name}. The one before still applies: ${inForce}. To remove it, write # ${name}: (none)`);
    }
  }
  if (stated.detection === null && !unknown && detection === "crossing") {
    said.push("The text does not state how spikes are counted. The way before still applies: crossing. "
      + "To count every step on which the threshold holds, write # detection: level");
  }
  return (
    <div className="equation-note">
      <div role="status">{said.map((sentence) => <p key={sentence}>{sentence}</p>)}</div>
      {first !== undefined && <code>{first.text}</code>}
    </div>
  );
}
