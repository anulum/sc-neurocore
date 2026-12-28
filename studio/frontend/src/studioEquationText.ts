// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the text of the equation editor says, and whether it can be run

/**
 * Reading the text of the equation editor.
 *
 * The store takes every line that is meant as an equation, also one that is
 * not finished or mistyped. A line left out here would be on view and yet
 * missing from every run, project and export, which would then hold an
 * experiment that nobody sees. A text that cannot be run is refused by its
 * own words instead: {@link readableEquations} or {@link requireStudioEquations}
 * stands before every request and every save.
 *
 * A script may have stored a text with a line break. The editor shows its lines
 * as if each counted by itself, while a run would take the text as one, or its
 * first line alone. It is neither split nor joined here, since that could change
 * the numbers without a word: it stays whole, and is refused until it is edited.
 */

/** An equation as the service reads it: `d<name>/dt = <expression>`. */
const EQUATION = /^d([\p{L}\p{N}_]+)\/dt\s*=\s*\S/u;

/** Where the editor begins another line. */
const LINE_BREAK = /\r\n|\r|\n/u;

/** The line that states the threshold, the reset or how spikes are counted. */
const RULE = /^#\s*(threshold|reset|detection)\s*:(.*)$/i;

/**
 * Which steps count as a spike: `level` takes every step on which the threshold holds, `crossing` only one on which it
 * holds and did not before. The two differ where no reset takes the state back below the threshold.
 */
export type EventDetection = "level" | "crossing";

/** A line that says how spikes are counted, in words that are known. */
const KNOWN_DETECTION = /^#\s*detection\s*:\s*(level|crossing)\s*$/i;

/** Why the way of counting for equations without a reset cannot stand beside one. */
export const CROSSING_BESIDE_RESET = "crossing counts the spikes of equations without a reset. "
  + "Write # reset: (none), or # detection: level.";

/** The two ways of counting, for a person who wrote something else. */
export const DETECTION_FORMS = "Write # detection: level to count every step on which the threshold holds, "
  + "or # detection: crossing to count each time it is reached.";

/**
 * Find a line that names no known way of counting.
 *
 * @param lines - The lines in force.
 * @returns The first such line, absent when there is none.
 */
export function unknownDetection(lines: readonly string[]): string | undefined {
  return lines.find((line) => RULE.exec(line.trim())?.[1]?.toLowerCase() === "detection"
    && !KNOWN_DETECTION.test(line.trim()));
}

/** How an equation is written, for a person who wrote something else. */
export const EQUATION_FORM = "dv/dt = …";

/** The equations and rules that a run, a project or an export would take. */
export interface EquationWork {
  equations: readonly string[];
  /** The threshold, absent where the work asked for has no use for it. */
  threshold?: string;
  /** The reset, in the same way. */
  reset?: string;
  /** How spikes are counted, in the same way. */
  detection?: EventDetection;
}

/** What a text in the editor says. */
export interface EquationText {
  /** Every line that is neither empty, a remark nor the first of its rule, without the blanks around it. */
  equations: string[];
  /** Those of them that are neither an equation nor a second rule, with their place in the text, counted from one. */
  unread: { line: number; text: string }[];
  /** What has more than one line: the change of a variable, such as `dv/dt`, or a rule, such as the threshold. */
  doubled: string[];
  /** The threshold, empty when the text says that there is none, or null when no line speaks of it. */
  threshold: string | null;
  /** The reset, in the same way. */
  reset: string | null;
  /** How spikes are counted, or null when no line says it in words that are known. */
  detection: EventDetection | null;
}

/**
 * Read how a stored document counts spikes.
 *
 * @param value - The stored entry, absent in a document from before there was a choice.
 * @returns The entry, or `level` where there is none, since every earlier document was counted that way.
 * @throws {Error} When the entry is there and unknown: another way of counting would be another experiment.
 */
export function storedEventDetection(value: unknown): EventDetection {
  if (value === undefined || value === null) return "level";
  if (value === "level" || value === "crossing") return value;
  throw new Error("The stored equations count their spikes in a way that is not known here.");
}

/**
 * Name the way of counting where it is not `level`, as requests, keys and links do.
 *
 * What was made before there was a choice then keeps its request and its key.
 *
 * @param detection - The way of counting.
 * @returns The field, or none for `level`.
 */
export function statedDetection(detection: EventDetection): { detection?: EventDetection } {
  return detection === "level" ? {} : { detection };
}

/**
 * Write equations, threshold, reset and the way of counting as the editor's text.
 *
 * The way of counting is written where it makes a difference, which is beside a threshold without a reset, and wherever
 * it is not `level`.
 *
 * @param equations - The equation lines.
 * @param threshold - The threshold expression, empty when there is none.
 * @param reset - The reset expression, empty when there is none.
 * @param detection - Which steps count as a spike.
 * @returns The equations, a blank line, then the rules as comment lines.
 */
export function equationText(
  equations: readonly string[], threshold: string, reset: string, detection: EventDetection,
): string {
  return [
    ...equations,
    "",
    threshold ? `# threshold: ${threshold}` : "# threshold: (none)",
    reset ? `# reset: ${reset}` : "# reset: (none)",
    ...(detection !== "level" || (threshold !== "" && reset === "") ? [`# detection: ${detection}`] : []),
  ].join("\n");
}

/**
 * Find what a list names more than once.
 *
 * @param names - The names in their order.
 * @returns Each such name once.
 */
function namedAgain(names: readonly string[]): string[] {
  const once = new Set<string>(), again = new Set<string>();
  for (const name of names) (once.has(name) ? again : once).add(name);
  return [...again];
}

/**
 * Read what stands behind the name of a rule.
 *
 * @param value - The words behind the colon.
 * @returns The expression, empty when the words say that there is none.
 */
function statedRule(value: string): string {
  const words = value.trim();
  return words === "(none)" ? "" : words;
}

/**
 * Read a text of the editor, leaving out no line that is not a remark.
 *
 * @param text - The whole text.
 * @returns What it says.
 */
export function readEquationText(text: string): EquationText {
  const read: EquationText = { equations: [], unread: [], doubled: [], threshold: null, reset: null, detection: null };
  const stated: string[] = [];
  for (const [index, line] of text.split(LINE_BREAK).entries()) {
    const words = line.trim();
    const [, rule, value = ""] = RULE.exec(words) ?? [];
    if (rule?.toLowerCase() === "detection") {
      const detection = value.trim().toLowerCase();
      stated.push("the detection");
      // An unknown word, or a second line, stays among the lines and holds up every run.
      if (read.detection === null && (detection === "level" || detection === "crossing")) read.detection = detection;
      else read.equations.push(words);
    } else if (rule !== undefined) {
      const name = rule.toLowerCase() === "threshold" ? "threshold" : "reset";
      stated.push(`the ${name}`);
      // Which of two is meant is not for the page to say. The second stays among the lines, and holds up every run.
      if (read[name] === null) read[name] = statedRule(value);
      else read.equations.push(words);
    } else if (words !== "" && !words.startsWith("#")) {
      read.equations.push(words);
      const variable = EQUATION.exec(words)?.[1];
      if (variable === undefined) read.unread.push({ line: index + 1, text: words });
      else stated.push(`d${variable}/dt`);
    }
  }
  return { ...read, doubled: namedAgain(stated) };
}

/**
 * Take the equations of a stored project or session as they are, without the entries that state nothing.
 *
 * A remark that a script has written as an entry of its own is no equation, and the editor keeps none either.
 *
 * @param entries - The stored entries.
 * @returns Those with a line that is neither empty nor a remark.
 */
export function storedEquations(entries: readonly string[]): string[] {
  return entries.filter((entry) => entry.split(LINE_BREAK).map((line) => line.trim())
    .some((words) => words !== "" && (!words.startsWith("#") || RULE.test(words))));
}

/**
 * Find a text that goes over a line break. Blanks and breaks around a text are none.
 *
 * @param work - The equations and rules.
 * @returns The first such text, absent when each stands on one line, as every typed one does.
 */
export function brokenEquationText({ equations, threshold = "", reset = "" }: EquationWork): string | undefined {
  return [...equations, threshold, reset].find((text) => LINE_BREAK.test(text.trim()));
}

/**
 * Say why equations cannot be run.
 *
 * Blanks around an equation, as a project written by a script may hold them, are no hindrance to the service or here.
 *
 * @param work - The equations and rules in force.
 * @returns The reason, or null when each line is an equation, nothing has two lines or a break and there is at least one.
 */
export function equationProblem(work: EquationWork): string | null {
  const { equations, reset = "", detection } = work, broken = brokenEquationText(work);
  if (equations.length === 0) return `there is none. Write one as ${EQUATION_FORM}`;
  if (broken !== undefined) return `"${broken}" is stored as one text with a line break. Edit the text; each line then counts by itself.`;
  const unknown = unknownDetection(equations);
  if (unknown !== undefined) return `"${unknown}" is no known way to count spikes. ${DETECTION_FORMS}`;
  const changes: string[] = [];
  for (const line of equations) {
    const [, rule] = RULE.exec(line.trim()) ?? [];
    if (rule !== undefined) return `"${line}" is a second line for the ${rule.toLowerCase()}. Keep one of them.`;
    const variable = EQUATION.exec(line.trim())?.[1];
    if (variable === undefined) return `"${line}" is not an equation. Write it as ${EQUATION_FORM}, or begin a remark with #.`;
    changes.push(`d${variable}/dt`);
  }
  const [doubled] = namedAgain(changes);
  if (doubled !== undefined) return `there is more than one for ${doubled}. Write one for each variable.`;
  return detection === "crossing" && reset.trim() !== "" ? CROSSING_BESIDE_RESET : null;
}

/**
 * Give the equations to a request, or refuse to build it.
 *
 * @param work - The equations, and the rules that go with them.
 * @returns The same equations.
 * @throws {Error} When {@link equationProblem} finds a reason.
 */
export function readableEquations(work: EquationWork & { equations: string[] }): string[] {
  const problem = equationProblem(work);
  if (problem !== null) throw new Error(`The equations cannot be used yet: ${problem}`);
  return work.equations;
}

/**
 * Refuse work whose equations are on view and cannot be run.
 *
 * With a catalogue model on the page the equations are not on view, so they
 * are kept as they are and hold up nothing.
 *
 * @param work - The source in use, the equations and their rules.
 * @throws {Error} When the page shows equations that cannot be run.
 */
export function requireStudioEquations(work: EquationWork & { sourceMode: "model" | "ode"; equations: string[] }): void {
  if (work.sourceMode === "ode") readableEquations(work);
}
