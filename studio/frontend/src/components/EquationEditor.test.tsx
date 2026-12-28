// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the custom-ODE editor as it is installed, the text it writes to the store, its note, and the run that follows
// @vitest-environment happy-dom

import { loader } from "@monaco-editor/react";
import type { Window } from "happy-dom";
import type * as Monaco from "monaco-editor";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { ODE_LANGUAGE_ID } from "../ode-language";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import EquationEditor from "./EquationEditor";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The id of the session that the page shows under a name. */
const sessionId = (name: string) => get().savedSessions.find((session) => session.name === name)?.id ?? "not on view";
let server: CandidateTestServer | undefined;
let monaco: typeof Monaco;
/** The overview ruler as Monaco sets it by itself. */
let lanes = 0;
let host: HTMLElement;
let root: Root;
let editor: Monaco.editor.IStandaloneCodeEditor;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // Monaco asks the browser's clipboard for leave when it is loaded, which this DOM does not have.
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
  monaco = await import("monaco-editor");
  // The overview ruler is drawn on a canvas, and this DOM has none.
  lanes = monaco.editor.EditorOptions.overviewRulerLanes.defaultValue;
  monaco.editor.EditorOptions.overviewRulerLanes.defaultValue = 0;
  // The page loads the installed editor from its own address; here it comes from the same package.
  loader.config({ monaco });
});

beforeEach(async () => {
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v / 10"], threshold: "v > 1", reset: "v = 0", duration: 5 });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<EquationEditor />);
  await expect.poll(() => monaco.editor.getEditors().length).toBe(1);
  const [mounted] = monaco.editor.getEditors();
  if (mounted === undefined) throw new Error("The page has no editor.");
  editor = mounted as Monaco.editor.IStandaloneCodeEditor;
  // The page listens to the editor only once it has taken its own "Loading..." away.
  await expect.poll(() => host.textContent.includes("Loading...")).toBe(false);
  await drawn();
});

afterEach(async () => {
  root.unmount();
  await expect.poll(() => monaco.editor.getEditors().length).toBe(0);
  host.remove();
  // An edit asks for a run a moment later. It must not begin in the case after this one.
  await new Promise((settle) => { setTimeout(settle, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued).toBe(false);
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  monaco.editor.EditorOptions.overviewRulerLanes.defaultValue = lanes;
  Reflect.deleteProperty(navigator, "clipboard");
  settings.requestHeaders = headers;
  await server?.stop();
});

/** What the store holds of the editor's text. */
const held = () => ({ equations: get().equations, threshold: get().threshold, reset: get().reset });

/** The sentences of the note below the editor, as they are announced. */
const said = () => [...host.querySelectorAll('.equation-note [role="status"] p')].map((sentence) => sentence.textContent);

/** The line that the note quotes, or null when it quotes none. */
const quoted = () => host.querySelector(".equation-note code")?.textContent ?? null;

/** Let React draw what the store holds now. */
const drawn = () => new Promise((settle) => { setTimeout(settle, 20); });

/**
 * Put other work on the page, and go on with the editor that begins with it.
 *
 * @param open - Puts it into the store.
 */
async function bring(open: () => unknown): Promise<void> {
  const before = editor;
  await open();
  await expect.poll(() => monaco.editor.getEditors().filter((other) => other !== before).length).toBe(1);
  await expect.poll(() => host.textContent.includes("Loading...")).toBe(false);
  await drawn();
  const editors = monaco.editor.getEditors();
  expect(editors).toHaveLength(1);
  editor = editors[0] as Monaco.editor.IStandaloneCodeEditor;
}

/**
 * Take back or repeat the last change, as Ctrl+Z and Ctrl+Y in the editor do.
 *
 * @param step - Which of the two.
 * @returns The text the editor shows then.
 */
async function go(step: "undo" | "redo"): Promise<string> {
  editor.trigger("keyboard", step, null);
  await drawn();
  return editor.getValue();
}

/** Select the whole text, as a person does before writing something else. */
function selectAll(): void {
  editor.setSelection(editor.getModel()?.getFullModelRange() ?? new monaco.Range(1, 1, 1, 1));
}

/**
 * Put a text in place of the whole one, as a person pastes it.
 *
 * @param text - The new text.
 */
async function paste(text: string): Promise<void> {
  selectAll();
  editor.trigger("keyboard", "paste", { text });
  await drawn();
}

/**
 * Type a text key by key, and look at the editor after each.
 *
 * @param text - What is typed.
 */
async function type(text: string): Promise<void> {
  for (const key of text) {
    editor.trigger("keyboard", "type", { text: key });
    await drawn();
  }
}

/** The text before the caret. */
function beforeCaret(): string {
  const caret = editor.getPosition();
  if (caret === null) throw new Error("The editor has no caret.");
  return editor.getModel()?.getValueInRange(new monaco.Range(1, 1, caret.lineNumber, caret.column)) ?? "";
}

describe("the equation editor", () => {
  it("shows the equations, then the threshold and the reset as comment lines, and says when there is none", async () => {
    expect(editor.getValue()).toBe("dv/dt = -v / 10\n\n# threshold: v > 1\n# reset: v = 0");
    await bring(() => { useStudioStore.setState({ equations: ["dv/dt = -v / 10", "dw/dt = -w"], threshold: "", reset: "" }); });
    expect(editor.getValue()).toBe("dv/dt = -v / 10\ndw/dt = -w\n\n# threshold: (none)\n# reset: (none)");
  });

  it("knows the Studio's language and theme, and shows nothing but the text", async () => {
    expect(editor.getModel()?.getLanguageId()).toBe(ODE_LANGUAGE_ID);
    // The line as the reader sees it: a derivative, blanks, an operator and so on, each of its own kind.
    expect(monaco.editor.tokenize("dv/dt = 2 # leak", ODE_LANGUAGE_ID)[0]?.map(({ type: kind }) => kind))
      .toEqual(["keyword.derivative.ode", "white.ode", "operator.ode", "white.ode", "number.ode", "white.ode", "comment.ode"]);
    expect(editor.getContainerDomNode().closest(".monaco-wrapper")).not.toBeNull();
    // The Studio's dark ground instead of Monaco's own.
    await expect.poll(() => /--vscode-editor-background: (#\w+)/.exec(document.querySelector(".monaco-colors")?.textContent ?? "")?.[1]).toBe("#0d1117");
    const { EditorOption } = monaco.editor;
    expect(editor.getOption(EditorOption.minimap).enabled).toBe(false);
    expect(editor.getOption(EditorOption.lineNumbers).renderType).toBe(monaco.editor.RenderLineNumbersType.Off);
    expect(editor.getOption(EditorOption.wordWrap)).toBe("on");
    expect(host.querySelector<HTMLElement>(".monaco-wrapper section")?.style.height).toBe("180px");
  });

  it("lets Tab and Shift+Tab leave it, and is named after its visible heading", () => {
    // WCAG 2.1.2, measured in Chromium: Monaco kept Tab, Shift+Tab and Escape then Tab, and only its own
    // Ctrl+M let Tab leave; its default name, "Editor content", did not say so. Equations need no tab
    // characters, so Tab moves the focus as it does everywhere else.
    const before = editor.getValue();
    const input = host.querySelector("textarea");
    expect(input?.getAttribute("aria-label")).toMatch(/^Equations/);
    editor.focus();
    for (const shiftKey of [false, true]) {
      const tab = new KeyboardEvent("keydown", { key: "Tab", code: "Tab", shiftKey, bubbles: true, cancelable: true });
      // Monaco knows a key by its old number, which every browser still sends.
      Object.defineProperty(tab, "keyCode", { value: 9 });
      input?.dispatchEvent(tab);
      expect(tab.defaultPrevented).toBe(false);
    }
    expect(editor.getValue()).toBe(before);
  });

  it("carries changed equations, threshold and reset to the store, and the next run uses them", async () => {
    await paste("  dv/dt = 1  \n# a note\n# threshold: v > 200\n# reset: v = -1");
    expect(held()).toEqual({ equations: ["dv/dt = 1"], threshold: "v > 200", reset: "v = -1" });
    // One unit of voltage per millisecond, over the five of the run.
    await expect.poll(() => {
      const voltage = get().result?.states.v ?? [];
      return (voltage.at(-1) ?? 0) - (voltage[0] ?? 0);
    }).toBeCloseTo(5, 0);
    expect(get().error).toBeNull();
  });

  it("clears a threshold and a reset marked as none", async () => {
    await paste("dv/dt = -v\n# threshold: (none)\n# reset: (none)");
    expect(held()).toEqual({ equations: ["dv/dt = -v"], threshold: "", reset: "" });
  });

  it("hands over each line that is no remark, and names the first that is no equation", async () => {
    await paste("dv/dt = 1\n# a note\nv = v + 1\ndw/dT = -w\n# threshold: v > 1\n# reset: v = 0");
    expect(held()).toEqual({ equations: ["dv/dt = 1", "v = v + 1", "dw/dT = -w"], threshold: "v > 1", reset: "v = 0" });
    expect(said()).toEqual(["2 lines are not equations, the first is line 3. Nothing is run or saved until every line is written as dv/dt = … or begins with # as a remark."]);
    expect(quoted()).toBe("v = v + 1");
    await paste("dv/dt = 1\ndw/dT = -w\n# threshold: v > 1\n# reset: v = 0");
    expect(said()).toEqual(["Line 2 is not an equation. Nothing is run or saved until every line is written as dv/dt = … or begins with # as a remark."]);
    expect(quoted()).toBe("dw/dT = -w");
    await paste("dv/dt = 1\ndw/dt = -w\n# threshold: v > 1\n# reset: v = 0");
    expect([said(), quoted()]).toEqual([[], null]);
  });

  it.each(["", "# only a note"])("holds no equation, and says so, once its text is %j", async (text) => {
    const before = get().result;
    if (text === "") {
      selectAll();
      editor.trigger("keyboard", "deleteLeft", null);
      await drawn();
    } else await paste(text);
    expect(editor.getValue()).toBe(text);
    expect(held()).toEqual({ equations: [], threshold: "v > 1", reset: "v = 0" });
    expect([said(), quoted()]).toEqual([[
      "There is no equation. Nothing is run or saved until there is one, written as dv/dt = …",
      "The text does not state the threshold. The one before still applies: v > 1. To remove it, write # threshold: (none)",
      "The text does not state the reset. The one before still applies: v = 0. To remove it, write # reset: (none)",
    ], null]);
    // Nothing runs by itself, neither these equations nor the ones before.
    await new Promise((settle) => { setTimeout(settle, 2 * STUDIO_AUTO_SIMULATE_DELAY_MS); });
    expect(get()).toMatchObject({ isSimulating: false, error: null });
    expect(get().result).toBe(before);
  });

  it("counts each rise above the threshold once where the text says so, and names what does not fit", async () => {
    const text = (reset: string, detection?: string) =>
      ["dv/dt = 1", "# threshold: v > 1", `# reset: ${reset}`, ...(detection === undefined ? [] : [`# detection: ${detection}`])].join("\n");
    await bring(() => { useStudioStore.setState({ equations: ["dv/dt = 1"], threshold: "v > 1", reset: "", odeInit: { v: 0 } }); });
    expect(editor.getValue()).toBe("dv/dt = 1\n\n# threshold: v > 1\n# reset: (none)\n# detection: level");
    await paste(text("(none)", "crossing"));
    expect([said(), get().detection]).toEqual([[], "crossing"]);
    await expect.poll(() => get().result?.spike_count).toBe(1);
    await paste(text("(none)"));
    expect([said(), get().detection]).toEqual([["The text does not state how spikes are counted. The way before still applies: "
      + "crossing. To count every step on which the threshold holds, write # detection: level"], "crossing"]);
    await paste(text("(none)", "edge"));
    expect(said()).toEqual(["The line for the detection names no known way to count spikes. "
      + "Write # detection: level to count every step on which the threshold holds, or # detection: crossing to count each time it is reached. "
      + "Nothing is run or saved until then."]);
    await paste(text("v = 0", "crossing"));
    expect(said()).toEqual(["Nothing is run or saved: crossing counts the spikes of equations without a reset. "
      + "Write # reset: (none), or # detection: level."]);
    await paste(text("(none)", "level"));
    expect([said(), get().detection]).toEqual([[], "level"]);
    await expect.poll(() => get().result?.spike_count).toBeGreaterThan(10);
  });

  it("names each rule that still applies without standing in the text, and none that does not", async () => {
    await paste("dv/dt = -v\n# reset: v = 0");
    expect(said()).toEqual(["The text does not state the threshold. The one before still applies: v > 1. To remove it, write # threshold: (none)"]);
    await paste("dv/dt = -v\n# threshold: (none)");
    expect(said()).toEqual(["The text does not state the reset. The one before still applies: v = 0. To remove it, write # reset: (none)"]);
    await paste("dv/dt = -v\n# reset: (none)");
    expect([said(), held()]).toEqual([[], { equations: ["dv/dt = -v"], threshold: "", reset: "" }]);
  });

  it.each([
    ["dv/dt, dw/dt", "dv/dt = 1\ndw/dt = 0\ndv/dt = 2\ndw/dt = 1\n# threshold: v > 1\n# reset: v = 0", ["dv/dt = 1", "dw/dt = 0", "dv/dt = 2", "dw/dt = 1"]],
    ["the threshold", "dv/dt = 1\n# threshold: v > 1\n# threshold: v > 200\n# reset: v = 0", ["dv/dt = 1", "# threshold: v > 200"]],
    ["the reset", "dv/dt = 1\n# threshold: v > 1\n# reset: v = 0\n# reset: v = 0", ["dv/dt = 1", "# reset: v = 0"]],
  ])("runs nothing while there is more than one line for %s, and names it", async (what, text, equations) => {
    const before = get().result;
    await paste(text);
    expect(said()).toEqual([`There is more than one line for ${what}. Nothing is run or saved until each has one.`]);
    expect(quoted()).toBeNull();
    expect(held()).toEqual({ equations, threshold: "v > 1", reset: "v = 0" });
    await new Promise((settle) => { setTimeout(settle, 2 * STUDIO_AUTO_SIMULATE_DELAY_MS); });
    expect(get()).toMatchObject({ isSimulating: false, error: null });
    expect(get().result).toBe(before);
  });

  it.each([
    ["two equations", { equations: ["dv/dt = 1\r\ndw/dt = 2"], threshold: "v > 1", reset: "v = 0" }, "dv/dt = 1\r\ndw/dt = 2",
      { equations: ["dv/dt = 1", "dw/dt = 2"], threshold: "v > 1", reset: "v = 0" }],
    ["a reset and an equation", { equations: ["dv/dt = 1"], threshold: "v > 1", reset: "v = 0\ndw/dt = 2" }, "v = 0\ndw/dt = 2",
      { equations: ["dv/dt = 1", "dw/dt = 2"], threshold: "v > 1", reset: "v = 0" }],
  ])("leaves a stored text of %s as it is, and says so until it is edited", async (_, stored, broken, edited) => {
    await bring(() => { useStudioStore.setState(stored); });
    // Its lines read well one by one, so nothing but this sentence says that it is no such text.
    expect([said(), quoted()]).toEqual([[`"${broken}" is stored as one text with a line break, and earlier versions may have used only its first line. `
      + "Nothing is run or saved until you edit the text; each line then counts by itself."], null]);
    expect(held()).toEqual(stored);
    editor.setPosition({ lineNumber: 1, column: 1 });
    await type(" ");
    expect(held()).toEqual(edited);
    expect(said()).toEqual([]);
  });

  it("names a mistyped line of a stored text like any other", async () => {
    await bring(() => { useStudioStore.setState({ threshold: "(v >\n1)" }); });
    expect(said()).toEqual(["Line 4 is not an equation. Nothing is run or saved until every line is written as dv/dt = … or begins with # as a remark."]);
    expect(quoted()).toBe("1)");
  });

  it("writes nothing to the store while it is loaded", () => {
    expect(held()).toEqual({ equations: ["dv/dt = -v / 10"], threshold: "v > 1", reset: "v = 0" });
    expect(said()).toEqual([]);
  });
});

/** Save the work on the page as a project. The service's own reason stands in the failure when it refuses. */
const save = async (name: string): Promise<void> => { expect(await get().saveProjectToServer(name)).toBeNull(); };

describe("undo and redo", () => {
  const FIRST = "dv/dt = -v / 10\n\n# threshold: v > 1\n# reset: v = 0";
  const DRAFT = "dv/dt = 3\n# threshold: v > 1\n# reset: v = 0";
  const OTHER = { equations: ["dv/dt = 2"], threshold: "v > 5", reset: "v = 4" };

  it.each<[string, (name: string) => unknown, (name: string) => unknown]>([
    ["another project", (name) => save(`${name}-beta`), (name) => get().loadProjectFromServer(`${name}-beta`)],
    ["another revision of the same project", save, (name) => get().loadProjectFromServer(name, 2)],
    ["a saved session", (name) => get().saveSession(name), (name) => { get().loadSession(sessionId(name)); }],
    // The page asks first, since they replace the draft (ExampleDialog); here the reader goes on.
    ["a template", () => get().loadTemplates(), () => { get().selectTemplate("lif", true); }],
    ["an example", () => null, () => get().loadPreset("fitzhugh_oscillator", true)],
  ])("bring no text of the work before into %s", async (what, keep, open) => {
    const name = `undo-${what.replaceAll(" ", "-")}`, mine = held();
    await save(name);
    // The other work is kept first. Then the page goes back to the first one, and a draft is typed there.
    await bring(() => { useStudioStore.setState(OTHER); });
    await keep(name);
    await bring(() => get().loadProjectFromServer(name, 1));
    expect(held()).toEqual(mine);
    await paste(DRAFT);
    expect(held()).toEqual({ ...mine, equations: ["dv/dt = 3"] });

    await bring(() => open(name));
    const opened = editor.getValue(), work = held();
    expect(work.equations).not.toEqual(["dv/dt = 3"]);
    for (const step of ["undo", "undo", "redo", "redo"] as const) expect(await go(step)).toBe(opened);
    expect(held()).toEqual(work);

    // What is changed from here on can be taken back, as far as the text that was opened.
    await paste("dv/dt = 7");
    for (const step of ["undo", "undo"] as const) expect(await go(step)).toBe(opened);
    expect(await go("redo")).toBe("dv/dt = 7");
    expect(held()).toEqual({ ...work, equations: ["dv/dt = 7"] });

    // The same work once more, over the draft.
    await bring(() => open(name));
    expect(await go("undo")).toBe(opened);
    expect(held()).toEqual(work);
  });

  it.each([
    ["a list of its own", (list: string[]) => [...list]],
    ["the very list from before", (list: string[]) => list],
  ])("find nothing in other work that says the same and brings %s", async (_what, bringsWith) => {
    const same = held();
    await paste(DRAFT);
    expect(await go("undo")).toBe(FIRST);
    // The draft waits to be repeated, and the text on view does not change.
    await bring(() => { useStudioStore.setState({ ...same, equations: bringsWith(same.equations) }); });
    for (const step of ["redo", "undo", "redo"] as const) expect(await go(step)).toBe(FIRST);
    expect(held()).toEqual(same);
  });

  it("go past a save and a project that could not be opened", async () => {
    await paste(DRAFT);
    await save("undo-kept");
    expect(await go("undo")).toBe(FIRST);
    expect(await go("redo")).toBe(DRAFT);
    await get().loadProjectFromServer("undo-never-saved");
    expect(get().error).not.toBeNull();
    expect(await go("undo")).toBe(FIRST);
    expect(await go("redo")).toBe(DRAFT);
    expect(held()).toEqual({ equations: ["dv/dt = 3"], threshold: "v > 1", reset: "v = 0" });
  });
});

describe("while a person types", () => {
  it("leaves the text and the caret alone, also once it reads as an equation", async () => {
    selectAll();
    // The editor closes a bracket by itself, and types over it when the person does.
    const typed = "dv/dt = (-v + 1) / 10";
    for (let end = 1; end <= typed.length; end += 1) {
      await type(typed.charAt(end - 1));
      expect(beforeCaret()).toBe(typed.slice(0, end));
    }
    expect(editor.getValue()).toBe(typed);
    expect(held()).toEqual({ equations: [typed], threshold: "v > 1", reset: "v = 0" });
  });

  it("keeps a line's own spacing and a threshold typed below it", async () => {
    selectAll();
    await type("  dv/dt = -v / 2  ");
    await paste(`${editor.getValue()}\n# threshold: v > 2`);
    expect(editor.getValue()).toBe("  dv/dt = -v / 2  \n# threshold: v > 2");
    expect(held()).toMatchObject({ equations: ["dv/dt = -v / 2"], threshold: "v > 2" });
  });

  it("shows a change made elsewhere, and not the old text when the store comes back to what was typed", async () => {
    selectAll();
    await type("dv/dt = -v / 2");
    const typed = held();
    // A template is chosen.
    await bring(() => { useStudioStore.setState({ equations: ["dx/dt = 1"], threshold: "x > 2" }); });
    expect(editor.getValue()).toBe("dx/dt = 1\n\n# threshold: x > 2\n# reset: v = 0");
    // A saved project brings back exactly the state the typed text led to.
    await bring(() => { useStudioStore.setState(typed); });
    expect(editor.getValue()).toBe("dv/dt = -v / 2\n\n# threshold: v > 1\n# reset: v = 0");
  });

  it.each([
    ["a remark beside the same equation", "# mine alone\ndv/dt = -v / 10\n# threshold: v > 1\n# reset: v = 0"],
    ["a remark alone", "# mine alone"],
  ])("ends %s when other work with the same equation is opened", async (_, text) => {
    await paste(text);
    expect(editor.getValue()).toBe(text);
    // What a project brings is a list of its own, also when it says the same.
    await bring(() => { useStudioStore.setState({ equations: ["dv/dt = -v / 10"], threshold: "v > 1", reset: "v = 0" }); });
    expect(editor.getValue()).toBe("dv/dt = -v / 10\n\n# threshold: v > 1\n# reset: v = 0");
    expect(said()).toEqual([]);
  });

  it.each([["threshold", "v > 9"], ["reset", "v = 9"]] as const)("shows a %s that is changed elsewhere", async (rule, value) => {
    await paste("dv/dt = -v / 10 # mine\n# threshold: v > 1\n# reset: v = 0");
    for (const again of [value, `${value}9`]) {
      await bring(() => { useStudioStore.setState({ [rule]: again }); });
      expect(editor.getValue()).toContain(`# ${rule}: ${again}`);
    }
  });

  it("keeps the text while something else on the page changes", async () => {
    const text = "# mine alone\ndv/dt = -v / 10";
    await paste(text);
    useStudioStore.setState({ duration: 7 });
    await drawn();
    expect(editor.getValue()).toBe(text);
  });
});
