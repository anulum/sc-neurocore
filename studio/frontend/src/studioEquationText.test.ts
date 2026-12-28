// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — reading the text of the equation editor, line by line

import { describe, expect, it } from "vitest";

import {
  brokenEquationText, equationProblem, equationText, readableEquations, readEquationText, requireStudioEquations,
  statedDetection, storedEquations, storedEventDetection, unknownDetection,
} from "./studioEquationText";

/** What a text says that states nothing at all. */
const NOTHING = { equations: [], unread: [], doubled: [], threshold: null, reset: null, detection: null };
/** The ways to end a line that the editor knows. */
const ENDS = ["\n", "\r\n", "\r"];

/** Why these equations cannot be run without a rule. */
const problem = (equations: readonly string[]) => equationProblem({ equations });

describe("reading a text", () => {
  it("reads back what it wrote, with and without rules", () => {
    const equations = ["dv/dt = -v / 10 + I", "dw/dt = -w"];
    expect(readEquationText(equationText(equations, "v > 1", "v = 0; w = w + 1", "level")))
      .toEqual({ ...NOTHING, equations, threshold: "v > 1", reset: "v = 0; w = w + 1" });
    expect(readEquationText(equationText(equations, "", "", "level"))).toEqual({ ...NOTHING, equations, threshold: "", reset: "" });
  });

  it("writes how spikes are counted where no reset ends one, and reads it back", () => {
    const lines = (threshold: string, reset: string, detection: "level" | "crossing") =>
      equationText(["dv/dt = 1"], threshold, reset, detection).split("\n").slice(4);
    expect(lines("v > 1", "v = 0", "level")).toEqual([]);
    expect(lines("", "", "level")).toEqual([]);
    expect(lines("v > 1", "", "level")).toEqual(["# detection: level"]);
    expect(lines("v > 1", "", "crossing")).toEqual(["# detection: crossing"]);
    expect(lines("v > 1", "v = 0", "crossing")).toEqual(["# detection: crossing"]);
    for (const detection of ["level", "crossing"] as const) {
      expect(readEquationText(equationText(["dv/dt = 1"], "v > 1", "", detection)).detection).toBe(detection);
    }
    expect(readEquationText("  #Detection:  CROSSING ").detection).toBe("crossing");
  });

  it("keeps an unknown way of counting, and a second line for it, among the lines", () => {
    expect(readEquationText("dv/dt = 1\n# detection: edge")).toEqual({ ...NOTHING, equations: ["dv/dt = 1", "# detection: edge"] });
    expect(readEquationText("# detection: level\n# detection: crossing")).toEqual({ ...NOTHING,
      equations: ["# detection: crossing"], doubled: ["the detection"], detection: "level" });
    expect(unknownDetection(["dv/dt = 1", "# detection: level", " # detection: edge"])).toBe(" # detection: edge");
    expect(unknownDetection(["dv/dt = 1", "# threshold: v > 1"])).toBeUndefined();
  });

  it("finds nothing in an empty text and in one of remarks", () => {
    for (const text of ["", " \n\t\n", "# draft only", "#\n  # resetting is a matter for later"]) {
      expect(readEquationText(text)).toEqual(NOTHING);
    }
  });

  it("keeps each line that is no remark, and names the place of those that are no equation", () => {
    const read = readEquationText("  dv/dt = 1  \r\n# note\r\n\r\ninvalid equation\r\ndw/dT = -w\r\ndu/dt =");
    expect(read.equations).toEqual(["dv/dt = 1", "invalid equation", "dw/dT = -w", "du/dt ="]);
    expect(read.unread).toEqual([
      { line: 4, text: "invalid equation" }, { line: 5, text: "dw/dT = -w" }, { line: 6, text: "du/dt =" },
    ]);
  });

  it.each(["dv/dt=1", "dv/dt\t= 1", "dtau_m2/dt = 1", "dθ/dt = -θ", "dv/dt = 1 # leak"])("takes %s for an equation", (line) => {
    expect(readEquationText(line)).toEqual({ ...NOTHING, equations: [line] });
    expect(problem([line])).toBeNull();
  });

  it.each(["d v/dt = 1", "dv / dt = 1", "d/dt = 1", "I = C dv/dt", "delta = 2", "threshold: v > 1", "xdv/dt = 1"])("does not take %s for one", (line) => {
    expect(readEquationText(line)).toEqual({ ...NOTHING, equations: [line], unread: [{ line: 1, text: line }] });
  });

  it.each(["#threshold: v > 2", "# Threshold : v > 2", "  #   THRESHOLD:v > 2  "])("reads the threshold from %s", (line) => {
    expect(readEquationText(line)).toEqual({ ...NOTHING, threshold: "v > 2" });
  });

  it("tells a rule that is taken away from one that is not spoken of", () => {
    expect(readEquationText("# reset: (none)")).toEqual({ ...NOTHING, reset: "" });
    expect(readEquationText("# reset:")).toEqual({ ...NOTHING, reset: "" });
  });

  it("keeps a second line for a rule among the lines, and names the rule once", () => {
    const text = ["dv/dt = 1", "# threshold: v > 1", "  #Threshold: v > 2", "# reset: v = 0", "# threshold: (none)"].join("\n");
    expect(readEquationText(text)).toEqual({ ...NOTHING, equations: ["dv/dt = 1", "#Threshold: v > 2", "# threshold: (none)"],
      doubled: ["the threshold"], threshold: "v > 1", reset: "v = 0" });
    expect(readEquationText("# reset: (none)\n# reset: v = 0")).toEqual({ ...NOTHING, equations: ["# reset: v = 0"], doubled: ["the reset"], reset: "" });
  });

  it("reads what the store then writes as no less doubled", () => {
    const { equations, threshold, reset } = readEquationText("dv/dt = 1\n# threshold: v > 1\n# threshold: v > 2\n# reset: v = 0");
    expect(readEquationText(equationText(equations, threshold ?? "", reset ?? "", "level")).doubled).toEqual(["the threshold"]);
  });

  it("keeps every equation of a variable that has more than one, and names the variable once", () => {
    const equations = ["dv/dt = 1", "du/dt = 0", "dv/dt=2", "dw/dt = 0", "du/dt = 1", "dv/dt = 3"];
    expect(readEquationText(equations.join("\n"))).toEqual({ ...NOTHING, equations, doubled: ["dv/dt", "du/dt"] });
  });
});

describe("whether equations can be run", () => {
  it("hands on equations as they are", () => {
    const equations = ["dv/dt = 1", "dw/dt = -w"];
    expect(readableEquations({ equations })).toBe(equations);
  });

  it("reads an equation with blanks and line breaks around it", () => {
    expect(problem(["  dv/dt = 1\t", "dw/dt = -w\n", "\r\ndu/dt\t=\u00a0u"])).toBeNull();
    expect(equationProblem({ equations: ["dv/dt = 1"], threshold: " v > 1\n", reset: "\r\nv = 0" })).toBeNull();
  });

  it.each(ENDS)("takes no text apart that goes over a line break, and does not join it: %j", (end) => {
    const why = (text: string) => `"${text}" is stored as one text with a line break. Edit the text; each line then counts by itself.`;
    for (const entry of [`dv/dt =${end}2`, `dv/dt${end}= 2`, `dv/dt = 1${end}+ 2`, `dv/dt = 1${end}dw/dt = 2`, `dv/dt = 1${end}# note`]) {
      expect(problem(["du/dt = 1", entry])).toBe(why(entry));
    }
    for (const rule of [`(v >=${end}2)`, `v = 0;${end}w = 1`]) {
      expect(equationProblem({ equations: ["dv/dt = 1"], threshold: rule, reset: "v = 0" })).toBe(why(rule));
      expect(equationProblem({ equations: ["dv/dt = 1"], threshold: "v > 1", reset: rule })).toBe(why(rule));
    }
  });

  it("refuses to go without any, and quotes the first line that is none", () => {
    expect(() => readableEquations({ equations: [] })).toThrow(/^The equations cannot be used yet: there is none\. Write one as dv\/dt = …$/);
    expect(() => readableEquations({ equations: ["dv/dt = 1", "dw/dT = -w", "words"] }))
      .toThrow(/^The equations cannot be used yet: "dw\/dT = -w" is not an equation\. Write it as dv\/dt = …, or begin a remark with #\.$/);
  });

  it("asks for one equation for each variable, once every line is one", () => {
    expect(() => readableEquations({ equations: ["dv/dt = 1", "dw/dt = 0", " dv/dt=2"] }))
      .toThrow(/^The equations cannot be used yet: there is more than one for dv\/dt\. Write one for each variable\.$/);
    expect(problem(["dv/dt = 1", "dv/dt = 2", "words"])).toContain('"words" is not an equation.');
    expect(problem(["dv/dt = 1", "dv2/dt = 1", "dV/dt = 1"])).toBeNull();
  });

  it("asks for one line for each rule", () => {
    expect(() => readableEquations({ equations: ["dv/dt = 1", "# threshold: v > 2"] }))
      .toThrow(/^The equations cannot be used yet: "# threshold: v > 2" is a second line for the threshold\. Keep one of them\.$/);
    expect(problem(["dv/dt = 1", " #RESET:v = 0 "])).toBe('" #RESET:v = 0 " is a second line for the reset. Keep one of them.');
  });

  it("asks for a way of counting spikes that is known, and for one that fits the reset", () => {
    const equations = ["dv/dt = 1"];
    expect(problem([...equations, "# detection: edge"])).toBe('"# detection: edge" is no known way to count spikes. '
      + "Write # detection: level to count every step on which the threshold holds, or # detection: crossing to count each time it is reached.");
    expect(problem([...equations, "# detection: level"])).toBe('"# detection: level" is a second line for the detection. Keep one of them.');
    expect(equationProblem({ equations, reset: "v = 0", detection: "crossing" })).toBe(
      "crossing counts the spikes of equations without a reset. Write # reset: (none), or # detection: level.");
    for (const work of [{ reset: " ", detection: "crossing" }, { detection: "crossing" }, { reset: "v = 0", detection: "level" }] as const) {
      expect(equationProblem({ equations, ...work })).toBeNull();
    }
  });

  it("holds up only work that shows its equations", () => {
    expect(() => { requireStudioEquations({ sourceMode: "ode", equations: [] }); }).toThrow("there is none");
    expect(() => { requireStudioEquations({ sourceMode: "ode", equations: ["dv/dt = 1"], reset: "v = 0\n+ 1" }); }).toThrow("with a line break");
    expect(() => { requireStudioEquations({ sourceMode: "model", equations: ["words"], reset: "v = 0\n+ 1" }); }).not.toThrow();
  });
});

describe("a stored way of counting spikes", () => {
  it("is by every step where the document is from before there was a choice", () => {
    expect([undefined, null, "level", "crossing"].map(storedEventDetection)).toEqual(["level", "level", "level", "crossing"]);
    expect(() => storedEventDetection("edge")).toThrow("The stored equations count their spikes in a way that is not known here.");
  });

  it("is stated further only where it is another one", () => {
    expect([statedDetection("level"), statedDetection("crossing")]).toEqual([{}, { detection: "crossing" }]);
  });
});

describe("stored equations", () => {
  it("are kept as they are, without the entries that state nothing", () => {
    const entries = ["  dv/dt = -v\t", "dw/dt = 1\ndu/dt = 2\n", "dx/dt =\r\n2", "# note\rdy/dt = 1", " # reset: v = 0", "words"];
    expect(storedEquations(["", " # note", ...entries, "\n# one\n \r\n#two"])).toEqual(entries);
  });

  it("name the first text with a line break, in the order of the editor", () => {
    const work = { equations: ["dv/dt = 1\n", "dw/dt = 1\ndu/dt = 2"], threshold: "(v >=\n2)", reset: "v = 0;\nw = 1" };
    expect(brokenEquationText(work)).toBe(work.equations[1]);
    expect(brokenEquationText({ ...work, equations: ["dv/dt = 1"] })).toBe(work.threshold);
    expect(brokenEquationText({ ...work, equations: ["dv/dt = 1"], threshold: "v > 1" })).toBe(work.reset);
    expect(brokenEquationText({ equations: ["dv/dt = 1\n"], threshold: "", reset: " v = 0 " })).toBeUndefined();
  });
});

describe("a text that was edited", () => {
  it.each(ENDS)("has a line for each part, whichever way its lines end: %j", (end) => {
    const read = readEquationText(["dv/dt = 1", "dw/dt = 2", "# threshold: (v >=", "2)"].join(end));
    expect(read).toEqual({ ...NOTHING, equations: ["dv/dt = 1", "dw/dt = 2", "2)"], unread: [{ line: 4, text: "2)" }], threshold: "(v >=" });
  });
});
