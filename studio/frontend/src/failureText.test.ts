// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text shown for a caught failure, for every kind of thrown value

import { describe, expect, it } from "vitest";
import { errorText, failureText } from "./failureText";

/** A refusal class of the kind the clients define, to show subclasses keep their message. */
class Refusal extends Error {}

describe("failureText", () => {
  it("shows the message of an Error, of its subclasses and of a DOMException", () => {
    expect(failureText(new Error("export offline"))).toBe("export offline");
    expect(failureText(new TypeError("Failed to fetch"))).toBe("Failed to fetch");
    expect(failureText(new Refusal("The draft is not JSON"))).toBe("The draft is not JSON");
    expect(failureText(new DOMException("Browser storage access denied", "SecurityError"))).toBe("Browser storage access denied");
  });

  it("shows the string form of any other thrown value", () => {
    expect(failureText("plain words")).toBe("plain words");
    expect(failureText(42)).toBe("42");
    expect(failureText(null)).toBe("null");
    expect(failureText(undefined)).toBe("undefined");
    expect(failureText({ toString: () => "Export transport aborted" })).toBe("Export transport aborted");
    expect(failureText({ reason: "write denied" })).toBe("[object Object]");
    expect(failureText(Symbol("abort"))).toBe("Symbol(abort)");
  });

  it("gives a sentence for an Error without a message, whose class would say nothing to a reader", () => {
    expect(failureText(new Error(""))).toBe("The failure has no printable description.");
    expect(failureText(new RangeError())).toBe("The failure has no printable description.");
  });

  it.each([
    ["an empty string", ""],
    ["an empty list, whose string form is empty", []],
    ["blanks", "   "],
    ["a line break", "\r\n"],
    ["an Error whose message is only blanks", new Error(" \t ")],
    ["a no-break space and a zero-width space", "\u00a0\u200b"],
    ["a control character", "\u0000"],
  ])("gives a sentence for %s, which would show nothing", (_name, failure) => {
    expect(failureText(failure)).toBe("The failure has no printable description.");
  });

  it("leaves a text with something to see exactly as it stands, blanks and line breaks included", () => {
    expect(failureText("  0\n")).toBe("  0\n");
    expect(failureText(new Error("\u200bč. 7\r\nretry"))).toBe("\u200bč. 7\r\nretry");
    expect(failureText([""])).toBe("The failure has no printable description.");
    expect(failureText(["", ""])).toBe(",");
  });

  it("gives a sentence for a value with no string form instead of throwing", () => {
    const bare: unknown = Object.create(null);
    expect(() => String(bare)).toThrow(TypeError);
    expect(failureText(bare)).toBe("The failure has no printable description.");
  });
});

describe("errorText", () => {
  it("shows the message of an Error as it stands", () => {
    expect(errorText(new Refusal("The draft is not JSON"), "Import failed")).toBe("The draft is not JSON");
    expect(errorText(new Error("  0\n"), "Import failed")).toBe("  0\n");
  });

  it.each([
    ["an Error without a message", new Error("")],
    ["an Error whose message shows nothing", new Error(" \u200b\n")],
    ["a value that is no Error", "write denied"],
    ["no value", undefined],
  ])("names the work that failed for %s", (_name, failure) => {
    expect(errorText(failure, "Import failed")).toBe("Import failed");
  });
});
