// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The editor of the page uses the DOMPurify of the lock

/**
 * Monaco compiles a copy of DOMPurify into its built files. An override in `package.json` changes the
 * lock and what the audits read, and leaves that copy as it is. The build puts the locked release in
 * its place, and stops when it does not find exactly the copy that Monaco names in its manifest.
 */
import { parseSync } from "vite";

/** A node of the syntax tree with the place of its text. */
interface SyntaxNode {
  readonly type: string;
  readonly start: number;
  readonly end: number;
  readonly [field: string]: unknown;
}

/**
 * Tell a node of the syntax tree from the other values that a node holds.
 *
 * @param value - A field of a node, or one entry of a list in it.
 * @returns Whether the value is a node itself.
 */
function isNode(value: unknown): value is SyntaxNode {
  return typeof value === "object" && value !== null && "type" in value && typeof value.type === "string";
}

/**
 * Recognise the assignment with which DOMPurify states its own release.
 *
 * @param node - Any node of the syntax tree.
 * @param version - The release that Monaco names.
 * @returns Whether the node assigns that release to a property `version`.
 */
function statesVersion(node: SyntaxNode, version: string): boolean {
  const { left, right } = node;
  return node.type === "AssignmentExpression" && isNode(left) && isNode(right)
    && isNode(left.property) && left.property.name === "version" && right.value === version;
}

/**
 * Find the innermost functions that state a release of DOMPurify.
 *
 * @param tree - Syntax tree of a built file.
 * @param version - The release that Monaco names.
 * @returns The body of each such function.
 */
function sanitiserBodies(tree: unknown, version: string): SyntaxNode[] {
  const bodies: SyntaxNode[] = [];
  const open: { value: unknown; around: SyntaxNode | undefined }[] = [{ value: tree, around: undefined }];
  for (let next = open.pop(); next !== undefined; next = open.pop()) {
    const { value } = next;
    if (!isNode(value)) continue;
    const around = isNode(value.body) && value.type.includes("Function") ? value.body : next.around;
    if (around !== undefined && statesVersion(value, version)) bodies.push(around);
    for (const child of Object.values(value).flat()) open.push({ value: child, around });
  }
  return bodies;
}

/**
 * Put a release of DOMPurify in the place of the copy that a built file of Monaco holds.
 *
 * @param editor - Text of the built file.
 * @param embedded - The release that the manifest of Monaco names.
 * @param sanitiser - Text of the built release that takes its place, in its universal module form.
 * @returns The text of the file with the function that makes the sanitiser exchanged.
 */
export function replaceSanitiser(editor: string, embedded: string, sanitiser: string): string {
  const [body, ...others] = sanitiserBodies(parseSync("editor.js", editor).program, embedded);
  if (body === undefined || others.length > 0) {
    throw new Error(`Expected one copy of DOMPurify ${embedded} in the built editor.`);
  }
  const released = sanitiser.replace(/\n\/\/# sourceMappingURL=.*\s*$/, "\n");
  return `${editor.slice(0, body.start)}{const module={exports:{}},exports=module.exports;\n${released}`
    + `return module.exports}${editor.slice(body.end)}`;
}
