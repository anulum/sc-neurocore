// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Inspect changed Studio test limits with the frontend compiler

import ts from "../studio/frontend/node_modules/typescript/lib/typescript.js";
import { readFileSync } from "node:fs";

/** Locate changed limits in one test, retaining original source coordinates. */
function inspect(path, source, changed) {
  const file = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true);
  if (file.parseDiagnostics.length) {
    throw new Error(path + ": " + file.parseDiagnostics[0].messageText);
  }
  const line = (node) => file.getLineAndCharacterOfPosition(node.getStart(file)).line + 1;
  const constants = new Map();
  const rows = new Set(changed);
  const results = {};
  const reasons = new Set();
  const scanner = ts.createScanner(ts.ScriptTarget.Latest, false, file.languageVariant, source);
  for (let token = scanner.scan(); token !== ts.SyntaxKind.EndOfFileToken; token = scanner.scan()) {
    if (token === ts.SyntaxKind.SingleLineCommentTrivia && /^\/\/\s*expires:\s*\S/.test(scanner.getTokenText())) {
      reasons.add(file.getLineAndCharacterOfPosition(scanner.getTokenPos()).line + 1);
    }
  }
  for (const statement of file.statements) {
    if (ts.isVariableStatement(statement) && statement.declarationList.flags & ts.NodeFlags.Const) {
      for (const item of statement.declarationList.declarations) {
        if (ts.isIdentifier(item.name) && item.initializer) constants.set(item.name.text, item.initializer);
      }
    }
  }

  /** Resolve only numeric expressions, never calls to scaling functions. */
  function numbers(node, seen = new Set()) {
    if (ts.isNumericLiteral(node)) return [line(node)];
    if (ts.isIdentifier(node) && constants.has(node.text) && !seen.has(node.text)) {
      return numbers(constants.get(node.text), new Set([...seen, node.text]));
    }
    if (ts.isParenthesizedExpression(node) || ts.isAsExpression(node)) return numbers(node.expression, seen);
    if (ts.isPrefixUnaryExpression(node)) return numbers(node.operand, seen);
    if (ts.isBinaryExpression(node)) {
      const left = numbers(node.left, seen);
      const right = numbers(node.right, seen);
      if (left.length && right.length) return [...left, ...right];
    }
    return [];
  }

  /** Attribute a changed constant to its definition or a new use to the call. */
  function limit(node) {
    if (!node) return;
    const literals = numbers(node);
    if (!literals.length) return;
    const hits = literals.filter((n) => rows.has(n));
    if (!hits.length && rows.has(line(node))) hits.push(line(node));
    for (const n of hits) results[n] = reasons.has(n);
  }

  /** Check test cases, hooks, wait options and elapsed-time bounds, excluding intervals. */
  function visit(node) {
    if (ts.isCallExpression(node)) {
      const name = node.expression.getText(file);
      const args = node.arguments;
      if (/^(it|test|describe)(\.|\(|$)/.test(name) && args.length >= 3) {
        limit(args.at(-1));
      }
      if (/^(test\.)?(before|after)(All|Each)$/.test(name)) limit(args[1]);
      if (/^(test|jest|vi)\.setTimeout$/.test(name) ||
          /\.(setDefaultTimeout|setDefaultNavigationTimeout)$/.test(name)) {
        limit(args.at(-1));
      }
      if (/(^|\.)(waitFor|waitUntil|waitForValueToChange|poll)$/.test(name)) limit(args[1]);
    }
    if (ts.isPropertyAssignment(node) && /^(timeout|actionTimeout|navigationTimeout|testTimeout|hookTimeout)$/.test(node.name.text)) {
      limit(node.initializer);
    }
    if (ts.isShorthandPropertyAssignment(node) && node.name.text === "timeout") limit(node.name);
    if (ts.isBinaryExpression(node)) {
      const clock = /^(Date|performance)\.now\(\)$/;
      if (node.operatorToken.kind === ts.SyntaxKind.PlusToken && clock.test(node.left.getText(file))) limit(node.right);
      if (ts.isBinaryExpression(node.left) && node.left.operatorToken.kind === ts.SyntaxKind.MinusToken &&
          clock.test(node.left.left.getText(file))) limit(node.right);
    }
    ts.forEachChild(node, visit);
  }
  visit(file);
  return results;
}

const files = JSON.parse(readFileSync(0, "utf8"));
const results = {};
for (const [path, [source, rows]] of Object.entries(files)) results[path] = inspect(path, source, rows);
process.stdout.write(JSON.stringify(results));
