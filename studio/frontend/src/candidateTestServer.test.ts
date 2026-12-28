// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The candidate test server ends with the process that started it
// @vitest-environment node

import { spawn } from "node:child_process";
import { once } from "node:events";
import { rm } from "node:fs/promises";
import { get } from "node:http";
import { resolve } from "node:path";
import { createInterface } from "node:readline";
import { expect, it, vi } from "vitest";
import { hostTime } from "./hostTime";

const helper = resolve(import.meta.dirname, "candidateTestServer.ts");

/**
 * Ask the server's health route once.
 *
 * @param origin - The server's loopback origin.
 * @returns The HTTP status, or `refused` when nothing listens on the port any more.
 */
function health(origin: string): Promise<number | "refused" | "no answer"> {
  return new Promise((accept) => {
    const request = get(`${origin}/api/health`, (response) => {
      response.resume(); accept(response.statusCode ?? 0);
    });
    request.setTimeout(hostTime(120_000), () => { request.destroy(); });
    request.once("error", (error: NodeJS.ErrnoException) => {
      accept(error.code === "ECONNREFUSED" ? "refused" : "no answer");
    });
  });
}

/**
 * Whether a process still exists.
 *
 * @param pid - The process id.
 * @returns Whether a signal could still reach it.
 */
function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error: unknown) {
    if (error instanceof Error && "code" in error && error.code === "ESRCH") return false;
    throw error;
  }
}

it("ends the server once the process that started it is killed without any cleanup", async () => {
  // A separate test process starts a server and keeps running until it is killed.
  const script = [
    `import { startCandidateTestServer } from ${JSON.stringify(helper)};`,
    "const server = await startCandidateTestServer();",
    "process.stdout.write(JSON.stringify({ origin: server.origin, root: server.root, pid: server.pid }) + \"\\n\");",
    "setInterval(() => undefined, 60_000);",
  ].join("\n");
  const starter = spawn(process.execPath, ["--input-type=module", "--eval", script], { stdio: ["ignore", "pipe", "pipe"] });
  let stderr = "";
  starter.stderr.on("data", (chunk: Buffer) => { stderr += chunk.toString(); });
  const exited = once(starter, "exit");
  const first = await Promise.race([
    once(createInterface({ input: starter.stdout }), "line"),
    exited.then(() => { throw new Error(`The starting process ended first: ${stderr}`); }),
  ]);
  const line = String(first[0]);
  const announced: unknown = JSON.parse(line);
  if (typeof announced !== "object" || announced === null || !("origin" in announced) || !("root" in announced)
    || !("pid" in announced) || typeof announced.origin !== "string" || typeof announced.root !== "string"
    || typeof announced.pid !== "number") {
    throw new Error(`The starting process announced ${line}.`);
  }
  const { origin, root, pid } = announced;
  try {
    expect(await health(origin)).toBe(200);
    expect(alive(pid)).toBe(true);
    starter.kill("SIGKILL");
    await exited;
    await vi.waitFor(async () => {
      expect(await health(origin)).toBe("refused");
      expect(alive(pid)).toBe(false);
    }, { timeout: hostTime(120_000), interval: 200 });
  } finally {
    // Only reached with a survivor when the behaviour under test is broken.
    if (starter.exitCode === null && starter.signalCode === null) starter.kill("SIGKILL");
    if (alive(pid)) process.kill(pid, "SIGKILL");
    await rm(root, { recursive: true, force: true });
  }
});
