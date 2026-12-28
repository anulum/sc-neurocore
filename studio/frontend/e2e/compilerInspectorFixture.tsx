// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Inspector controls with real supervised native compiler jobs

import { spawn, type ChildProcess } from "node:child_process";
import { createWriteStream, mkdtempSync, rmSync } from "node:fs";
import { get as httpGet } from "node:http";
import { createInterface } from "node:readline";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Window } from "happy-dom";
import { loader } from "@monaco-editor/react";
import * as monaco from "monaco-editor";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, vi } from "vitest";
import StandaloneStudioPanel from "../src/StandaloneStudioPanel";
import CompilerInspector from "../src/components/CompilerInspector";
import { defaultEquationIrConfiguration } from "../src/equationIrConfig";
import { hostTime, serviceJobSeconds } from "../src/hostTime";
import { drawPageCanvases } from "../src/plots/plotTestSupport";
import { useStudioStore } from "../src/stores/studio";

const initial = useStudioStore.getState();
const namespace = mkdtempSync(join(tmpdir(), "studio-inspector-live-"));
let server: ChildProcess | null = null;
let closed = Promise.resolve();
/** How the server ended, if it ended before this file asked it to. */
let endedEarly: string | null = null;
let stopping = false;
let root: Root;
/** Current test mount, replaced on every case. */
export let container: HTMLDivElement;
const dom = window as unknown as Window;
const original = {
  canvas: dom.happyDOM.settings.canvasAdapter,
  onboarding: localStorage.getItem("sc-studio-onboarding-dismissed"),
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};

beforeAll(async () => {
  const log = createWriteStream(join(namespace, "server.log"));
  // The system gives the child a free port when it binds, and the child announces it once it holds it.
  // A port chosen earlier could belong to somebody else by then.
  const running = spawn(process.env.SC_NEUROCORE_STUDIO_COMPILER_PYTHON ?? "python", ["-u", "-c", [
    "import json, os, socket, uvicorn",
    "from sc_neurocore.studio.app import create_app",
    "sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
    "sock.bind(('127.0.0.1', 0))",
    "sock.listen(128)",
    "port = sock.getsockname()[1]",
    "os.environ['SC_NEUROCORE_STUDIO_CORS_ORIGINS'] = f'http://127.0.0.1:{port}'",
    "print(json.dumps({'port': port}), flush=True)",
    "uvicorn.run(create_app(), fd=sock.fileno(), log_level='warning')",
  ].join("\n")], { env: { ...process.env,
    SC_NEUROCORE_STUDIO_JOB_ROOT: join(namespace, "jobs"),
    SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: join(namespace, "audit.jsonl"),
    SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(namespace, "projects"),
    SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
  }, stdio: ["ignore", "pipe", "pipe"] });
  server = running;
  running.stdout.pipe(log, { end: false });
  running.stderr.pipe(log, { end: false });
  // The folder goes with this file, so a failure has to tell itself what the server said.
  let said = "";
  running.stderr.on("data", (chunk: Buffer) => { said = (said + chunk.toString()).slice(-4000); });
  closed = new Promise((resolve) => { running.once("close", () => { log.once("close", resolve); log.end(); }); });
  running.once("exit", (code, signal) => {
    if (!stopping) endedEarly = `code ${String(code)}, signal ${String(signal)}`;
  });
  const origin = await new Promise<string>((accept, reject) => {
    const deadline = setTimeout(() => { reject(new Error(`Inspector API announced no port: ${said}`)); }, hostTime(120_000));
    createInterface({ input: running.stdout }).once("line", (line) => {
      clearTimeout(deadline);
      try {
        const announced: unknown = JSON.parse(line);
        if (typeof announced !== "object" || announced === null || !("port" in announced)
          || typeof announced.port !== "number") throw new Error(`Inspector API announced ${line}`);
        accept(`http://127.0.0.1:${String(announced.port)}/`);
      } catch (error: unknown) { reject(error instanceof Error ? error : new Error(String(error))); }
    });
    // "close" comes after the last output, "exit" may come before it.
    running.once("close", () => {
      clearTimeout(deadline);
      reject(new Error(`Inspector API exited before it held a port: ${said}`));
    });
  });
  (window as unknown as Window).happyDOM.setURL(origin);
  await vi.waitFor(async () => {
    if (running.exitCode !== null) throw new Error(`Inspector API exited ${String(running.exitCode)}: ${said}`);
    const healthy = await new Promise<boolean>((resolve) => {
      const request = httpGet(new URL("/api/health", origin), (response) => {
        response.resume(); resolve(response.statusCode === 200);
      });
      request.once("error", () => { resolve(false); });
      request.setTimeout(hostTime(1000), () => { request.destroy(); });
    });
    expect(healthy).toBe(true);
  }, { timeout: hostTime(120_000), interval: 500 });
});

afterAll(async () => {
  const running = server;
  const early = endedEarly;
  if (running !== null) {
    stopping = true;
    if (early === null) running.kill("SIGINT");
    const deadline = setTimeout(() => { running.kill("SIGKILL"); }, hostTime(120_000));
    try { await closed; } finally { clearTimeout(deadline); }
  }
  rmSync(namespace, { recursive: true, force: true });
  if (early !== null) throw new Error(`Inspector API ended during the run (${early}).`);
  if (running?.signalCode === "SIGKILL") {
    throw new Error("Inspector API required a forced shutdown.");
  }
  // Only the shutdown this file asked for may end the server.
  if (running !== null && running.exitCode !== 0 && running.signalCode !== "SIGINT") {
    throw new Error(`Inspector API stopped with code ${String(running.exitCode)}, signal ${String(running.signalCode)}.`);
  }
});

beforeEach(() => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  container = document.createElement("div"); document.body.append(container);
  act(() => {
    useStudioStore.setState({ ...initial, sourceMode: "ode", equations: ["dv/dt = I"],
      threshold: "", reset: "", odeInit: { v: 7 }, odeParams: {}, dt: 0.5,
      equationIrConfig: defaultEquationIrConfiguration() }, true);
    root = createRoot(container); root.render(<CompilerInspector />);
  });
});

afterEach(async () => {
  try {
    await act(async () => {
      root.unmount();
      await dom.happyDOM.waitUntilComplete();
    });
  } finally {
    useStudioStore.setState(initial, true);
    container.remove();
    dom.happyDOM.settings.canvasAdapter = original.canvas;
    if (original.onboarding === null) localStorage.removeItem("sc-studio-onboarding-dismissed");
    else localStorage.setItem("sc-studio-onboarding-dismissed", original.onboarding);
    if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
    else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  }
});

/** Mount the actual standalone workbench in the supported DOM environment. */
export async function openWorkbench(): Promise<void> {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  // Let the installed editor draw its full overview on the same Skia canvases as the plots.
  drawPageCanvases(dom);
  loader.config({ monaco });
  act(() => { root.render(<StandaloneStudioPanel />); });
  await act(async () => { await dom.happyDOM.waitUntilComplete(); });
}
