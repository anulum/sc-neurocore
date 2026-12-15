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
import { useStudioStore } from "../src/stores/studio";

const initial = useStudioStore.getState();
const origin = new URL(process.env.SC_NEUROCORE_STUDIO_COMPILER_API_ORIGIN ?? "http://127.0.0.1:24022");
const namespace = mkdtempSync(join(tmpdir(), "studio-inspector-live-"));
let server: ChildProcess | null = null;
let closed = Promise.resolve();
let root: Root;
/** Current test mount, replaced on every case. */
export let container: HTMLDivElement;
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

beforeAll(async () => {
  if (origin.hostname !== "127.0.0.1" || origin.protocol !== "http:") {
    throw new Error("The Inspector integration server requires a test-owned IPv4 loopback origin.");
  }
  const log = createWriteStream(join(namespace, "server.log"));
  const running = spawn(process.env.SC_NEUROCORE_STUDIO_COMPILER_PYTHON ?? "python", [
    "-m", "uvicorn", "sc_neurocore.studio.app:create_app", "--factory",
    "--host", origin.hostname, "--port", origin.port, "--log-level", "warning",
  ], { env: { ...process.env,
    SC_NEUROCORE_STUDIO_CORS_ORIGINS: origin.origin,
    SC_NEUROCORE_STUDIO_JOB_ROOT: join(namespace, "jobs"),
    SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: join(namespace, "audit.jsonl"),
    SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(namespace, "projects"),
  }, stdio: ["ignore", "pipe", "pipe"] });
  server = running;
  running.stdout.pipe(log, { end: false });
  running.stderr.pipe(log, { end: false });
  closed = new Promise((resolve) => { running.once("close", () => { log.once("close", resolve); log.end(); }); });
  await vi.waitFor(async () => {
    if (running.exitCode !== null) throw new Error(`Inspector API exited ${String(running.exitCode)}; see ${namespace}`);
    const healthy = await new Promise<boolean>((resolve) => {
      const request = httpGet(new URL("/api/health", origin), (response) => {
        response.resume(); resolve(response.statusCode === 200);
      });
      request.once("error", () => { resolve(false); });
      request.setTimeout(1000, () => { request.destroy(); });
    });
    expect(healthy).toBe(true);
  }, { timeout: 30_000, interval: 500 });
}, 35_000);

// Give the child its full shutdown interval before the hook deadline.
// Reaping the process, flushing its log and removing the workspace take time too.
const shutdownMs = 10_000;
const cleanupMs = 5_000;
afterAll(async () => {
  const running = server;
  if (running !== null) {
    running.kill("SIGINT");
    const deadline = setTimeout(() => { running.kill("SIGKILL"); }, shutdownMs);
    try { await closed; } finally { clearTimeout(deadline); }
  }
  rmSync(namespace, { recursive: true, force: true });
  if (running?.signalCode === "SIGKILL") {
    throw new Error("Inspector API required a forced shutdown.");
  }
}, shutdownMs + cleanupMs);

beforeEach(() => {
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
      await (window as unknown as Window).happyDOM.waitUntilComplete();
    });
  } finally {
    useStudioStore.setState(initial, true);
    container.remove();
    vi.restoreAllMocks();
  }
});

/** Mount the actual standalone workbench in the supported DOM environment. */
export async function openWorkbench(): Promise<void> {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  // The DOM harness has neither a canvas renderer nor browser clipboard permissions.
  monaco.editor.EditorOptions.overviewRulerLanes.defaultValue = 0;
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
  loader.config({ monaco });
  act(() => { root.render(<StandaloneStudioPanel />); });
  await act(async () => { await (window as unknown as Window).happyDOM.waitUntilComplete(); });
}
