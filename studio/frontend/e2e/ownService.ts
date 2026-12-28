// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A service that one browser test ends and starts again

import { spawn, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { expect } from "@playwright/test";
import { serviceJobSeconds } from "../src/hostTime";

/** A service with files of its own, which keeps its address and its files over an end and a new start. */
export interface OwnService {
  start: () => Promise<void>;
  stop: () => Promise<void>;
  /** End the service and remove its files. */
  end: () => Promise<void>;
}

/**
 * Tell whether a process has ended.
 *
 * @param child - The process.
 * @returns Whether it is gone, by itself or by a signal.
 */
function isGone(child: ChildProcess): boolean {
  return child.exitCode !== null || child.signalCode !== null;
}

/**
 * Wait until a server answers at its address.
 *
 * @param address - The address.
 * @param server - The process of the server. The wait is over at once when it ends.
 */
export async function answers(address: string, server: ChildProcess): Promise<void> {
  await expect.poll(() => {
    if (isGone(server)) throw new Error(`The server of ${address} ended before it answered. Its reason stands above.`);
    return fetch(address).then((answer) => answer.status, () => 0);
  }).toBe(200);
}

/**
 * End a process and wait until it is gone.
 *
 * @param child - The process; one that has ended already is left alone.
 */
export async function ended(child: ChildProcess): Promise<void> {
  if (isGone(child)) return;
  const exit = once(child, "exit");
  child.kill("SIGTERM");
  await exit;
}

/**
 * Prepare a service for one test alone; it does not run before the test starts it.
 *
 * The services that a configuration starts belong to every test of the run.
 *
 * @param api - The address of the service.
 * @param pageOrigin - The address the page comes from, which the service then takes requests from.
 * @returns The service.
 */
export async function ownService(api: string, pageOrigin: string): Promise<OwnService> {
  const files = await mkdtemp(join(tmpdir(), "sc-neurocore-own-service-"));
  let service: ChildProcess | undefined;
  const stop = async () => { if (service !== undefined) await ended(service); };
  return {
    stop,
    start: async () => {
      service = spawn("python", ["-m", "uvicorn", "sc_neurocore.studio.app:create_app", "--factory",
        "--host", "127.0.0.1", "--port", new URL(api).port, "--log-level", "warning"], {
        stdio: ["ignore", "ignore", "inherit"],
        env: {
          ...process.env, SC_NEUROCORE_STUDIO_CORS_ORIGINS: `${api},${pageOrigin}`, SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS: `${api},${pageOrigin}`,
          SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: join(files, "audit.jsonl"), SC_NEUROCORE_STUDIO_JOB_ROOT: join(files, "jobs"),
          SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(files, "projects"), SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK: join(files, "benchmarks.jsonl"),
          SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS: String(serviceJobSeconds()),
        },
      });
      await answers(`${api}/api/health`, service);
    },
    end: async () => { await stop(); await rm(files, { recursive: true }); },
  };
}
