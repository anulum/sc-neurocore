// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Time limits of the tests that follow the host

import { availableParallelism, loadavg } from "node:os";

/** No test waits longer than four hours: a policy, not a property of a host. */
export const CEILING_MS = 4 * 60 * 60 * 1000;

/** What a time limit takes from the host. */
export interface Host {
  /** How many processors this process may use. */
  processors: number;
  /** The one-minute load average, 0 where the platform reports none. */
  load: number;
}

/**
 * Read the host that runs this process.
 *
 * @returns Its usable processors and its one-minute load average.
 */
export function thisHost(): Host {
  const [load = 0] = loadavg();
  return { processors: availableParallelism(), load };
}

/**
 * How long something may take on a host, by the rule of `tools/host_limits.py`.
 *
 * A fixed limit also stops what only waits for its turn on a busy host. This one
 * grows with the number of runnable tasks per processor and is never shorter than
 * the reference.
 *
 * @param reference - Milliseconds that are ample on a host with a free processor.
 * @param host - The host to ask for; by default the one of this process, read now.
 * @returns The limit in whole milliseconds, at most `CEILING_MS`.
 */
export function hostTime(reference: number, host: Host = thisHost()): number {
  if (!(reference > 0 && reference <= CEILING_MS)) {
    throw new RangeError(`A time limit starts from 1 to ${String(CEILING_MS)} ms, not from ${String(reference)}.`);
  }
  return Math.min(CEILING_MS, Math.ceil(reference * Math.max(1, host.load / host.processors)));
}

/**
 * What a test gives the service for each of its jobs, in place of the five minutes that an installation allows.
 *
 * Some cases need a job that goes on until they stop it. On a busy host the service would end it before.
 *
 * @returns The deadline in whole seconds, as an installation sets it.
 */
export function serviceJobSeconds(): number {
  return Math.ceil(hostTime(3_600_000) / 1_000);
}
