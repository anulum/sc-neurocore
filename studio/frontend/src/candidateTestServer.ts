// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Real candidate API for frontend lifecycle tests

import { spawn, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { get } from "node:http";
import { connect, createServer, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";

import type { Window } from "happy-dom";

import { hostTime, serviceJobSeconds } from "./hostTime.ts";

/** One actual FastAPI server, with an exclusively owned durable job root. */
export interface CandidateTestServer {
  origin: string;
  root: string;
  /** The server's own process id. */
  pid: number;
  stop: () => Promise<void>;
}

/**
 * Reap the exact child started by this helper, including failed startup.
 *
 * @param child - Exact owned Python server process.
 */
async function stopChild(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) return;
  const closed = once(child, "exit");
  child.kill("SIGTERM");
  const timer = setTimeout(() => { child.kill("SIGKILL"); }, hostTime(120_000));
  try { await closed; } finally { clearTimeout(timer); }
}

/**
 * Wait for the actual HTTP health route before any DOM test can start.
 *
 * @param origin - Kernel-selected loopback origin announced by the server.
 */
async function waitReady(origin: string): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
  while (Date.now() < deadline) {
    const ready = await new Promise<boolean>((accept) => {
      const request = get(`${origin}/api/health`, (response) => {
        response.resume(); accept(response.statusCode === 200);
      });
      request.setTimeout(hostTime(1_000), () => { request.destroy(); });
      request.once("error", () => { accept(false); });
    });
    if (ready) return;
    await delay(50);
  }
  throw new Error("Candidate HTTP health did not become ready.");
}

/** What a job's status route says of it. */
interface JobReading {
  status: string;
  error: string | null;
}

/**
 * Wait until a job of the server has a status; the time limit is that of the test or hook that waits.
 *
 * A job that has ended otherwise will never have it. The wait stops then and
 * says how the job ended and why, instead of running into a deadline that
 * tells neither.
 *
 * @param read - Asks the service for the job.
 * @param wanted - The status to wait for.
 */
export async function jobReaches(read: () => Promise<JobReading>, wanted: string): Promise<void> {
  for (let job = await read(); job.status !== wanted; job = await read()) {
    if (!["pending", "running", "cancelling"].includes(job.status)) {
      throw new Error(`The job is ${job.status}, not ${wanted}; the service says: ${String(job.error)}`);
    }
    await delay(250);
  }
}

/**
 * Wait until something is so.
 *
 * @param so - Looks whether it is.
 * @param otherwise - What to say when it never comes about; the limit only ends such a wait.
 */
async function until(so: () => boolean, otherwise: string): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
  while (!so()) {
    if (Date.now() >= deadline) throw new Error(otherwise);
    await delay(50);
  }
}

/**
 * Read which workers a service has recorded.
 *
 * @param root - The files of its server.
 * @returns The status of each worker's job, and the worker's process id, which is also that of the group it leads.
 */
function recordedWorkers(root: string): { status: string; id: number }[] {
  const ledger = new DatabaseSync(join(root, "jobs", "job_ledger.sqlite3"), { timeout: hostTime(120_000) });
  try {
    return ledger.prepare("SELECT status, group_id FROM job_workers JOIN jobs USING (job_id)").all()
      .map(({ status, group_id }) => ({ status: String(status), id: Number(group_id) }));
  } finally { ledger.close(); }
}

/**
 * Whether a process of a worker's group is left. The group ends with its last process.
 *
 * @param id - The process id of the worker.
 * @returns Whether a signal could still reach one.
 */
function groupIsLeft(id: number): boolean {
  try { return process.kill(-id, 0); } catch { return false; }
}

/**
 * End a server and the workers of its jobs as a loss of power would, and leave its files.
 *
 * The next server started on the files finds the jobs unfinished. One of them it finds as if
 * another machine had worked on it, where it cannot look for the supervisor.
 *
 * @param server - The server, with jobs at work.
 * @param elsewhere - The job that another machine worked on.
 */
export async function loseServer(server: CandidateTestServer, elsewhere: string): Promise<void> {
  // The service calls a job running before it has started and recorded the worker.
  const workers = () => recordedWorkers(server.root).filter(({ status }) => status === "running").map(({ id }) => id);
  await until(() => workers().length >= 2, "The server has no jobs at work.");
  // The server goes first, so that it cannot record the loss of its workers.
  for (const id of [server.pid, ...workers()]) process.kill(id, "SIGKILL");
  // A process that is still ending can hold the ledger for a moment.
  const ledger = new DatabaseSync(join(server.root, "jobs", "job_ledger.sqlite3"), { timeout: hostTime(120_000) });
  try {
    const { changes } = ledger.prepare("UPDATE jobs SET lease_owner = 'another-machine' || substr(lease_owner, instr(lease_owner, ':')) WHERE job_id = ?").run(elsewhere);
    if (Number(changes) !== 1) throw new Error(`The ledger has no job ${elsewhere}.`);
  } finally { ledger.close(); }
}

/**
 * Start production HTTP routes instead of replacing fetch or job workers.
 *
 * The Python interpreter comes from the repository's existing environment.
 * The kernel chooses a free loopback port. Every caller must settle its jobs
 * and call stop; an outer test deadline additionally owns the process group.
 * The server also ends with the process that started it: its standard input
 * stays open while that process lives, and at end of input the server stops
 * itself as `stop` would, so a start abandoned by a timed-out hook or a killed
 * test process leaves no server behind.
 *
 * @param browserPassword - A temporary password for two accounts, optionally with a shared limit on live sessions.
 * @param firstAccountRoles - The roles of the first account. The second remains a viewer.
 * @param toolPath - Use host tools, Yosys alone or an empty directory in the child process.
 * @param browserOrigin - Optional additional origin for the real browser client.
 * @param jobTimeoutSeconds - The deadline of the service for each of its jobs; without one it is ample and follows the host.
 * @param takenOver - The files of an earlier server that was killed, which this one goes on with and removes in the end.
 * @returns The ready origin, the job root, the server's process id and its deterministic cleanup action.
 */
export async function startCandidateTestServer(
  browserPassword?: string | { password: string; sessionLimit: number },
  firstAccountRoles: readonly string[] = ["viewer"],
  toolPath: "host" | "yosys-only" | "empty" = "host", browserOrigin?: string, jobTimeoutSeconds = serviceJobSeconds(),
  takenOver?: string,
): Promise<CandidateTestServer> {
  const repo = resolve(import.meta.dirname, "../../..");
  const password = typeof browserPassword === "string" ? browserPassword : browserPassword?.password;
  const limit = typeof browserPassword === "object" ? String(browserPassword.sessionLimit) : "";
  const root = takenOver ?? await mkdtemp(join(tmpdir(), "candidate-ui-"));
  const code = [
    "import json, os, signal, socket, sys, threading, time, uvicorn",
    "from pathlib import Path",
    "from sc_neurocore.studio.platform.identity import add_studio_browser_user_record",
    "from sc_neurocore.studio.app import create_app",
    "from sc_neurocore.studio.platform.settings import StudioRuntimeSettings",
    // Resolve the Python interpreter normally before restricting child tool discovery.
    ...(toolPath !== "host" ? [
      "import os, shutil",
      "tools = Path(sys.argv[1]) / 'tools'",
      "tools.mkdir()",
      ...(toolPath === "yosys-only" ? [
        "yosys = shutil.which('yosys')",
        "if not yosys: raise RuntimeError('Yosys is required for synthesis discovery')",
        "(tools / 'yosys').symlink_to(Path(yosys).absolute())",
      ] : []),
      "os.environ['PATH'] = str(tools)",
    ] : []),
    // The first line carries the password, or is empty; the rest of the input stays open.
    "first_line = sys.stdin.readline()",
    "def end_with_starter():",
    "    sys.stdin.read()",
    "    os.kill(os.getpid(), signal.SIGTERM)",
    "    time.sleep(10)",
    "    os._exit(1)",
    "threading.Thread(target=end_with_starter, daemon=True).start()",
    "auth = {}",
    "if sys.argv[2] == 'users':",
    "    password=first_line.rstrip('\\n'); identities=Path(sys.argv[1])/'identity.json'",
    "    identities.write_text(json.dumps({'schema_version':'sc-neurocore.studio.identity.v1','service_accounts':[],'browser_users':[]})); identities.chmod(0o600)",
    "    for user, roles in (('alice', json.loads(sys.argv[3])), ('bob', ['viewer'])): add_studio_browser_user_record(identities, username=user, principal_id=user, roles=roles, password=password)",
    "    auth=dict(identity_file_path=str(identities), enforce_route_policies=True, allow_header_principal=False)",
    "    if sys.argv[6]: auth.update(browser_max_sessions=int(sys.argv[6]), browser_max_sessions_per_principal=int(sys.argv[6]))",
    "sock=socket.socket(); sock.bind(('127.0.0.1',0)); sock.listen(128)",
    "origin='http://127.0.0.1:'+str(sock.getsockname()[1])",
    "origins=(origin, sys.argv[4]) if sys.argv[4] else (origin,)",
    "print(json.dumps({'port':sock.getsockname()[1]}),flush=True)",
    "uvicorn.run(create_app(StudioRuntimeSettings(job_root_path=sys.argv[1]+'/jobs', audit_log_path=sys.argv[1]+'/audit.jsonl', benchmark_databank_path=sys.argv[1]+'/benchmarks.jsonl', cors_allowed_origins=origins, websocket_allowed_origins=origins, job_default_timeout_seconds=float(sys.argv[5]), **auth)), fd=sock.fileno(), log_level='warning')",
  ].join("\n");
  const child = spawn(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", [
    "-u", "-c", code, root, password === undefined ? "local" : "users", JSON.stringify(firstAccountRoles), browserOrigin ?? "",
    String(jobTimeoutSeconds), limit,
  ], {
    cwd: repo, env: { ...process.env, PYTHONPATH: `${repo}/src:${repo}/bridge:${repo}`,
      SC_NEUROCORE_STUDIO_PROJECT_ROOT: join(root, "projects"), PYTHONDONTWRITEBYTECODE: "1" },
    stdio: ["pipe", "pipe", "pipe"],
  });
  // Kept open: the server watches for its end to learn that this process has gone.
  child.stdin.write(`${password ?? ""}\n`);
  let stderr = "";
  child.stderr.on("data", (chunk: Buffer) => { stderr += chunk.toString(); });
  try {
    const origin = await new Promise<string>((accept, reject) => {
      const timer = setTimeout(() => { reject(new Error(`Candidate server startup expired: ${stderr}`)); }, hostTime(120_000));
      let output = "";
      child.stdout.on("data", (chunk: Buffer) => {
        output += chunk.toString();
        if (!output.includes("\n")) return;
        try {
          const announcement: unknown = JSON.parse(output.split("\n")[0] ?? "");
          if (typeof announcement !== "object" || announcement === null || !("port" in announcement)
            || typeof announcement.port !== "number" || !Number.isInteger(announcement.port)) {
            throw new Error("Invalid candidate server port announcement.");
          }
          clearTimeout(timer);
          accept(`http://127.0.0.1:${String(announcement.port)}`);
        } catch (error) { clearTimeout(timer); reject(error instanceof Error ? error : new Error(String(error))); }
      });
      child.once("error", (error) => { clearTimeout(timer); reject(error); });
      child.once("exit", () => { clearTimeout(timer); reject(new Error(`Candidate server exited: ${stderr}`)); });
    });
    await waitReady(origin);
    const { pid } = child;
    if (pid === undefined) throw new Error("The candidate server has no process id.");
    return { origin, root, pid, stop: async () => {
      await stopChild(child);
      // The workers of a killed server go on for a moment, and write into the folder until they end.
      await until(() => !recordedWorkers(root).some(({ id }) => groupIsLeft(id)), "A worker has outlived its server.");
      await rm(root, { recursive: true });
    } };
  } catch (error) {
    await stopChild(child);
    await rm(root, { recursive: true });
    throw error;
  }
}

/**
 * Hold a real view of two running jobs on a second Studio server.
 * Only the job rows travel. The server that started the workers keeps
 * their leases and remains the sole writer of their events.
 *
 * @param sourceRoot - Directory of the server running both jobs.
 * @param reader - An independent, newly started Studio service.
 * @param first - The run whose completion will arrive over the stream.
 * @param second - The other run a reader can switch to.
 * @returns The number of rows copied while the runs were still live.
 */
export function retainTrainingList(sourceRoot: string, reader: CandidateTestServer, first: string, second: string): number {
  const ledger = new DatabaseSync(join(reader.root, "jobs", "job_ledger.sqlite3"), { timeout: hostTime(120_000) });
  try {
    ledger.prepare("ATTACH DATABASE ? AS source").run(join(sourceRoot, "jobs", "job_ledger.sqlite3"));
    return Number(ledger.prepare(
      "INSERT INTO main.jobs SELECT * FROM source.jobs WHERE job_id IN (?, ?) AND status IN ('pending', 'running')",
    ).run(first, second).changes);
  } finally { ledger.close(); }
}

/**
 * Stand a wire between the page and the service that can be cut, as a lost network does.
 *
 * @param origin - Address of the Studio server to relay.
 * @returns Its address, how many connections are open on it, how to cut them, and how to take it away.
 */
export async function wire(origin: string): Promise<{ origin: string; open: () => number; cut: () => void; close: () => Promise<void> }> {
  const ends = new Set<Socket>();
  const relay = createServer((page) => {
    const service = connect(Number(new URL(origin).port), "127.0.0.1");
    ends.add(page);
    page.on("close", () => { ends.delete(page); service.destroy(); });
    service.on("close", () => { page.destroy(); });
    for (const end of [page, service]) end.on("error", () => { end.destroy(); });
    page.pipe(service).pipe(page);
  });
  await new Promise<void>((resolve) => { relay.listen(0, "127.0.0.1", resolve); });
  const address = relay.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  const cut = () => { for (const end of ends) end.destroy(); };
  return { origin: `http://127.0.0.1:${String(address.port)}`, open: () => ends.size, cut,
    close: async () => { cut(); await new Promise((resolve) => { relay.close(resolve); }); } };
}

/**
 * The processes the service works in: its own children.
 *
 * @param server - Local Studio process whose workers are being observed.
 * @returns Their ids.
 */
export async function candidateWorkers(server: CandidateTestServer | undefined): Promise<number[]> {
  const threads = `/proc/${String(server?.pid)}/task`;
  const lists = await Promise.all((await readdir(threads)).map((id) => readFile(join(threads, id, "children"), "utf8").catch(() => "")));
  return lists.join(" ").split(" ").filter((id) => id.trim() !== "").map(Number);
}

/**
 * Observe one page's requests to a real Studio server. A case can pause delivery
 * after the server has answered to reproduce two operations finishing out of order.
 * Both the requests and their responses pass through unchanged.
 *
 * @returns An interceptor, a request history and controls for waiting and release.
 */
export function observeCandidateRequests() {
  const requests: string[] = [];
  const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
  const releases: (() => void)[] = [];
  const line = (request: { method: string; url: string }) => `${request.method} ${new URL(request.url).pathname}`;
  const interceptor: NonNullable<Window["happyDOM"]["settings"]["fetch"]["interceptor"]> = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(line(request));
      return Promise.resolve();
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      const hold = holds.get(line(request));
      if (hold === undefined) return;
      holds.delete(line(request));
      hold.arrived();
      await hold.gate;
    },
  };

  /**
   * Keep the next answer to a request from the page.
   *
   * @param line - The request's method and path.
   * @returns How to wait until the service has answered, and how to let the answer through.
   */
  function holdAnswer(line: string): { answered: Promise<void>; release: () => void } {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    releases.push(release);
    const answered = new Promise<void>((resolve) => { holds.set(line, { arrived: resolve, gate }); });
    return { answered, release };
  }

  /** Unblock every pending reader, including one whose assertion threw before release. */
  function releaseAnswers(): void {
    holds.clear();
    for (const release of releases.splice(0)) release();
  }

  return { requests, interceptor, holdAnswer, releaseAnswers };
}
