// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a browser run stores nothing in the folders of the person who runs it

/** Run processes as Playwright does, and read what every configuration hands to the service it starts. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { browserRunFolder } from "./browserRunFolder.ts";

const HELPER = new URL("./browserRunFolder.ts", import.meta.url).href;
const FRONTEND = fileURLToPath(new URL("..", import.meta.url));
/** The environment as it was before this process made a folder, which its own children would share. */
const SHELL = { ...process.env };
/** A person's own folders, which no run may be given. */
const OWN = mkdtempSync(join(tmpdir(), "sc-neurocore-own-"));
process.once("exit", () => { rmSync(OWN, { force: true, recursive: true }); });

/**
 * Run a module in a process of its own, in the folder of the configurations.
 *
 * @param source - The module.
 * @param env - Variables beside those of this process.
 * @returns What it wrote.
 */
function run(source: string, env: Record<string, string> = {}): string {
  return execFileSync(process.execPath, ["--input-type=module", "--eval", source], {
    cwd: FRONTEND, encoding: "utf8", env: { ...SHELL, ...env },
  });
}

await test("one process has one folder, which exists and is empty", () => {
  const folder = browserRunFolder();
  assert.ok(statSync(folder).isDirectory());
  assert.deepEqual(readdirSync(folder), []);
  assert.equal(browserRunFolder(), folder);
});

await test("a process that the run starts gets the run's folder, and the folder goes with the run", () => {
  const child = `import { browserRunFolder } from ${JSON.stringify(HELPER)}; process.stdout.write(browserRunFolder());`;
  const [own, handed, kept] = JSON.parse(run(`
    import { execFileSync } from "node:child_process";
    import { existsSync, writeFileSync } from "node:fs";
    import { browserRunFolder } from ${JSON.stringify(HELPER)};
    const own = browserRunFolder();
    writeFileSync(own + "/project.json", "{}");
    const handed = execFileSync(process.execPath, ["--input-type=module", "--eval", ${JSON.stringify(child)}], { encoding: "utf8" });
    process.stdout.write(JSON.stringify([own, handed, existsSync(own + "/project.json")]));
  `)) as [string, string, boolean];
  assert.equal(handed, own);
  assert.equal(kept, true);
  assert.equal(existsSync(own), false);
});

await test("a folder left in the environment by another process is not taken over", () => {
  const folder = run(`import { browserRunFolder } from ${JSON.stringify(HELPER)}; process.stdout.write(browserRunFolder());`,
    { SC_NEUROCORE_STUDIO_BROWSER_RUN_FOLDER: `1:${OWN}` });
  assert.notEqual(folder, OWN);
  assert.ok(existsSync(OWN));
});

const configurations = readdirSync(FRONTEND).filter((name) =>
  /^playwright\..*config\.ts$/.test(name) && readFileSync(join(FRONTEND, name), "utf8").includes("sc_neurocore.studio.app"));

await test("the configurations that start the service are found", () => {
  assert.deepEqual(configurations.sort(), [
    "playwright.export.config.ts", "playwright.graph.config.ts", "playwright.live.config.ts", "playwright.timing.config.ts",
  ]);
});

for (const name of configurations) {
  for (const built of ["0", "1"]) {
    await test(`${name} stores its projects in the run's folder, with SC_NEUROCORE_STUDIO_LIVE_BUILT=${built}`, () => {
      const [folder, root] = JSON.parse(run(`
        import { browserRunFolder } from ${JSON.stringify(HELPER)};
        import config from ${JSON.stringify(new URL(`../${name}`, import.meta.url).href)};
        process.stdout.write(JSON.stringify([browserRunFolder(), config.webServer[0].env.SC_NEUROCORE_STUDIO_PROJECT_ROOT]));
      `, { SC_NEUROCORE_STUDIO_PROJECT_ROOT: OWN, SC_NEUROCORE_STUDIO_LIVE_BUILT: built })) as [string, string];
      assert.equal(root, join(folder, "projects"));
      assert.equal(existsSync(folder), false);
    });
  }
}
