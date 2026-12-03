// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio server project revisions, refused edits and loading against a mocked server

import { createStore } from "zustand/vanilla";
import { afterEach, assert, describe, expect, it, vi } from "vitest";

import { branchRefusedEdit, listProjects, loadProject, saveProject, StudioRequestError } from "../api/client";
import type { ProjectBranchResponse, ProjectSaveResponse } from "../api/types";
import { createStudioProjectActions } from "./studioProjectActions";
import { studioInitialData } from "./studioInitialState";
import { createStudioEquationIrActions } from "./studioEquationIrActions";
import { createStudioStoreActions } from "./studioStoreActions";
import type { StudioState } from "./studioTypes";

vi.mock("../api/client", async () => {
  const actual = await vi.importActual<typeof import("../api/client")>("../api/client");
  return {
    ...actual,
    branchRefusedEdit: vi.fn(),
    listProjects: vi.fn(),
    loadProject: vi.fn(),
    saveProject: vi.fn(),
  };
});

afterEach(() => {
  vi.resetAllMocks();
});

/** A store with the real actions over the initial data; its project actions show a restore by a recorded call. */
function projectStore() {
  const runRestoredExperiment = vi.fn();
  const store = createStore<StudioState>((set, get) => ({
    ...studioInitialData, ...createStudioStoreActions(set, get), ...createStudioEquationIrActions(set, get),
    ...createStudioProjectActions(set, get, runRestoredExperiment),
  }));
  vi.mocked(listProjects).mockResolvedValue([]);
  return { store, runRestoredExperiment };
}

describe("saving against a revision", () => {
  it("states the revision the open project was loaded at, and none for another project", async () => {
    const { store } = projectStore();
    store.setState({ projectRevision: { name: "alpha", revision: 3 } });
    vi.mocked(saveProject).mockResolvedValue({ name: "alpha", revision: 4 } as ProjectSaveResponse);
    await store.getState().saveProjectToServer("alpha");
    await store.getState().saveProjectToServer("beta");
    expect(vi.mocked(saveProject).mock.calls.map((call) => call[2])).toEqual([3, null]);
  });

  it("keeps a stale save's edit so that it can be branched, and branches it under a new name", async () => {
    const { store } = projectStore();
    store.setState({ projectRevision: { name: "alpha", revision: 3 } });
    vi.mocked(saveProject).mockRejectedValue(new StudioRequestError("Project alpha changed after revision 3.", 409, null));
    await store.getState().saveProjectToServer("alpha");
    expect(store.getState().projectSaveNotice?.message).toBe(
      "Project alpha changed after revision 3. Use Keep refused edit to save the submitted version. To save later edits, use Save project with a new name.",
    );
    expect(store.getState().refusedEdit).toMatchObject({ name: "alpha", baseRevision: 3 });
    vi.mocked(branchRefusedEdit).mockResolvedValue({ branched: "alpha-branch-1" } as ProjectBranchResponse);
    vi.mocked(listProjects).mockClear();
    await store.getState().keepRefusedEdit();
    const [name, , baseRevision] = vi.mocked(branchRefusedEdit).mock.calls[0] ?? [];
    expect([name, baseRevision]).toEqual(["alpha", 3]);
    expect(store.getState().projectBranchMessage).toBe('Kept as "alpha-branch-1".');
    expect(store.getState().refusedEdit).toBeNull();
    expect(listProjects).toHaveBeenCalledOnce();
  });

  it("branches the submitted state through in-flight edits, a project switch and a name collision", async () => {
    const { store } = projectStore();
    const equations = ["dv/dt = 0.75 + I"];
    store.setState({ projectRevision: { name: "alpha", revision: 3 }, equations });
    let rejectSaving!: (reason: Error) => void;
    vi.mocked(saveProject).mockReturnValueOnce(new Promise((_, reject) => { rejectSaving = reject; }));
    const request = store.getState().saveProjectToServer("alpha");
    const [call] = vi.mocked(saveProject).mock.calls;
    assert.isDefined(call);
    const original = structuredClone(call[1]);
    equations[0] = "dv/dt = 0.99 + I";
    rejectSaving(new StudioRequestError("Moved", 409, null));
    await request;
    vi.mocked(loadProject).mockResolvedValue({ state: { duration: 250 }, revision: 2 });
    await store.getState().loadProjectFromServer("beta");
    let rejectFirst!: (reason: Error) => void;
    vi.mocked(branchRefusedEdit).mockReturnValueOnce(new Promise((_, reject) => { rejectFirst = reject; }));
    const keep = store.getState().keepRefusedEdit;
    const pending = keep();
    await keep();
    expect(branchRefusedEdit).toHaveBeenCalledTimes(1);
    rejectFirst(new StudioRequestError("Name occupied", 409, null));
    await pending;
    expect(store.getState().refusedEdit?.state).toEqual(original);
    expect(store.getState().projectBranchMessage).toContain("unused name");
    vi.mocked(branchRefusedEdit).mockResolvedValue({ branched: "alternate" } as ProjectBranchResponse);
    await keep("alternate");
    expect(vi.mocked(branchRefusedEdit).mock.calls).toEqual([
      ["alpha", original, 3, undefined], ["alpha", original, 3, "alternate"],
    ]);
    expect(store.getState().refusedEdit).toBeNull();
    expect(store.getState().projectRevision).toEqual({ name: "beta", revision: 2 });
  });

  it("preserves another project's conflict and independent errors on a successful save", async () => {
    const { store } = projectStore();
    const save = store.getState().saveProjectToServer;
    const busy = new StudioRequestError("Retry alpha.", 503, { error: "workspace_busy" });
    vi.mocked(saveProject).mockRejectedValueOnce(busy);
    await save("alpha");
    const retry = store.getState().projectSaveNotice;
    expect(retry?.name).toBe("alpha");

    store.setState({ projectRevision: { name: "beta", revision: 3 } });
    vi.mocked(saveProject).mockRejectedValueOnce(new StudioRequestError("Beta changed.", 409, null));
    await save("beta");
    const conflict = store.getState().projectSaveNotice;
    expect(conflict?.name).toBe("beta");
    store.setState({ error: "An unrelated simulation failed." });
    vi.mocked(saveProject).mockResolvedValueOnce({ name: "alpha", revision: 2 } as ProjectSaveResponse);
    await save("alpha");
    expect(store.getState().error).toBe("An unrelated simulation failed.");
    expect(store.getState().projectSaveNotice).toBe(conflict);
    expect(store.getState().refusedEdit).toMatchObject({ name: "beta", baseRevision: 3 });
  });

  it("keeps an existing conflict when claiming a different project name also fails", async () => {
    const { store } = projectStore();
    store.setState({ projectRevision: { name: "alpha", revision: 1 } });
    vi.mocked(saveProject).mockRejectedValue(new StudioRequestError("Project already changed.", 409, null));
    await store.getState().saveProjectToServer("alpha");
    const pending = store.getState().refusedEdit;
    expect(pending).toMatchObject({ name: "alpha", baseRevision: 1 });
    await store.getState().saveProjectToServer("beta");
    expect(store.getState().projectSaveNotice?.name).toBe("beta");
    expect(store.getState().refusedEdit).toBe(pending);
  });

  it("replaces obsolete busy advice if the retry instead reports a storage error", async () => {
    const { store } = projectStore();
    const save = store.getState().saveProjectToServer;
    vi.mocked(saveProject).mockRejectedValueOnce(new StudioRequestError("Retry alpha.", 503, null));
    await save("alpha");
    vi.mocked(saveProject).mockRejectedValueOnce(new Error("Disk full."));
    await save("alpha");
    expect(store.getState().projectSaveNotice).toBeNull();
    expect(store.getState().error).toBe("Disk full.");
  });

  it.each([409, 503])("clears its own %i refusal when a retried save succeeds", async status => {
    const { store } = projectStore();
    const save = store.getState().saveProjectToServer;
    store.setState({ projectRevision: { name: "alpha", revision: 1 }, error: "A job failed." });
    vi.mocked(saveProject).mockRejectedValueOnce(new StudioRequestError("Save refused.", status, null));
    await save("alpha");
    expect(store.getState().projectSaveNotice?.name).toBe("alpha");
    vi.mocked(saveProject).mockResolvedValueOnce({ name: "alpha", revision: 2 } as ProjectSaveResponse);
    await save("alpha");
    expect(store.getState().projectSaveNotice).toBeNull();
    expect(store.getState().refusedEdit).toBeNull();
    expect(store.getState().error).toBe("A job failed.");
  });

  it.each([409, 503])("keeps a later %i refusal when an older save succeeds", async status => {
    const revision = { name: "alpha", revision: 1 };
    const { store } = projectStore();
    const save = store.getState().saveProjectToServer;
    store.setState({ projectRevision: revision });
    const failure = new StudioRequestError("Save refused.", status, null);
    vi.mocked(saveProject).mockRejectedValueOnce(failure);
    await save("alpha");
    let finish!: (value: ProjectSaveResponse) => void;
    vi.mocked(saveProject).mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
    const older = save("alpha");
    vi.mocked(saveProject).mockRejectedValueOnce(failure);
    await save("alpha");
    const latest = store.getState().projectSaveNotice;
    expect(latest?.name).toBe("alpha");
    const refusedEdit = store.getState().refusedEdit;
    finish({ name: "alpha", revision: 2 } as ProjectSaveResponse);
    await older;
    expect(store.getState().projectSaveNotice).toBe(latest);
    expect(store.getState().refusedEdit).toBe(refusedEdit);
  });

  it("branches nothing when no edit was refused", async () => {
    const { store } = projectStore();
    await store.getState().keepRefusedEdit();
    expect(branchRefusedEdit).not.toHaveBeenCalled();
  });

  it("reports a branch the server refuses, and keeps the refused edit", async () => {
    const { store } = projectStore();
    store.setState({ refusedEdit: { name: "alpha", baseRevision: 3, state: {} } });
    vi.mocked(branchRefusedEdit).mockRejectedValue(new Error(""));
    await store.getState().keepRefusedEdit();
    expect(store.getState().projectBranchMessage).toBe("Keeping the refused edit failed");
    expect(store.getState().refusedEdit).toMatchObject({ name: "alpha", baseRevision: 3 });
  });
});

describe("loading a project", () => {
  it("restores the project's state at the revision asked for, records the revision and shows the experiment", async () => {
    const { store, runRestoredExperiment } = projectStore();
    vi.mocked(loadProject).mockResolvedValue({ state: { sourceMode: "ode", duration: 250 }, revision: 7 });
    await store.getState().loadProjectFromServer("alpha", 7);
    expect(loadProject).toHaveBeenCalledWith("alpha", 7);
    expect(store.getState().sourceMode).toBe("ode");
    expect(store.getState().duration).toBe(250);
    expect(store.getState().projectRevision).toEqual({ name: "alpha", revision: 7 });
    expect(runRestoredExperiment).toHaveBeenCalledOnce();
    await store.getState().loadProjectFromServer("alpha");
    expect(vi.mocked(loadProject).mock.calls[1]).toEqual(["alpha", null]);
  });

  it("reports a load the server refuses, and shows no restored experiment", async () => {
    const { store, runRestoredExperiment } = projectStore();
    store.setState({ duration: 120 });
    vi.mocked(loadProject).mockRejectedValue(new Error(""));
    await store.getState().loadProjectFromServer("alpha");
    expect(store.getState().error).toBe("Project load failed");
    expect(store.getState().duration).toBe(120);
    expect(runRestoredExperiment).not.toHaveBeenCalled();
  });
});

it.each(["success", "conflict"] as const)("keeps the newer refused edit when an older branch returns %s", async outcome => {
  const { store } = projectStore();
  store.setState({ refusedEdit: { name: "alpha", state: {}, baseRevision: 1 } });
  let finish!: () => void;
  vi.mocked(branchRefusedEdit).mockImplementationOnce(() => new Promise((resolve, reject) => {
    finish = () => {
      if (outcome === "success") resolve({ branched: "copy" } as ProjectBranchResponse);
      else reject(new StudioRequestError("Branch already exists", 409, null));
    };
  }));
  const request = store.getState().keepRefusedEdit("copy");
  store.setState({ projectRevision: { name: "alpha", revision: 2 } });
  vi.mocked(saveProject).mockRejectedValueOnce(new StudioRequestError("Moved again", 409, null));
  await store.getState().saveProjectToServer("alpha");
  const newer = store.getState().refusedEdit;
  expect(newer?.baseRevision).toBe(2);
  finish();
  await request;
  expect(store.getState().refusedEdit).toBe(newer);
  expect(store.getState().projectBranchMessage).toBeNull();
  expect(store.getState().keepingRefusedEdit).toBe(false);
});

it("retains the newer open project when an older load fails later", async () => {
  const { store, runRestoredExperiment } = projectStore();
  let rejectEarlier!: (error: Error) => void;
  vi.mocked(loadProject).mockImplementationOnce(() => new Promise((_, reject) => { rejectEarlier = reject; }))
    .mockResolvedValueOnce({ state: { duration: 375 }, revision: 7 });
  const older = store.getState().loadProjectFromServer("older");
  await store.getState().loadProjectFromServer("newer");
  rejectEarlier(new Error("Older load failed"));
  await older;
  expect(store.getState().projectRevision).toEqual({ name: "newer", revision: 7 });
  expect(store.getState().duration).toBe(375);
  expect(store.getState().error).toBeNull();
  expect(runRestoredExperiment).toHaveBeenCalledOnce();
});
