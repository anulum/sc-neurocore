// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — whether an answer about a project still belongs to the work on the page

import type { SavedModelCompilerChoices } from "./modelCompilerPersistence";
import type { StudioProjectSnapshotInput } from "./studioProjectState";

/**
 * What a project keeps of the page and a person can edit. Two things a project also keeps are left out: a model or
 * a source is chosen, not edited, and `StudioWorkspaceVersions` counts those choices; the job a network waits for is
 * no work of the reader's.
 */
export type StudioEditableWork = Omit<StudioProjectSnapshotInput & SavedModelCompilerChoices,
  "sourceMode" | "selectedModelName" | "graphWorkspaceId" | "graphJobRecovery">;

/** Every field of that work. The type asks for all of them, so one added to a project cannot be left out here. */
const EDITABLE: Record<keyof StudioEditableWork, true> = {
  equations: true, threshold: true, reset: true, detection: true, odeParams: true, odeInit: true,
  equationIrConfig: true,
  modelParams: true, modelFunctionLowering: true, modelIntegrator: true, modelQFormat: true,
  dt: true, duration: true, current: true,
  protocol: true, frequencyHz: true, seed: true, trial: true, graphPopulations: true, graphProjections: true,
  synthTarget: true, trainingConfig: true, candidates: true,
};

/** What one store counts and notes, so that an answer can tell whether it still belongs to the work on the page. */
export interface StudioWorkspaceVersions {
  /** Projects and saved sessions asked for; a later one supersedes those before it. */
  load: number;
  /** Projects and saved sessions put on the page; a save binds only the one that submitted it. */
  opened: number;
  /** Models, templates, presets and sources the reader chose. */
  chosen: number;
  /** The work when a project was last asked for, with what the page itself has filled in since. */
  asked: Partial<StudioEditableWork>;
  /** Saves asked for. */
  saves: number;
  /** The save by which the page got the project it has open, or 0. */
  boundBy: number;
  /** The last save that was answered, by the work it submitted and the name it was for. */
  answered: Map<string, number>;
}

/**
 * The counters of a store in which nothing has been asked for yet.
 *
 * @returns The counters.
 */
export function studioWorkspaceVersions(): StudioWorkspaceVersions {
  return { load: 0, opened: 0, chosen: 0, asked: {}, saves: 0, boundBy: 0, answered: new Map() };
}

/**
 * Write a part of the work down for a comparison.
 *
 * A seed beyond the safe integers is held as a bigint, which plain JSON refuses.
 *
 * @param part - The part.
 * @returns Its text.
 */
const written = (part: unknown): string | undefined =>
  JSON.stringify(part, (_key, value: unknown) => typeof value === "bigint" ? value.toString() : value);

/**
 * Whether a person has edited the work on the page. An edit that was taken back is none.
 *
 * @param before - The work as it was.
 * @param now - The work as it is.
 * @returns Whether a field differs, compared as it would be stored.
 */
export function studioWorkEdited(before: Partial<StudioEditableWork>, now: StudioEditableWork): boolean {
  return (Object.keys(EDITABLE) as (keyof StudioEditableWork)[]).some((field) =>
    before[field] !== now[field] && written(before[field]) !== written(now[field]));
}

/** One save's place among the saves of its page. */
export interface StudioSaveTurn {
  /** Its number, which no other save of the page has. */
  readonly number: number;
  /** The work it submitted: the same for every save until another project or session is opened. */
  readonly work: number;
  /**
   * Note that the service accepted it.
   *
   * @returns Whether the page now has its project open: the work is still there, and no save asked for later was
   *   accepted before.
   */
  accepted: () => boolean;
  /**
   * Note that it was refused or lost.
   *
   * @returns Whether that still concerns the page. It does not once a later save of the same work under the same name
   *   was answered: what this one submitted is an earlier state of what that one did.
   */
  refused: () => boolean;
}

/**
 * Give a save its place. Saves may be answered in another order than they were asked for in.
 *
 * @param versions - The store's counters.
 * @param name - The project to save under.
 * @returns What its answer means for the page.
 */
export function studioSaveTurn(versions: StudioWorkspaceVersions, name: string): StudioSaveTurn {
  const work = versions.opened;
  const number = ++versions.saves;
  const key = JSON.stringify([work, name]);
  const answeredLast = (): boolean => {
    const last = versions.answered.get(key) ?? 0;
    if (number > last) versions.answered.set(key, number);
    return number > last;
  };
  return {
    number,
    work,
    accepted: () => {
      answeredLast();
      if (work !== versions.opened || number < versions.boundBy) return false;
      versions.boundBy = number;
      return true;
    },
    refused: answeredLast,
  };
}
