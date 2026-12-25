// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio graph request builders
import type { SimulationSeedInput } from "./simulationSeed";

/**
 * The requests the network canvas sends, and the patches its answers produce.
 *
 * Two conventions run through this file. **Layout is not identity**: where a
 * population sits on the canvas is a drawing concern, and a move writes a
 * position and nothing else, so dragging a node can never change what the
 * network computes. And **the sign of a weight follows the source population's
 * declared type** -- Dale's principle as the population states it -- with the
 * server refusing a sign that disagrees rather than flipping it, because a
 * silently corrected weight is a network the reader did not ask for.
 *
 * The defaults here are starting points for a reader who has just added a
 * node, not recommendations: 80 excitatory to 20 inhibitory is the ratio the
 * literature starts from, and every value is visible and editable in the
 * panel.
 */

import type {
  GraphSimResult,
  NetworkGraph,
  PipelineResult,
  PopulationDrive,
  PopulationNode,
  ProjectionEdge,
  ProjectionRule,
  StudioNeuronType,
} from "./api/client";

export type { StudioNeuronType } from "./api/client";

/** Catalogue model every new population starts from (exact-flow hard-reset LIF). */
/** The neuron model a new population starts with. */
export const STUDIO_DEFAULT_POPULATION_MODEL = "SCLapicqueLIFNeuron";
/**
 * Constant drive of a new excitatory population. With the default model
 * (v_rest 0, threshold 1, resistance 1, tau 20 ms) a current of 1.2 settles at
 * v_inf = 1.2 above threshold and fires regularly; inhibitory populations start
 * without external input and are driven through projections only.
 */
export const STUDIO_DEFAULT_EXCITATORY_DRIVE: PopulationDrive = { kind: "constant", current: 1.2 };
/**
 * The share of the threshold one presynaptic spike moves a target of the
 * default model by, for a new excitatory projection.
 *
 * The public Network injects a projection's weight as drive for one step per
 * source spike, so the default model (tau 20 ms, resistance 1, threshold 1)
 * moves by about weight × dt / 20 per spike: the same weight is a five times
 * larger kick at dt 0.5 ms than at 0.1 ms. A fixed weight of 40, reasoned for
 * dt 0.1 ms, kicked a full threshold at the Studio's usual 0.5 ms and every
 * default network ran away (1290 Hz per neuron; 6340 Hz at dt 0.1 ms, where
 * the -1× inhibition could not hold it either).
 */
export const STUDIO_DEFAULT_PSP_FRACTION = 0.2;
/** Membrane time constant of the default population model, in ms. */
const STUDIO_DEFAULT_MODEL_TAU_MS = 20;
/**
 * How much stronger a new inhibitory projection is than an excitatory one.
 *
 * With four excitatory neurons per inhibitory one, inhibition balances
 * excitation only when each inhibitory synapse is at least four times as
 * strong (Brunel 2000, g > N_E / N_I). At g = 4 the default network settles
 * near 28 Hz (excitatory) and 50 Hz (inhibitory) at dt 0.5, 0.1 and 0.05 ms
 * alike; at g = 1 it saturates at every dt.
 */
export const STUDIO_DEFAULT_INHIBITION_RATIO = 4;

/**
 * Starting weight of a new excitatory projection at a given time step.
 *
 * @param dtMs - The time step the graph runs at, in ms.
 * @returns The weight whose one-step kick is
 *   {@link STUDIO_DEFAULT_PSP_FRACTION} of the default model's threshold.
 */
export function studioDefaultProjectionWeight(dtMs: number): number {
  return STUDIO_DEFAULT_PSP_FRACTION * STUDIO_DEFAULT_MODEL_TAU_MS / dtMs;
}

/** The connection probability a new random projection starts at. */
export const STUDIO_DEFAULT_PROJECTION_PROBABILITY = 0.2;

/** What the canvas sends to add a population. */
export interface StudioPopulationCreateRequest extends Record<string, unknown> {
  label: string;
  model: string;
  count: number;
  neuron_type: StudioNeuronType;
  x: number;
  y: number;
  drive: PopulationDrive;
}

/** What the canvas sends to add a projection. */
export interface StudioProjectionCreateRequest {
  source_id: string;
  target_id: string;
  weight: number;
  delay: number;
  rule: ProjectionRule;
  probability: number;
}

/** A graph as the canvas holds it: its populations and its projections. */
export interface StudioGraphElements {
  populations: PopulationNode[];
  projections: ProjectionEdge[];
}

/** A graph request has started: clear the error, show it running. */
export interface StudioGraphBusyStatePatch {
  busyWith: "Network pipeline" | "Network simulation";
  error: null;
  graphErrors?: [];
  /** Cleared with the messages: a located failure outlives nothing else. */
  graphIssues?: [];
  graphSimResult?: null;
  isSimulating: true;
  pipelineResult?: null;
  pipelineRunning?: true;
}

/** The pipeline finished, with its result. */
export interface StudioPipelineCompletedStatePatch {
  isSimulating: false;
  pipelineResult: PipelineResult;
  pipelineRunning: false;
}

/** The catalogue of models a population may use arrived. */
export interface StudioGraphModelsLoadedStatePatch {
  graphModels: string[];
}

/** A population was added. */
export interface StudioPopulationAddedStatePatch {
  graphPopulations: PopulationNode[];
}

/** A population changed. */
export interface StudioPopulationUpdatedStatePatch {
  graphPopulations: PopulationNode[];
}

/** A projection was added. */
export interface StudioProjectionAddedStatePatch {
  graphProjections: ProjectionEdge[];
}

/** A projection changed. */
export interface StudioProjectionUpdatedStatePatch {
  graphProjections: ProjectionEdge[];
}

/** A graph simulation finished, with its result. */
export interface StudioGraphSimulationCompletedStatePatch {
  graphSimResult: GraphSimResult;
  isSimulating: false;
}

/**
 * A whole graph was imported, replacing what was on the canvas.
 *
 * The timestep, duration and seed come with it when the graph states them: a
 * projection delay is a whole number of the graph's timesteps, and unstated
 * seeds are derived from the graph seed, so the network is only the same
 * network under them.
 */
export interface StudioGraphImportedStatePatch {
  activeTab: "canvas";
  graphPopulations: PopulationNode[];
  graphProjections: ProjectionEdge[];
  selectedPopulationId: null;
  selectedPopulationIds: string[];
  selectedProjectionId: null;
  dt?: number;
  duration?: number;
  seed?: number;
}

/** A graph request failed, with the message to show. */
export interface StudioGraphFailureStatePatch {
  error: string;
  isSimulating?: false;
}

/**
 * Build the graph payload a run is submitted with.
 *
 * The seed is omitted rather than sent as null when there is none, so the
 * server draws its own and the request says what it means.
 *
 * @param populations - The populations.
 * @param projections - The projections between them.
 * @param duration - How long to run, in milliseconds.
 * @param dt - The integration step, in milliseconds.
 * @param seed - The seed, or `null` to let the server choose.
 * @returns The graph to submit.
 * @throws {Error} When the shared seed draft is outside the graph API's uint32 domain.
 */
export function studioGraphRequest(
  populations: PopulationNode[],
  projections: ProjectionEdge[],
  duration: number,
  dt: number,
  seed: SimulationSeedInput | null = null,
): NetworkGraph {
  let graphSeed: number | undefined;
  if (seed !== null) {
    const integer = typeof seed === "bigint" ? seed
      : typeof seed === "number" && Number.isInteger(seed) ? BigInt(seed) : null;
    if (integer === null || integer < 0n || integer >= 2n ** 32n) {
      throw new Error("Network graph seed must be an integer in [0, 2^32)");
    }
    graphSeed = Number(integer);
  }
  return {
    populations,
    projections,
    duration,
    dt,
    ...(graphSeed === undefined ? {} : { seed: graphSeed }),
  };
}

/**
 * The pipeline has started.
 *
 * @returns The patch.
 */
export function studioPipelineStartState(): StudioGraphBusyStatePatch {
  return {
    busyWith: "Network pipeline",
    error: null,
    isSimulating: true,
    pipelineResult: null,
    pipelineRunning: true,
  };
}

/**
 * The pipeline finished.
 *
 * @param pipelineResult - What it produced.
 * @returns The patch.
 */
export function studioPipelineCompletedState(
  pipelineResult: PipelineResult,
): StudioPipelineCompletedStatePatch {
  return {
    isSimulating: false,
    pipelineResult,
    pipelineRunning: false,
  };
}

/**
 * A graph simulation has started.
 *
 * @returns The patch.
 */
export function studioGraphSimulationStartState(): StudioGraphBusyStatePatch {
  return {
    busyWith: "Network simulation",
    error: null,
    graphErrors: [],
    graphIssues: [],
    isSimulating: true,
  };
}

/**
 * A graph simulation finished.
 *
 * @param graphSimResult - What it produced.
 * @returns The patch.
 */
export function studioGraphSimulationCompletedState(
  graphSimResult: GraphSimResult,
): StudioGraphSimulationCompletedStatePatch {
  return {
    graphSimResult,
    isSimulating: false,
  };
}

/**
 * The model catalogue arrived.
 *
 * @param graphModels - The models a population may use.
 * @returns The patch.
 */
export function studioGraphModelsLoadedState(
  graphModels: string[],
): StudioGraphModelsLoadedStatePatch {
  return { graphModels };
}

/**
 * A population was added.
 *
 * @param graphPopulations - The populations as they stand.
 * @param population - The population the server created.
 * @returns The patch.
 */
export function studioPopulationAddedState(
  graphPopulations: PopulationNode[],
  population: PopulationNode,
): StudioPopulationAddedStatePatch {
  return {
    graphPopulations: [...graphPopulations, population],
  };
}

/**
 * A population changed.
 *
 * @param graphPopulations - The populations as they stand.
 * @param populationId - The population that changed.
 * @param updates - What changed about it.
 * @returns The patch.
 */
export function studioPopulationUpdatedState(
  graphPopulations: PopulationNode[],
  populationId: string,
  updates: Partial<PopulationNode>,
): StudioPopulationUpdatedStatePatch {
  return {
    graphPopulations: graphPopulations.map((population) =>
      population.id === populationId ? { ...population, ...updates } : population),
  };
}

/**
 * A projection was added.
 *
 * @param graphProjections - The projections as they stand.
 * @param projection - The projection the server created.
 * @returns The patch.
 */
export function studioProjectionAddedState(
  graphProjections: ProjectionEdge[],
  projection: ProjectionEdge,
): StudioProjectionAddedStatePatch {
  return {
    graphProjections: [...graphProjections, projection],
  };
}

/**
 * A projection changed.
 *
 * @param graphProjections - The projections as they stand.
 * @param projectionId - The projection that changed.
 * @param updates - What changed about it.
 * @returns The patch.
 */
export function studioProjectionUpdatedState(
  graphProjections: ProjectionEdge[],
  projectionId: string,
  updates: Partial<ProjectionEdge>,
): StudioProjectionUpdatedStatePatch {
  return {
    graphProjections: graphProjections.map((projection) =>
      projection.id === projectionId ? projectionWithUpdates(projection, updates) : projection),
  };
}

/**
 * Apply an editor's update to one projection, removing what it clears.
 *
 * The editor clears a field by giving it `undefined`: an emptied seed, or the
 * probability the all_to_all rule drops. A field left in the projection with
 * that value is not absent, and the project's evidence seal refuses it, which
 * refused the project export. A cleared field leaves the projection, as a
 * saved project is read back.
 *
 * @param projection - The projection as it stands.
 * @param updates - The editor's update.
 * @returns The projection with the update applied and cleared fields gone.
 */
function projectionWithUpdates(projection: ProjectionEdge, updates: Partial<ProjectionEdge>): ProjectionEdge {
  const updated: ProjectionEdge = { ...projection, ...updates };
  for (const field of Object.keys(updates) as (keyof ProjectionEdge)[]) {
    if (updates[field] === undefined) Reflect.deleteProperty(updated, field);
  }
  return updated;
}

/**
 * A graph was imported.
 *
 * @param graph - The imported network, with its step in milliseconds.
 * @param stepOf - Writes a step in milliseconds as the open experiment counts it.
 * @returns The patch, replacing the canvas entirely.
 */
export function studioGraphImportedState(
  graph: NetworkGraph, stepOf: (milliseconds: number) => number,
): StudioGraphImportedStatePatch {
  return {
    activeTab: "canvas",
    graphPopulations: graph.populations,
    graphProjections: graph.projections,
    // What was selected has left with the network it belonged to.
    selectedPopulationId: null, selectedPopulationIds: [], selectedProjectionId: null,
    ...(graph.dt === undefined ? {} : { dt: stepOf(graph.dt) }),
    ...(graph.duration === undefined ? {} : { duration: graph.duration }),
    ...(graph.seed === undefined ? {} : { seed: graph.seed }),
  };
}

/**
 * A graph request failed.
 *
 * @param error - What was thrown, which need not be an `Error`.
 * @param fallbackMessage - What to say when it carries no message.
 * @param options - Whether this failure also ends a run that was showing
 *   as busy.
 * @returns The patch.
 */
export function studioGraphFailureState(
  error: unknown,
  fallbackMessage: string,
  options: { clearBusy?: boolean } = {},
): StudioGraphFailureStatePatch {
  return {
    error: error instanceof Error && error.message.length > 0
      ? error.message
      : fallbackMessage,
    ...(options.clearBusy ? { isSimulating: false } : {}),
  };
}

/**
 * Build the request for a population the reader just added.
 *
 * The counts and the position are starting points, all of them visible and
 * editable in the panel: 80 excitatory against 20 inhibitory is where the
 * literature starts, not a recommendation this build is making.
 *
 * @param neuronType - Whether it excites or inhibits.
 * @param index - Which population this is, which sets where it is drawn.
 * @returns The request.
 */
export function studioDefaultPopulationRequest(
  neuronType: StudioNeuronType,
  index: number,
): StudioPopulationCreateRequest {
  return {
    label: neuronType === "excitatory" ? `Exc ${index}` : `Inh ${index}`,
    model: STUDIO_DEFAULT_POPULATION_MODEL,
    count: neuronType === "excitatory" ? 80 : 20,
    neuron_type: neuronType,
    x: 100 + index * 200,
    y: neuronType === "excitatory" ? 100 : 300,
    drive: neuronType === "excitatory" ? STUDIO_DEFAULT_EXCITATORY_DRIVE : { kind: "none" },
  };
}

/**
 * Build the request for a projection the reader just drew.
 *
 * The weight's sign follows the source population's declared type -- Dale's
 * principle as the population states it. The server refuses a sign that
 * disagrees rather than flipping it, because a silently corrected weight is a
 * network the reader did not ask for.
 *
 * @param sourceId - The population the projection leaves.
 * @param targetId - The population it reaches.
 * @param sourceNeuronType - What the source population declares itself to be.
 * @param dtMs - The time step the graph runs at, which sets the weight.
 * @returns The request.
 */
export function studioDefaultProjectionRequest(
  sourceId: string,
  targetId: string,
  sourceNeuronType: StudioNeuronType,
  dtMs: number,
): StudioProjectionCreateRequest {
  const excitatory = studioDefaultProjectionWeight(dtMs);
  return {
    source_id: sourceId,
    target_id: targetId,
    weight: sourceNeuronType === "inhibitory"
      ? -STUDIO_DEFAULT_INHIBITION_RATIO * excitatory
      : excitatory,
    delay: 0,
    rule: "random",
    probability: STUDIO_DEFAULT_PROJECTION_PROBABILITY,
  };
}

/**
 * Describe a population's input in one phrase.
 *
 * @param drive - The drive, if it has one.
 * @returns The phrase the canvas shows.
 */
export function studioPopulationDriveLabel(drive: PopulationDrive | undefined): string {
  if (!drive || drive.kind === "none") return "no input";
  if (drive.kind === "constant") return `I = ${drive.current}`;
  return `Poisson ${drive.rate_hz} Hz × ${drive.weight}`;
}

/**
 * Describe a projection in one phrase: its weight, its rule, its delay.
 *
 * A zero delay is left out rather than shown as `d=0ms`, because every
 * projection has a delay and only a non-zero one tells the reader
 * something.
 *
 * @param projection - The projection.
 * @returns The phrase the canvas shows.
 */
export function studioProjectionLabel(projection: ProjectionEdge): string {
  const rule = projection.rule === "all_to_all" ? "all" : `p=${projection.probability}`;
  const delay = projection.delay > 0 ? ` d=${projection.delay}ms` : "";
  return `w=${projection.weight} ${rule}${delay}`;
}

/** One population's new layout position after a canvas interaction. */
export interface StudioNodeMove {
  id: string;
  position: { x: number; y: number };
}

/**
 * Read which populations a batch of canvas node changes has moved.
 *
 * A move changes where a node is drawn and nothing else, which keeps layout
 * out of scientific identity. A position is reported only when it actually
 * differs, so a render that reasserts the same layout writes nothing, and a
 * node that is leaving reports none. The deletion itself is not read here: the
 * canvas reports it whole, with the projections that go too.
 *
 * @param changes - The change batch the canvas produced.
 * @param nextNodes - The nodes as the canvas library now holds them.
 * @param populations - The graph as it stands.
 * @returns Which populations moved, and where to.
 */
export function studioNodeMoves(
  changes: readonly { type: string; id?: string }[],
  nextNodes: readonly { id: string; position: { x: number; y: number } }[],
  populations: readonly PopulationNode[],
): StudioNodeMove[] {
  const leaving = new Set(changes.filter((change) => change.type === "remove").map((change) => change.id));
  const moves: StudioNodeMove[] = [];
  for (const node of nextNodes) {
    if (leaving.has(node.id)) {
      continue;
    }
    const population = populations.find((candidate) => candidate.id === node.id);
    if (
      population &&
      (population.position.x !== node.position.x || population.position.y !== node.position.y)
    ) {
      moves.push({ id: node.id, position: node.position });
    }
  }
  return moves;
}

/**
 * Read which projection is chosen after a batch of canvas edge changes.
 *
 * A frame drawn around populations reports every projection that touches them
 * as chosen, too. They go with their populations, so none of them becomes a
 * choice of its own, which would open an editor nobody asked for.
 *
 * @param changes - The change batch the canvas produced.
 * @param chosen - The projection chosen so far, or null.
 * @param framing - Whether a frame is being drawn around populations.
 * @returns The projection chosen now, or null when there is none any more.
 */
export function studioChosenProjection(
  changes: readonly { type: string; id?: string; selected?: boolean }[],
  chosen: string | null,
  framing: boolean,
): string | null {
  const choices = changes.filter((change) => change.type === "select");
  const taken = framing ? undefined : choices.find((change) => change.selected)?.id;
  if (taken !== undefined) return taken;
  return choices.some((change) => change.id === chosen && !change.selected) ? null : chosen;
}

/**
 * Remove populations with everything attached to them, and single projections.
 *
 * Both directions are removed. A projection whose source or target is gone
 * is not a projection, and leaving it would put an edge on the canvas with
 * one end attached to nothing.
 *
 * @param graph - The graph as it stands.
 * @param populationIds - The populations to remove.
 * @param projectionIds - The projections to remove besides those attached to them.
 * @returns The graph without them.
 */
export function studioGraphWithout(
  graph: StudioGraphElements,
  populationIds: readonly string[],
  projectionIds: readonly string[],
): StudioGraphElements {
  const populations = new Set(populationIds);
  const projections = new Set(projectionIds);
  return {
    populations: graph.populations.filter((population) => !populations.has(population.id)),
    projections: graph.projections.filter((projection) => !projections.has(projection.id)
      && !populations.has(projection.source) && !populations.has(projection.target)),
  };
}
