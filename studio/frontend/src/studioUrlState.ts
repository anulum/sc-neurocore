// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio share URL state codec
import { parseStudioJson, stringifyStudioJson } from "./studioJson";
import type { ModelParameters } from "./modelInputs";
import type { EventDetection } from "./studioEquationText";

/**
 * Putting a workspace in a link, and reading one back out of a link.
 *
 * The state is base64 in the URL **fragment**, which is the part a browser
 * never sends to a server. A shared link therefore carries the reader's setup
 * without it appearing in anyone's access log.
 *
 * Reading is deliberately narrow. A link is an untrusted document from an
 * unknown sender, so decoding refuses anything malformed by returning `null`
 * -- never a partly-applied state -- and restores only four fields: the model,
 * the current, the duration and the protocol. The payload carries more, and a
 * later build may widen this, but a link should not be able to replace
 * equations or parameters in a workspace someone is already using.
 *
 * The keys are one and two characters because the whole payload has to fit in
 * a URL that survives being pasted into a chat client.
 */

/** Whether the shared workspace was driven by a model or by an ODE. */
export type StudioUrlSourceMode = "model" | "ode";

/** The workspace being shared, as the panel holds it. */
export interface StudioShareUrlInput {
  sourceMode: StudioUrlSourceMode;
  selectedModelName: string;
  equations: string[];
  threshold: string;
  reset: string;
  detection: EventDetection;
  modelParams: ModelParameters;
  odeParams: Record<string, number>;
  odeInit: Record<string, number>;
  dt: number;
  duration: number;
  current: number;
  protocol: string;
}

/**
 * The parts of the address a share link is built from. Declared rather than
 * taking `Location`, so a test can supply one.
 */
export interface StudioShareUrlLocation {
  origin: string;
  pathname: string;
}

/** The one clipboard call this module makes. */
export interface StudioShareUrlClipboard {
  writeText(text: string): Promise<void>;
}

/**
 * The workspace as it travels in the fragment. The names are short because the
 * whole payload has to survive being pasted into a chat client.
 */
export interface StudioShareUrlPayload {
  m: StudioUrlSourceMode;
  mn: string;
  eq: string[];
  th: string;
  rs: string;
  /** How spikes are counted, where it is not `level`. */
  dn?: EventDetection;
  p: ModelParameters;
  i: Record<string, number>;
  dt: number;
  d: number;
  c: number;
  pr: string;
}

/**
 * What a link is allowed to set on startup: the model, the current, the
 * duration and the protocol. The payload carries more; a link deliberately
 * cannot replace equations or parameters.
 */
export interface StudioStartupHashState {
  selectedModelName: string;
  current: number;
  duration: number;
  protocol: string;
}

/**
 * Whether a value is a plain object.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read a finite number.
 *
 * @param value - The decoded value.
 * @param fallback - What to use instead.
 * @returns The number, zero included.
 */
function finiteNumberOrDefault(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

/**
 * Reduce a workspace to what travels in the link.
 *
 * Only the active parameter set is carried: sharing both would double the
 * payload to describe a run that used one of them.
 *
 * @param input - The workspace.
 * @returns The payload.
 */
export function studioShareUrlPayload(input: StudioShareUrlInput): StudioShareUrlPayload {
  return {
    m: input.sourceMode,
    mn: input.selectedModelName,
    eq: input.equations,
    th: input.threshold,
    rs: input.reset,
    ...(input.detection === "level" ? {} : { dn: input.detection }),
    p: input.sourceMode === "model" ? input.modelParams : input.odeParams,
    i: input.odeInit,
    dt: input.dt,
    d: input.duration,
    c: input.current,
    pr: input.protocol,
  };
}

/**
 * Encode a payload for the fragment.
 *
 * Base64 takes single bytes, and an equation may hold any letter. Letters outside ASCII are written as JSON
 * escapes, which every reader of a link understands, those of earlier links too.
 *
 * @param payload - The payload.
 * @param encodeBase64 - The encoder; the browser's `btoa` by default.
 * @returns The encoded text.
 */
export function encodeStudioSharePayload(
  payload: StudioShareUrlPayload,
  encodeBase64: (payload: string) => string = btoa,
): string {
  return encodeBase64(stringifyStudioJson(payload).replace(/[\u0080-\uffff]/g,
    (unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`));
}

/**
 * Build the link that shares a workspace.
 *
 * @param input - The workspace.
 * @param location - The address to build it against.
 * @param encodeBase64 - The encoder; the browser's `btoa` by default.
 * @returns The link.
 */
export function buildStudioShareUrl(
  input: StudioShareUrlInput,
  location: StudioShareUrlLocation,
  encodeBase64: (payload: string) => string = btoa,
): string {
  const encodedState = encodeStudioSharePayload(studioShareUrlPayload(input), encodeBase64);
  return `${location.origin}${location.pathname}#${encodedState}`;
}

/**
 * Build the link and put it on the clipboard.
 *
 * The clipboard write is not awaited: the link is returned immediately so
 * the panel can show it whether or not the copy is permitted.
 *
 * @param input - The workspace.
 * @param location - The address to build it against.
 * @param clipboard - Where to write it.
 * @param encodeBase64 - The encoder; the browser's `btoa` by default.
 * @returns The link.
 */
export function copyStudioShareUrl(
  input: StudioShareUrlInput,
  location: StudioShareUrlLocation,
  clipboard: StudioShareUrlClipboard,
  encodeBase64: (payload: string) => string = btoa,
): string {
  const url = buildStudioShareUrl(input, location, encodeBase64);
  void clipboard.writeText(url);
  return url;
}

/**
 * Read a workspace out of a link's fragment.
 *
 * Anything malformed returns `null` rather than a partly-applied state: a
 * link is an untrusted document, and half of one is worse than none.
 *
 * @param hash - The fragment, with or without its leading `#`.
 * @param decodeBase64 - The decoder; the browser's `atob` by default.
 * @returns The four fields a link may set, or `null`.
 */
export function decodeStudioStartupHash(
  hash: string,
  decodeBase64: (payload: string) => string = atob,
): StudioStartupHashState | null {
  const encodedState = hash.startsWith("#") ? hash.slice(1) : hash;
  if (encodedState.length === 0) {
    return null;
  }
  try {
    const decodedState: unknown = parseStudioJson(decodeBase64(encodedState));
    if (!isRecord(decodedState)) {
      return null;
    }
    if (
      (decodedState.m !== "model" && decodedState.m !== "ode")
      || typeof decodedState.mn !== "string"
      || decodedState.mn.length === 0
    ) {
      return null;
    }
    return {
      selectedModelName: decodedState.mn,
      current: finiteNumberOrDefault(decodedState.c, 10),
      // A zero current is a run of its own; a zero duration is no run at all.
      duration: finiteNumberOrDefault(decodedState.d, 100) || 100,
      protocol: typeof decodedState.pr === "string" && decodedState.pr.length > 0
        ? decodedState.pr
        : "constant",
    };
  } catch {
    return null;
  }
}

/** The fragment prefix of a link that opens one catalogue model. */
export const MODEL_LINK_PREFIX = "model=";

/**
 * Build the readable link that opens one model.
 *
 * Unlike a share link it carries only the model's catalogue identity, in
 * plain text, so it reads as what it is and stays valid while the share
 * payload format changes.
 *
 * @param modelName - The catalogue identity.
 * @param location - The address to build it against.
 * @returns The link.
 */
export function buildModelLinkUrl(modelName: string, location: StudioShareUrlLocation): string {
  return `${location.origin}${location.pathname}#${MODEL_LINK_PREFIX}${encodeURIComponent(modelName)}`;
}

/**
 * Read the model a model link names.
 *
 * @param hash - The fragment, with or without its leading `#`.
 * @returns The model name, or `null` when the fragment is not a model link
 *   or its name does not decode.
 */
export function decodeModelLinkHash(hash: string): string | null {
  const fragment = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!fragment.startsWith(MODEL_LINK_PREFIX)) return null;
  try {
    const name = decodeURIComponent(fragment.slice(MODEL_LINK_PREFIX.length));
    return name.length > 0 ? name : null;
  } catch {
    return null;
  }
}
