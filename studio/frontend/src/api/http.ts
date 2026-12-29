// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio frontend API
// HTTP transport for Studio /api (auth token, JSON helpers).

import { measuredText } from "../measuredText";
import { parseStudioJson, stringifyStudioJson } from "../studioJson";
import { refusalText, tryAgainText } from "./refusalText";

/** Prefix every Studio route shares. */
const BASE = "/api";

/** The bearer token the Studio was last signed in with, if any. */
let studioAuthToken: string | null = null;

/**
 * Set or clear the token every later request is sent with.
 *
 * @param token - The bearer token, or `null` to sign out.
 */
export function setStudioAuthToken(token: string | null): void {
  studioAuthToken = token;
}

/**
 * Carry the token into a WebSocket handshake, which has no headers.
 *
 * The browser's WebSocket API sends no `Authorization` header, so the token
 * travels as a subprotocol the server reads back. An unauthenticated socket
 * sends no subprotocol at all rather than an empty one, which a server is
 * entitled to reject.
 *
 * @param token - The token to send; defaults to the one currently set.
 * @returns The subprotocols to open the socket with, or `undefined` when there
 *   is no token.
 */
export function progressWebSocketProtocols(token: string | null = studioAuthToken): string[] | undefined {
  if (token === null) {
    return undefined;
  }
  return ["studio-auth", `studio-bearer.${token}`];
}

/**
 * The authorisation header for a request, empty when signed out.
 *
 * @returns Headers to spread into a request, which is empty rather than
 *   carrying an empty token.
 */
export function authHeaders(): Record<string, string> {
  return studioAuthToken === null ? {} : { Authorization: `Bearer ${studioAuthToken}` };
}

/**
 * A failed Studio request, carrying the status and the structured detail.
 *
 * FastAPI returns `detail` as an object for errors that have more to say than
 * a sentence — a save conflict names the revision that is actually current.
 * `new Error(detail)` would stringify that to "[object Object]", so the
 * message is read out of the object and the object itself is kept for callers
 * that need to act on it.
 */
export class StudioRequestError extends Error {
  /** HTTP status the server answered with. */
  readonly status: number;
  /** The `detail` the server sent, whatever shape it was in. */
  readonly detail: unknown;

  /**
   * Build the error from what the server actually said.
   *
   * @param message - The sentence read out of the detail, for display.
   * @param status - The HTTP status.
   * @param detail - The detail itself, kept for callers that act on it.
   */
  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.name = "StudioRequestError";
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Say one fault in the shape of a request.
 *
 * @param fault - An entry of the list the server refuses such a request with.
 * @returns The field and the rule it breaks, or nothing when the entry has no rule.
 */
function shapeFault(fault: unknown): string {
  if (typeof fault !== "object" || fault === null) return "";
  const { loc, msg } = fault as { loc?: unknown; msg?: unknown };
  if (typeof msg !== "string") return "";
  // The place starts with the part of the request ("body", "query"), which means nothing to the reader.
  const field = Array.isArray(loc) ? loc.slice(1).join(".") : "";
  return field && msg ? `${field}: ${msg}` : msg;
}

/**
 * Say why one value was refused, with the place that it stands in.
 *
 * A reason such as "unknown parameter" means nothing without its place. One that names the place itself stands alone, and
 * a model that the service does not know is named by its name. Where the `field` is a list, the `index` says which of its
 * records is refused, and the reason seldom does: it is always said, counted from one.
 *
 * @param reason - What the service says of the value.
 * @param detail - The refusal it stands in, which may have the `field`, the `index` in it and the `model`.
 * @returns The sentence.
 */
function placedReason(reason: string, { field, index, model }: Record<string, unknown>): string {
  const place = field === "name" && typeof model === "string" ? model : field;
  if (typeof place !== "string" || place === "") return reason;
  if (typeof index === "number") return `${place.replaceAll("_", " ")}, record ${String(index + 1)}: ${reason}`;
  return reason.split(/[^\w.]+|\.(?!\w)/).includes(place) ? reason : `${place}: ${reason}`;
}

/**
 * Read a displayable sentence out of a server's `detail`.
 *
 * A numerical model failure arrives as structured fields (`model`, `backend`,
 * `step`, `time_ms`, `diagnostic`) under the code `model_simulation_failed`;
 * the Studio showed only that code. It is now said in full. A refusal with
 * several reasons lists them under `errors`, and all of them are said. A
 * request of a refused shape arrives as a list with the place (`loc`) and the
 * rule (`msg`) of every fault, and each is said with the field it is about, as
 * is a `reason` beside a `field`. Work that failed is said with the number of
 * its job, by which the record of it is found. A code that stands alone is said
 * in words.
 *
 * @param detail - The `detail` field, of any shape.
 * @returns A sentence to show, or `null` when the detail says nothing usable.
 */
export function detailText(detail: unknown): string | null {
  if (typeof detail === "string" && detail.length > 0) {
    return refusalText(detail);
  }
  if (Array.isArray(detail)) {
    const faults = detail.map(shapeFault).filter((fault) => fault.length > 0);
    if (faults.length > 0) return faults.join("; ");
  } else if (typeof detail === "object" && detail !== null) {
    const record = detail as Record<string, unknown>;
    if (record.error === "model_simulation_failed") {
      const model = typeof record.model === "string" ? record.model : "The model";
      const backend = typeof record.backend === "string" ? ` (${record.backend})` : "";
      const step = typeof record.step === "number" ? ` at step ${String(record.step)}` : "";
      const time = typeof record.time_ms === "number" ? ` (${measuredText(record.time_ms, 1)} ms)` : "";
      const why = typeof record.diagnostic === "string" && record.diagnostic.length > 0
        ? `: ${record.diagnostic}` : "";
      return `${model}${backend} simulation failed${step}${time}${why}.`;
    }
    // The sentence stands under `message` or, without one, under `reason`; beside it stands the code.
    for (const key of ["message", "reason", "error"]) {
      const value = record[key];
      if (typeof value === "string" && value.length > 0) {
        const sentence = key === "reason" ? placedReason(refusalText(value), record) : refusalText(value);
        return record.error === "studio_job_failed" && typeof record.job_id === "string" ? `${sentence.replace(/[^.]$/, "$&.")} Job ${record.job_id}.` : sentence;
      }
    }
    if (Array.isArray(record.errors)) {
      const reasons = record.errors.filter((reason) => typeof reason === "string" && reason.length > 0);
      if (reasons.length > 0) return reasons.map(refusalText).join("; ").replaceAll(".; ", ". ");
    }
  }
  return null;
}

/**
 * Say why a request failed.
 *
 * @param detail - The `detail` field of the answer, of any shape.
 * @param status - The HTTP status, used when the detail says nothing usable.
 * @returns A sentence to show, never an empty string.
 */
export function errorMessage(detail: unknown, status: number): string {
  return detailText(detail) ?? String(status);
}

/** How a gateway answers, such as the server that hands out the page, when it does not reach the service. */
const GATEWAY_ALONE: readonly number[] = [502, 503, 504];

/**
 * Turn a failed response into the error the callers expect.
 *
 * The service answers in JSON. Any other body comes from somebody in between:
 * a gateway that does not reach the service is said in words, and everything
 * else falls back to the status text, so that an error page does not become an
 * unhandled parse failure. When the answer says how long to wait, the sentence
 * says it too.
 *
 * @param r - The failed response.
 * @returns The error to throw.
 */
async function requestError(r: Response): Promise<StudioRequestError> {
  const body: unknown = await r.text().then(parseStudioJson).catch(() => ({
    detail: GATEWAY_ALONE.includes(r.status)
      ? "The service behind this page does not answer. Check that it runs, then try again." : r.statusText,
  }));
  const detail =
    typeof body === "object" && body !== null ? (body as { detail?: unknown }).detail : undefined;
  const sentence = errorMessage(detail, r.status), wait = Number(r.headers.get("Retry-After"));
  return new StudioRequestError(wait > 0 ? `${sentence} ${tryAgainText(wait)}` : sentence, r.status, detail);
}

/**
 * Read a successful response's JSON, or throw what the server said.
 *
 * **`T` is asserted, not checked, and that is a decision rather than an
 * oversight.** Nothing here can know whether the server agreed. The rule this
 * codebase follows is: *validate where a payload becomes evidence, assert
 * elsewhere.* Analysis job receipts, poll records and results, model-scan
 * payloads, training checkpoints and graph documents each go through a
 * validator that reads them field by field and refuses what it cannot read,
 * because those are the payloads whose contents someone later cites. The rest
 * — panel data, listings, status blocks — are asserted, and a server that
 * renames a field there shows a blank rather than a false claim.
 *
 * The consequence to know when reading a route module: a type on one of these
 * calls is what the browser *expects*, not what it verified. A guard on one
 * field of an unvalidated response defends nothing, because the field beside
 * it is dereferenced unguarded; if a payload needs checking, it needs a
 * validator, not a conditional.
 *
 * @param r - The response.
 * @returns The parsed body, as the caller's `T`.
 * @throws {StudioRequestError} When the response is not a success.
 */
export async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    throw await requestError(r);
  }
  return parseStudioJson(await r.text()) as T;
}

/**
 * POST JSON to a Studio route.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @param body - The value to send as JSON.
 * @returns The parsed response body.
 */
export function post<T>(path: string, body: unknown): Promise<T> {
  return postJsonText<T>(path, stringifyStudioJson(body));
}

/**
 * Send a JSON document to a Studio route.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @param body - The document.
 * @returns The response, whatever its status.
 */
function sendJsonText(path: string, body: string): Promise<Response> {
  return fetch(`${BASE}${path}`, {
    method: "POST", headers: { "Content-Type": "application/json", ...authHeaders() },
    body,
  });
}

/**
 * Send validated JSON without changing numeric tokens covered by a digest.
 *
 * @param path - Route below /api.
 * @param body - Original JSON document.
 * @returns The decoded response.
 */
export function postJsonText<T>(path: string, body: string): Promise<T> {
  return sendJsonText(path, body).then((r) => json<T>(r));
}

/**
 * POST JSON to a Studio route that answers with a file to keep.
 *
 * The file is handed on as the service wrote it. Parsed here and written again, `-0.0` would become `0`, and a digest
 * over the numbers of the file would no longer fit them.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @param body - The value to send as JSON.
 * @returns The bytes of the answer.
 */
export function postForBlob(path: string, body: unknown): Promise<Blob> {
  return sendJsonText(path, stringifyStudioJson(body)).then((r) => blob(r));
}

/**
 * PATCH JSON to a Studio route.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @param body - The value to send as JSON.
 * @returns The parsed response body.
 */
export function patch<T>(path: string, body: unknown): Promise<T> {
  return fetch(`${BASE}${path}`, {
    method: "PATCH", headers: { "Content-Type": "application/json", ...authHeaders() },
    body: stringifyStudioJson(body),
  }).then((r) => json<T>(r));
}

/**
 * GET JSON from a Studio route.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @returns The parsed response body.
 */
export function get<T>(path: string): Promise<T> {
  return fetch(`${BASE}${path}`, { headers: authHeaders() }).then((r) => json<T>(r));
}

/**
 * Read a successful response's bytes, or throw what the server said.
 *
 * @param r - The response.
 * @returns The body as a blob.
 * @throws {StudioRequestError} When the response is not a success.
 */
export async function blob(r: Response): Promise<Blob> {
  if (!r.ok) {
    throw await requestError(r);
  }
  return r.blob();
}

/**
 * GET a file from a Studio route.
 *
 * @param path - Route below `/api`, beginning with a slash.
 * @returns The body as a blob.
 */
export function getBlob(path: string): Promise<Blob> {
  return fetch(`${BASE}${path}`, { headers: authHeaders() }).then((r) => blob(r));
}

/**
 * Encode an artefact path for a URL without losing its separators.
 *
 * `encodeURIComponent` on the whole path would escape the slashes too, which
 * turns a nested artefact into a single segment the server cannot find; each
 * segment is encoded on its own instead.
 *
 * @param path - A slash-separated artefact path.
 * @returns The same path with each segment percent-encoded.
 */
export function encodeArtifactPath(path: string): string {
  return path.split("/").map((segment) => encodeURIComponent(segment)).join("/");
}
