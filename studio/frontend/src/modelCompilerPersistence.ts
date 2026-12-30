// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Catalogue compiler choices in saved Studio workspaces

import type { ModelDetail } from "./api/types";
import { DEFAULT_MODEL_FUNCTION_LOWERING } from "./modelCompileConfig";
import { DEFAULT_PRECISION_Q_FORMAT, type StudioSimulationSourceMode } from "./studioSimulationConfig";

/** The optional compiler fields in a stored project or browser session. */
export interface SavedModelCompilerChoices {
  modelFunctionLowering?: string;
  modelIntegrator?: string;
  modelQFormat?: string;
}

/** The compiler choices available to the editor after restoration. */
interface RestoredModelCompilerChoices {
  modelFunctionLowering: string;
  modelIntegrator: string;
  modelQFormat: string;
  modelCompilerNotice: string | null;
}

/**
 * Capture authored choices, omitting fields the editor has yet to initialise.
 *
 * @param input - The current compiler options or an older saved workspace.
 * @returns The fields to store.
 */
export function snapshotModelCompilerChoices(input: SavedModelCompilerChoices): SavedModelCompilerChoices {
  return {
    ...(input.modelFunctionLowering ? { modelFunctionLowering: input.modelFunctionLowering } : {}),
    ...(input.modelIntegrator ? { modelIntegrator: input.modelIntegrator } : {}),
    ...(input.modelQFormat ? { modelQFormat: input.modelQFormat } : {}),
  };
}

/**
 * Read one stored choice while distinguishing an older snapshot from damaged data.
 *
 * @param value - The saved option.
 * @param label - The name used to identify it in an error.
 * @returns The original string or an absent field.
 * @throws {Error} When an explicit option is unreadable.
 */
function readChoice(value: unknown, label: string): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || value.length === 0 || value.trim() !== value) {
    throw new Error(`Saved RTL ${label} must be a non-empty option.`);
  }
  return value;
}

/**
 * Read the compiler settings from a workspace document.
 *
 * @param state - The saved JSON workspace.
 * @returns Explicit settings without supplying defaults ahead of model metadata.
 */
export function readModelCompilerChoices(state: Record<string, unknown>): SavedModelCompilerChoices {
  const lowering = readChoice(state.modelFunctionLowering, "function lowering");
  const integrator = readChoice(state.modelIntegrator, "integrator");
  const qFormat = readChoice(state.modelQFormat, "Q-format");
  return {
    ...(lowering === undefined ? {} : { modelFunctionLowering: lowering }),
    ...(integrator === undefined ? {} : { modelIntegrator: integrator }),
    ...(qFormat === undefined ? {} : { modelQFormat: qFormat }),
  };
}

/**
 * Bind the saved settings to the restored model.
 *
 * An absent setting uses the restored model's catalogue default. Explicit old
 * choices remain visible for resolution if that catalogue no longer offers
 * them. Compilation checks them against the current catalogue contract.
 *
 * @param saved - The restored document's explicit compiler settings.
 * @param detail - Restored catalogue metadata, once it has arrived.
 * @param sourceMode - The editor restored from the saved workspace.
 * @returns The new editor settings and any legacy migration notice.
 */
export function restoreModelCompilerChoices(
  saved: SavedModelCompilerChoices,
  detail: Pick<ModelDetail, "compile_configuration" | "integration_method"> | null,
  sourceMode: StudioSimulationSourceMode,
): RestoredModelCompilerChoices {
  const configuration = detail?.compile_configuration;
  const modelFunctionLowering = saved.modelFunctionLowering ?? (configuration ? DEFAULT_MODEL_FUNCTION_LOWERING : "");
  const modelIntegrator = saved.modelIntegrator ?? configuration?.default_integrator ?? detail?.integration_method ?? "";
  const fallbackQFormat = configuration
    ? (configuration.default_q_format ?? "")
    : (sourceMode === "ode" || detail !== null ? DEFAULT_PRECISION_Q_FORMAT : "");
  const modelQFormat = saved.modelQFormat ?? fallbackQFormat;
  const appliedDefaults = [];
  if (configuration) {
    if (saved.modelIntegrator === undefined) appliedDefaults.push(`integrator ${modelIntegrator}`);
    if (saved.modelQFormat === undefined) appliedDefaults.push(modelQFormat ? `Q-format ${modelQFormat}` : "an empty Q-format selection");
  }
  const notices = [];
  if (appliedDefaults.length > 0) {
    notices.push(`This saved workspace used the current catalogue defaults for ${appliedDefaults.join(" and ")}.`);
  }
  if (configuration && saved.modelFunctionLowering === undefined) {
    notices.push("No function choice was saved. Studio selected v2. Choose lut-v1 to reproduce an older table circuit.");
  }
  return {
    modelFunctionLowering,
    modelIntegrator,
    modelQFormat,
    modelCompilerNotice: notices.join(" ") || null,
  };
}
