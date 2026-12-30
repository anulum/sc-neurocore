// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Fixed-point evidence returned for a compiled model

/** The circuit that evaluates a model's mathematical functions. */
export type FunctionLowering = "v2" | "lut-v1";

/** Largest observed absolute difference over the valid encoded arguments of one call. */
export interface FunctionMeasurement {
  /** Valid argument tuples in the interval hull, including combinations that may be unreachable. */
  domain_cardinality: number;
  /** Tuples outside the mathematical domain, excluded before sampling. */
  excluded_domain_codes: number;
  codes_evaluated: number;
  exhaustive: boolean;
  /** Both errors are null when the function has no valid reference input. */
  max_error: number | null;
  max_error_lsb: number | null;
  /** Decoded operands of the largest observed difference, in call order. */
  max_error_at_inputs: number[];
  reference: string;
}

/** One occurrence in a source expression, including calls introduced by the integrator. */
export interface HardwareFunctionCall {
  location: string;
  /** One-based line and zero-based UTF-8 byte offset within this expression. */
  line: number;
  column: number;
  function: string;
  expression: string;
  /** A refused measurement has a reason instead of an accuracy record. */
  accuracy: FunctionMeasurement | null;
  refusal: string;
}

/**
 * What one model's generated RTL holds at one fixed-point format.
 *
 * `representable` is false when a value would wrap or a non-zero parameter,
 * constant, initial state or step would round to zero. `refusal` then names
 * each one. The bit-true mirror checks a finite set of co-simulation inputs.
 */
export interface HardwareNumericContract {
  schema_version: string;
  q_format: string;
  resolution: number;
  min_value: number;
  max_value: number;
  representable: boolean;
  refusal: string;
  bit_true_mirror: { available: boolean; refusal: string; evidence: string };
  not_stated: string[];
  /** Older services supplied only the per-format contract. */
  function_lowering?: FunctionLowering;
  function_calls?: HardwareFunctionCall[];
  /** Encoded operands, including any coefficient rounded by this format. */
  quantities?: HardwareOperand[];
  /** Absent on earlier services, null when the compiler cannot check the operands. */
  arithmetic_analysis?: HardwareArithmeticAnalysis | null;
}


/** A stored value and the effect of encoding it at the selected binary point. */
export interface HardwareOperand {
  kind: string;
  name: string;
  value: number;
  rtl_value: number;
  relative_error: number | null;
}

/** Signed integer codes are decimal strings, including values wider than a JavaScript number. */
export interface HardwareArithmeticLoss {
  description: string;
  line: number;
  column: number;
  before: [string, string];
  after: [string, string];
  occurrences: number;
  peak_required_bits: number;
}

/** Arithmetic checked for the first zero-drive transition of the compiled circuit. */
export interface HardwareArithmeticAnalysis {
  verdict: "proven_fit" | "possible_loss" | "witnessed_loss" | "unknown";
  fraction: number;
  losses: HardwareArithmeticLoss[];
  unknown: string[];
  wider_bits: number | null;
}
