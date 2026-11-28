// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — SC Compute Graph IR

//! # SC Compute Graph IR
//!
//! A Rust-native intermediate representation for stochastic computing
//! pipelines. The IR captures the semantics of the planned MLIR "sc"
//! dialect (Blueprint §5) and can be lowered directly to synthesizable
//! SystemVerilog or to typed HW/Comb/Seq MLIR for CIRCT lowering. The
//! public parser/printer retain a separate compute-graph text format.
//!
//! # Design Principles
//!
//! - **SSA**: Every operation has a unique ID; terminators do not produce data values.
//! - **Typed**: All data values carry an `ScType` for static verification.
//! - **Acyclic**: The operation list forms a DAG (verified by `verify()`).
//! - **Portable**: Typed Rust enums and structs; source checksums use the crate's SHA-256 dependency.

pub(crate) mod arithmetic_contract;
pub(crate) mod bindings;
pub mod builder;
pub(crate) mod constant_words;
pub(crate) mod dense_contract;
pub mod emit_mlir;
pub mod emit_sv;
pub(crate) mod fpga_calibration_data;
pub(crate) mod fpga_calibration_domain;
pub(crate) mod fpga_calibration_model;
pub(crate) mod fpga_calibration_report;
pub mod graph;
pub mod ice40_calibration;
pub mod ice40_estimate;
pub(crate) mod identifiers;
pub(crate) mod kernel_contract;
pub(crate) mod neuron_contract;
pub mod parser;
pub mod printer;
pub mod qformat;
pub mod runtime_check;
pub mod source;
pub(crate) mod state_contract;
pub(crate) mod stream_contract;
pub mod sv_target;
pub(crate) mod type_contract;
pub mod verify;
pub mod word;
pub(crate) mod word_contract;
