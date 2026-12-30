// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evolution results and their finite numeric fields

//! Preserve numeric fields so callers can read a completed run back.

use super::{Genome, LineageRecord};
use serde::{ser::Error, Deserialize, Serialize, Serializer};

/// Metrics for one completed generation, including newly born children.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GenerationStats {
    pub generation: i32,
    pub population_size: usize,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub diversity: f64,
    pub killed: usize,
    pub children: usize,
    pub extinctions: u64,
    pub safety_rejections: u64,
}

impl GenerationStats {
    /// Return the first unusable measurement in reporting order.
    pub(super) fn non_finite_field(&self) -> Option<&'static str> {
        [
            ("best_fitness", self.best_fitness),
            ("mean_fitness", self.mean_fitness),
            ("diversity", self.diversity),
        ]
        .into_iter()
        .find_map(|(name, value)| (!value.is_finite()).then_some(name))
    }
}

/// Final state or the snapshot of the first generation with a non-finite measurement.
///
/// The encoder rejects non-finite numbers before JSON can replace them with null.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvolveResult {
    #[serde(serialize_with = "encode_genomes")]
    pub final_population: Vec<Genome>,
    #[serde(serialize_with = "encode_generation_stats")]
    pub stats_per_generation: Vec<GenerationStats>,
    #[serde(serialize_with = "encode_genomes")]
    pub hall_of_fame: Vec<Genome>,
    #[serde(serialize_with = "encode_genomes")]
    pub pareto_front: Vec<Genome>,
    #[serde(serialize_with = "encode_lineage_records")]
    pub lineage: Vec<LineageRecord>,
    pub total_replications: u64,
    pub safety_checked: u64,
    pub safety_rejected: u64,
    pub extinction_count: u64,
}

/// Check the reported mean separately because a sum of finite scores can overflow.
fn encode_generation_stats<S: Serializer>(
    stats: &[GenerationStats],
    output: S,
) -> Result<S::Ok, S::Error> {
    for row in stats {
        if let Some(field) = row.non_finite_field() {
            return Err(S::Error::custom(format_args!(
                "non-finite {field} at generation {}",
                row.generation
            )));
        }
    }
    stats.serialize(output)
}

/// Mutation can overflow a continuous gene even when the topology passes the safety check.
fn encode_genomes<S: Serializer>(genomes: &[Genome], output: S) -> Result<S::Ok, S::Error> {
    for genome in genomes {
        let vector = genome.to_vector();
        if !genome.identity_deep.is_finite() || vector.iter().any(|gene| !gene.is_finite()) {
            return Err(S::Error::custom(format_args!(
                "non-finite genome at generation {}",
                genome.generation
            )));
        }
    }
    genomes.serialize(output)
}

/// Lineage entries retain the fitness at the time of the recorded event.
fn encode_lineage_records<S: Serializer>(
    records: &[LineageRecord],
    output: S,
) -> Result<S::Ok, S::Error> {
    for record in records {
        if !record.fitness.is_finite() {
            return Err(S::Error::custom(format_args!(
                "non-finite lineage.fitness at generation {}",
                record.generation
            )));
        }
    }
    records.serialize(output)
}
