// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — measured iCE40 graph qualification

//! Exact measured iCE40 graph identities and their conservative bounds.

use std::sync::LazyLock;

use crate::ir::{graph::ScGraph, printer, source};

use super::Ice40Estimate;

struct Case {
    identity: &'static str,
    block: &'static str,
    cells: u32,
    period_ps: Option<u32>,
}

impl Case {
    /// Read one generated row, including a missing route as an explicit absence of timing.
    fn parse(line: &'static str) -> Option<Self> {
        let mut fields = line.split('\t');
        let identity = fields.next()?;
        let block = fields.next()?;
        let cells = fields.next()?.parse().ok()?;
        let period_ps = match fields.next()? {
            "-" => None,
            period => Some(period.parse().ok()?),
        };
        if fields.next().is_some()
            || identity.len() != 64
            || !identity.bytes().all(|b| b.is_ascii_hexdigit())
            || !matches!(block, "dense" | "lif" | "synapse")
            || cells == 0
            || period_ps == Some(0)
        {
            return None;
        }
        Some(Self {
            identity,
            block,
            cells,
            period_ps,
        })
    }
}

static CASES: LazyLock<Option<Vec<Case>>> = LazyLock::new(|| {
    let cases: Vec<Case> = include_str!("ice40_qualified.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(Case::parse)
        .collect::<Option<_>>()?;
    cases
        .windows(2)
        .all(|pair| pair[0].identity < pair[1].identity)
        .then_some(cases)
});

/// Find the bound of the exact measured graph without discarding port identities.
pub(super) fn estimate(graph: &ScGraph) -> Option<Ice40Estimate> {
    // The measured Dense and LIF graphs have six operations, and synapses have seven.
    if !matches!(graph.ops.len(), 6 | 7) {
        return None;
    }
    let identity = source::digest(printer::print_without_source(graph).as_bytes());
    let cases = CASES.as_ref()?;
    let index = cases
        .binary_search_by_key(&identity.as_str(), |case| case.identity)
        .ok()?;
    let case = &cases[index];
    Some(match case.period_ps {
        Some(period) => Ice40Estimate::Calibrated {
            block: case.block,
            logic_cells: case.cells,
            critical_path_ns: f64::from(period) / 1000.0,
        },
        None => Ice40Estimate::Unavailable {
            reason: "the measured graph exceeded capacity before routing".to_string(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::CASES;
    use crate::ir::{ice40_estimate, parser};

    #[test]
    fn generated_table_covers_the_complete_measured_cohort() {
        let cases = CASES.as_ref().expect("valid sorted measured table");
        assert_eq!(cases.len(), 872);
        assert!(cases.iter().any(|case| case.period_ps.is_some()));
        assert!(cases.iter().any(|case| case.period_ps.is_none()));
    }

    #[test]
    fn native_report_looks_up_an_exact_graph_at_the_measured_clock() {
        let graph = parser::parse(
            r#"sc.graph @lif_calibration {
  %0 = sc.input "current" : fixed<12,3>
  %1 = sc.input "leak" : fixed<12,3>
  %2 = sc.input "gain" : fixed<12,3>
  %3 = sc.input "noise" : fixed<12,3>
  %4 = sc.lif_step %0, leak=%1, gain=%2, noise=%3, dw=12, frac=3, vr=0, reset=0, vt=-2048, rp=0 : (bool, fixed<12,3>)
  sc.output "spike" %4
}
"#,
        )
        .expect("measured LIF graph");
        let report = ice40_estimate::report(&graph, 12).expect("valid clock");
        assert_eq!(
            report.estimate,
            super::Ice40Estimate::Calibrated {
                block: "lif",
                logic_cells: 52,
                critical_path_ns: 18.770,
            }
        );
        assert_eq!(
            ice40_estimate::report(&graph, 24)
                .expect("valid clock")
                .meets_timing(),
            None
        );
    }
}
