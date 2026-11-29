// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — graph_dimensions_and_determinism.rs

//! Bounded dimension refusals, original CSR regression and thread invariance.

use arbitrary::{Arbitrary, Unstructured};
use sc_neurocore_engine::graph::{CsrMatrix, StochasticGraphLayer};

#[test]
fn row_count_overflow_is_an_error_without_a_panic() {
    let result = std::panic::catch_unwind(|| CsrMatrix::new(vec![], vec![], vec![], usize::MAX, 0));
    assert!(result.is_ok(), "CSR row-count overflow must return Err");
    assert!(result.unwrap().is_err());
}

#[test]
#[should_panic(expected = "matrix dimensions overflow")]
fn dense_conversion_rejects_overflow_before_indexing_or_allocating() {
    CsrMatrix::from_dense(&[], 2, usize::MAX / 2 + 1, 0.0);
}

#[test]
#[should_panic(expected = "matrix dimensions overflow")]
fn sparse_expansion_rejects_dense_product_overflow() {
    let csr = CsrMatrix::new(vec![0, 0, 0], vec![], vec![], 2, usize::MAX / 2 + 1).unwrap();
    csr.to_dense();
}

#[test]
#[should_panic(expected = "adjacency dimensions overflow")]
fn dense_graph_rejects_adjacency_overflow() {
    StochasticGraphLayer::new(vec![], usize::MAX, 0, 1);
}

#[test]
#[should_panic(expected = "weight dimensions overflow")]
fn graph_weights_reject_overflow_before_allocation() {
    StochasticGraphLayer::new(vec![], 0, usize::MAX, 1);
}

#[test]
fn original_csr_artifact_is_decoded_and_rejected_without_panic() {
    // Original libFuzzer regression: SHA-256 3e9ee160954432f15ae9cb32dc67b688caeb30327c508504db6cc542dd1ae342.
    // The corpus file is ignored by Git; embed the exact bytes so clean clones can run it.
    let bytes: &[u8] = &[
        61, 255, 37, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1,
        0, 0, 0, 255, 255, 255, 255, 255, 255, 181, 181, 181, 181, 181, 181, 181, 181, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 4, 105, 181, 181, 181, 10, 181, 157, 255, 255, 255, 157, 157, 157,
        161, 161, 161, 161, 157, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        253, 253, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 253,
        253, 253, 253, 253, 253, 10, 122, 253, 255, 255, 255, 255, 255, 255, 255, 129, 129, 129,
        129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129,
        129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 122,
        10, 253, 253, 253, 253, 253, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 255, 255,
        255, 253, 253, 10, 255, 122,
    ];
    let mut raw = Unstructured::new(bytes);
    let (offsets, columns, values, rows, cols) =
        <(Vec<usize>, Vec<usize>, Vec<f64>, u8, u8)>::arbitrary(&mut raw)
            .expect("original tuple decodes with the fuzz target's arbitrary version");
    let result = std::panic::catch_unwind(|| {
        CsrMatrix::new(
            offsets,
            columns,
            values,
            usize::from(rows),
            usize::from(cols),
        )
    });
    assert!(result.is_ok(), "the original CSR tuple must not panic");
    assert!(
        result.unwrap().is_err(),
        "the malformed original tuple must be refused"
    );
}

fn bits(values: Vec<f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

#[test]
fn dense_and_sparse_graph_passes_are_bit_invariant_across_thread_counts() {
    let n = 9;
    let features = 5;
    let adjacency: Vec<f64> = (0..n * n)
        .map(|index| {
            if index / n == 8 || index % 3 == 0 {
                0.0
            } else {
                (index % 7 + 1) as f64 / 8.0
            }
        })
        .collect();
    let input: Vec<f64> = (0..n * features)
        .map(|index| (index % 11) as f64 / 11.0)
        .collect();
    let dense = StochasticGraphLayer::new(adjacency.clone(), n, features, 17);
    let csr = CsrMatrix::from_dense(&adjacency, n, n, 0.0);
    let sparse = StochasticGraphLayer::new_sparse(csr, features, 17).unwrap();
    for graph in [&dense, &sparse] {
        let mut expected_rate = None;
        let mut expected_sc = None;
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let rate = pool.install(|| bits(graph.forward(&input).unwrap()));
            let stochastic: Vec<Vec<u64>> = [1, 63, 64, 65, 129, 257]
                .into_iter()
                .map(|length| pool.install(|| bits(graph.forward_sc(&input, length, 123).unwrap())))
                .collect();
            if let Some(previous) = &expected_rate {
                assert_eq!(&rate, previous);
            } else {
                expected_rate = Some(rate);
            }
            if let Some(previous) = &expected_sc {
                assert_eq!(&stochastic, previous);
            } else {
                expected_sc = Some(stochastic);
            }
        }
    }
}

#[test]
fn sparse_graph_refuses_weight_and_feature_overflow_as_errors() {
    for nodes in [0, 2] {
        let csr = CsrMatrix::new(vec![0; nodes + 1], vec![], vec![], nodes, nodes).unwrap();
        let result =
            std::panic::catch_unwind(|| StochasticGraphLayer::new_sparse(csr, usize::MAX, 1));
        assert!(result.is_ok());
        assert!(result.unwrap().is_err());
    }
}

#[test]
#[should_panic(expected = "adjacency dimensions overflow")]
fn automatic_storage_refuses_adjacency_overflow() {
    StochasticGraphLayer::from_dense_auto(vec![], usize::MAX, 0, 1, 0.3);
}

#[test]
#[should_panic(expected = "row count overflows n_rows + 1")]
fn zero_column_conversion_checks_row_count_before_allocating() {
    CsrMatrix::from_dense(&[], usize::MAX, 0, 0.0);
}

#[test]
fn zero_dimensions_remain_valid() {
    let csr = CsrMatrix::new(vec![0], vec![], vec![], 0, 0).unwrap();
    assert!(csr.to_dense().is_empty());
    assert_eq!(CsrMatrix::from_dense(&[], 0, 0, 0.0).row_offsets, vec![0]);
    assert!(StochasticGraphLayer::new(vec![], 0, 0, 1)
        .forward(&[])
        .unwrap()
        .is_empty());
}

#[test]
fn public_dimension_changes_cannot_wrap_feature_or_weight_checks() {
    let mut graph = StochasticGraphLayer::new(vec![], 0, 0, 1);
    graph.n_nodes = 2;
    graph.n_features = usize::MAX;
    assert!(graph.forward(&[]).is_err());
    assert!(graph.forward_sc(&[], 64, 1).is_err());
    let old = graph.weights.clone();
    assert!(graph.set_weights(vec![]).is_err());
    assert_eq!(graph.weights, old);
}
