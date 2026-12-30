// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Geometric crosstalk at the limits of guidance

//! Check the same physical couplers as isolated pairs and as neighbours in a bank.

use super::{analyze_crosstalk_bank, analyze_crosstalk_pairs, WaveguideMaterial};

#[test]
fn the_first_second_neighbour_can_reverse_the_isolation_verdict() {
    for (gap, length) in [(200.0, 200.0), (100.0, 55.88)] {
        let two = analyze_crosstalk_bank(2, gap, length, 1550.0, 3.48, 1.45);
        let three = analyze_crosstalk_bank(3, gap, length, 1550.0, 3.48, 1.45);
        assert_eq!(two.num_far_pairs, 0);
        assert_eq!(two.worst_isolation_db, two.adjacent_isolation_db);
        assert_eq!(two.mean_coupling_ratio, two.adjacent_coupling_ratio);
        assert_eq!(two.max_coupling_ratio, two.adjacent_coupling_ratio);
        assert!(two.crosstalk_safe);
        assert_eq!(three.num_far_pairs, 1);
        assert_eq!(three.worst_isolation_db, three.next_nearest_isolation_db);
        assert_eq!(three.max_coupling_ratio, three.next_nearest_coupling_ratio);
        assert!(!three.crosstalk_safe);
    }
}

#[test]
fn finite_index_contrast_survives_scaling_at_both_extremes() {
    // Coupled-mode equations evaluated at 58 decimal digits from exact binary64 inputs.
    for (gap, length, wavelength, core, clad, isolation) in [
        (
            10000.0,
            0.5,
            1550.0,
            1.45_f64.next_up(),
            1.45,
            19.899117970202155,
        ),
        (10000.0, 0.5, 1550.0, 1.45000001, 1.45, 19.9588650514915),
        (10000.0, 0.5, 1550.0, 1.450001, 1.45, 20.496790473577267),
        (2e-306, 0.5, 1550.0, 1e308, 1.45, 26.929117048206642),
        (5e307, 0.5, 1550.0, 1e-307, 5e-308, 20.051058365528682),
        (0.02, 0.0005, 0.5, 3.48, 1.45, 16.992138939108894),
        (0.1, 0.0005, 0.5, 0.09, 0.04, 11.053984964651129),
    ] {
        let bank = analyze_crosstalk_bank(3, gap, length, wavelength, core, clad);
        let pairs = analyze_crosstalk_pairs(&[(0, 1, gap, length)], wavelength, core, clad);
        assert!((bank.worst_isolation_db - isolation).abs() < 1e-12);
        assert_eq!(bank.crosstalk_safe, isolation > 20.0);
        assert_eq!(pairs[0].isolation_db, bank.worst_isolation_db);
    }
}

#[test]
fn invalid_material_is_refused_before_any_pair_is_evaluated() {
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(WaveguideMaterial::new(invalid, 3.48, 1.45).is_err());
        assert!(WaveguideMaterial::new(1550.0, invalid, 1.45).is_err());
        assert!(WaveguideMaterial::new(1550.0, 3.48, invalid).is_err());
    }
    assert!(WaveguideMaterial::new(0.0_f64.next_up(), 3.48, 1.45).is_err());
    for core in [1.45, 1.45_f64.next_down()] {
        assert!(WaveguideMaterial::new(1550.0, core, 1.45).is_err());
    }
    let material = WaveguideMaterial::new(1550.0, 1.45_f64.next_up(), 1.45).unwrap();
    assert!(material.analyse_pairs(&[]).unwrap().is_empty());
}

#[test]
fn invalid_geometry_is_refused_before_processing_the_batch() {
    let material = WaveguideMaterial::new(1550.0, 3.48, 1.45).unwrap();
    let short = WaveguideMaterial::new(1.0, 3.48, 1.45).unwrap();
    assert!(short.analyse_bank(2, 0.0, f64::MAX).is_err());
    assert!(short
        .analyse_pairs(&[(0, 1, 0.0, 1.0), (1, 2, 0.0, f64::MAX)])
        .is_err());
    assert!(material.analyse_bank(0, 200.0, 10.0).is_err());
    assert!(material.analyse_bank(2, f64::MAX, 10.0).is_err());
    assert!(material.analyse_pairs(&[(0, 0, 200.0, 10.0)]).is_err());
    for invalid in [-1.0, f64::INFINITY, f64::NAN] {
        for (gap, length) in [(invalid, 10.0), (200.0, invalid)] {
            assert!(material.analyse_bank(3, gap, length).is_err());
            assert!(material
                .analyse_pairs(&[(0, 1, 200.0, 1.0), (1, 2, gap, length)])
                .is_err());
        }
    }
}

#[test]
fn a_pair_count_wider_than_the_guide_count_preserves_the_mean() {
    let guides = usize::MAX / 2 + 3;
    let bank = analyze_crosstalk_bank(guides, 200.0, 200.0, 1550.0, 3.48, 1.45);
    let near = bank.num_near_pairs as u128;
    let far = bank.num_far_pairs as u128;
    assert_eq!(near + far, usize::MAX as u128 + 2);
    let expected = (near as f64 * bank.adjacent_coupling_ratio
        + far as f64 * bank.next_nearest_coupling_ratio)
        / (near + far) as f64;
    assert_eq!(bank.mean_coupling_ratio, expected);
}
