// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Rust declaration parser process contract

//! Check the real parser against its own declarations and invalid source lists.

use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

/// Run the installed test binary with a complete JSON request.
fn parse(request: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sc_neurocore_rustdoc_symbols"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(request).unwrap();
    child.wait_with_output().unwrap()
}

/// Check that named fields resolve to byte offsets in the original source.
#[test]
fn identities_address_source_bytes() {
    let result = parse(br#"["src/main.rs","src/items.rs"]"#);
    assert!(result.status.success(), "{:?}", result.stderr);
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let sources = report["sources"].as_object().unwrap();
    assert_eq!(sources.len(), 2);
    let symbols = sources["src/main.rs"]["symbols"].as_array().unwrap();
    let field = symbols
        .iter()
        .find(|entry| entry["identity"] == "/struct:Source/field:source_sha256")
        .unwrap();
    let start = field["start"].as_u64().unwrap() as usize;
    let end = field["end"].as_u64().unwrap() as usize;
    assert_eq!(&include_str!("../src/main.rs")[start..end], "source_sha256");
}

/// Refuse a duplicate or escaping path without publishing a partial report.
#[test]
fn invalid_cohorts_publish_nothing() {
    for request in [
        r#"["src/main.rs","src/main.rs"]"#,
        r#"["src/items.rs","../other.rs"]"#,
        "[]",
    ] {
        let result = parse(request.as_bytes());
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(!result.stderr.is_empty());
    }
}
