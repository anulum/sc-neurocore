// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Indexed SHD recordings across the safe and owning APIs

//! Read a real variable-length recording written independently with Python and h5py.

use sc_neurocore_shd::{read_shd_recording, shd_free_c, shd_read_c, ShdRecording};
use std::{ffi::CString, fs, process::Command, ptr};

/// Exercise indexed reads, the exact event budget and C allocation ownership.
#[test]
fn indexed_rows_preserve_units_times_and_ownership() {
    let directory = std::env::temp_dir().join(format!("shd-reader-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let path = directory.join("events.h5");
    let status = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import h5py, numpy as np, sys
with h5py.File(sys.argv[1], "x") as file:
    for name, kind, row in [("times", "f4", [0.125, 0.75]), ("units", "i2", [34, 699])]:
        data = file.create_dataset("spikes/" + name, (2,), dtype=h5py.vlen_dtype(np.dtype(kind)))
        data[0] = np.array([], dtype=kind)
        data[1] = np.array(row, dtype=kind)
    file["labels"] = np.array([17, 3], dtype="u1")
"#,
        )
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    let empty = read_shd_recording(&path, 0, 0).unwrap();
    assert!(empty.events.is_empty());
    assert_eq!(empty.label, 17);
    assert!(read_shd_recording(&path, 2, 64).is_err());
    assert!(read_shd_recording(&path, 1, 63).is_err());
    let row = read_shd_recording(&path, 1, 64).unwrap();
    assert_eq!(row.label, 3);
    assert_eq!(row.events, [34., 0., 0., 125., 699., 0., 0., 750.]);

    let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    let mut out = ShdRecording {
        events: ptr::null_mut(),
        value_count: 0,
        label: 0,
    };
    // SAFETY: name and output live through both calls. The returned slice borrows
    // exactly the allocation reported by the reader until its first release.
    unsafe {
        assert_eq!(shd_read_c(name.as_ptr(), 1, 64, &mut out), 0);
        assert_eq!(out.label, row.label);
        assert_eq!(out.value_count, row.events.len());
        assert!(!out.events.is_null());
        assert_eq!(
            std::slice::from_raw_parts(out.events, out.value_count),
            row.events
        );
        shd_free_c(&mut out);
        assert!(out.events.is_null());
        assert_eq!((out.value_count, out.label), (0, 0));
        shd_free_c(&mut out);
    }
    fs::remove_file(path).unwrap();
    fs::remove_dir(directory).unwrap();
}
