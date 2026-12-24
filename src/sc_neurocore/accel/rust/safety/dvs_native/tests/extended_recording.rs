// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Concurrent DVS extended-precision decoding

//! Exercise the public NPY reader and its C conversion on the x86 GNU long-double ABI.
#![cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]

use sc_neurocore_dvs::read_dvs_recording;
use std::{fs, io, sync::Barrier, thread};

/// Encode four exact x87 values with a 64-bit explicit significand and six padding bytes.
fn recording(big: bool) -> Vec<u8> {
    let order = if big { '>' } else { '<' };
    let header = format!("{{'descr': '{order}f16', 'fortran_order': False, 'shape': (1, 4), }}");
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&118u16.to_le_bytes());
    bytes.extend_from_slice(format!("{header:<117}\n").as_bytes());
    // 1.5, 2.0, -1.0, 4.0. Reverse the entire slot for big-endian storage.
    for (significand, exponent) in [
        (0xc0, 0x3fffu16),
        (0x80, 0x4000),
        (0x80, 0xbfff),
        (0x80, 0x4001),
    ] {
        let mut slot = [0; 16];
        slot[7] = significand;
        slot[8..10].copy_from_slice(&exponent.to_le_bytes());
        if big {
            slot.reverse();
        }
        bytes.extend_from_slice(&slot);
    }
    bytes
}

/// Decode opposite byte orders concurrently and reject a final incomplete scalar.
#[test]
fn concurrent_extended_recordings() -> io::Result<()> {
    let dir = std::env::temp_dir().join(format!("dvs-extended-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let start = Barrier::new(2);
    let result = thread::scope(|scope| {
        let readers = [false, true].map(|big| {
            let path = dir.join(if big { "big.npy" } else { "little.npy" });
            let start = &start;
            scope.spawn(move || -> io::Result<()> {
                let mut bytes = recording(big);
                start.wait();
                fs::write(&path, &bytes)?;
                assert_eq!(read_dvs_recording(&path, 32)?, [1.5, 2.0, -1.0, 4.0]);
                assert_eq!(
                    read_dvs_recording(&path, 31).unwrap_err().kind(),
                    io::ErrorKind::InvalidData
                );
                bytes.pop();
                fs::write(&path, bytes)?;
                assert_eq!(
                    read_dvs_recording(&path, 32).unwrap_err().kind(),
                    io::ErrorKind::UnexpectedEof
                );
                Ok(())
            })
        });
        for reader in readers {
            reader.join().expect("DVS reader panicked")?;
        }
        Ok(())
    });
    fs::remove_dir_all(dir)?;
    result
}
