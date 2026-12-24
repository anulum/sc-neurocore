// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Host caller for Python edge parity

//! Run the bare-metal crate on the same inputs as the Python edge tests.
use std::io::{self, Read, Write};
use tinysc_riscv::{bitstream, edge, weights::WEIGHT_MAGIC};

fn main() {
    let mut output = Vec::new();
    if let Some(seed) = std::env::args().nth(1) {
        let mut encoder = edge::Lfsr16::new(seed.parse().unwrap());
        let length: usize = std::env::args().nth(2).unwrap().parse().unwrap();
        let mut encode = |threshold| {
            let mut words = vec![u32::MAX; length.div_ceil(32)];
            encoder.encode_into(threshold, length, &mut words).unwrap();
            words
        };
        let a = encode(32768);
        let b = encode(15739);
        let sel = encode(46843);
        let mut and = vec![0; a.len()];
        let mut mux = vec![0; a.len()];
        bitstream::and_packed(&a, &b, &mut and);
        bitstream::mux_packed(&a, &b, &sel, &mut mux);
        for stream in [&a, &b, &sel, &and, &mux] {
            for word in stream {
                output.extend(word.to_le_bytes());
            }
            output.extend(bitstream::popcount_slice(stream).to_le_bytes());
        }
        output.extend(encoder.step().to_le_bytes());
    } else {
        // Offset by a byte to exercise unaligned flash access.
        let mut data = vec![0];
        io::stdin().read_to_end(&mut data).unwrap();
        let layers: Vec<_> = edge::packed_layers(&data[1..]).unwrap().collect();
        for word in [WEIGHT_MAGIC, 1, u32::try_from(layers.len()).unwrap(), 0] {
            output.extend(word.to_le_bytes());
        }
        for layer in layers {
            for word in [layer.inputs, layer.outputs, layer.threshold, 0] {
                output.extend(word.to_le_bytes());
            }
            for index in 0..layer.outputs {
                for word in layer.row(index as usize).unwrap() {
                    output.extend(word.to_le_bytes());
                }
            }
        }
    }
    io::stdout().write_all(&output).unwrap();
}
