// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Host caller for Python edge parity

//! Run the bare-metal crate on the same inputs as the Python edge tests.
use std::io::{self, Read, Write};
use tinysc_riscv::{bitstream, edge, neuron::IzhikevichNeuron, weights::WEIGHT_MAGIC};

/// Run a neuron on currents from the input and return its spike and state after each tick.
///
/// The input begins with the seven fields of the neuron; all numbers are Q16.16.
fn izhikevich() -> Vec<u8> {
    let mut data = Vec::new();
    io::stdin().read_to_end(&mut data).unwrap();
    let mut numbers = data
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()));
    let mut next = || numbers.next().unwrap();
    let mut neuron = IzhikevichNeuron {
        v: next(),
        u: next(),
        a: next(),
        b: next(),
        c: next(),
        d: next(),
        threshold: next(),
    };
    let mut output = Vec::new();
    for current in numbers {
        output.extend(i32::from(neuron.tick_current(current)).to_le_bytes());
        output.extend(neuron.v.to_le_bytes());
        output.extend(neuron.u.to_le_bytes());
    }
    output
}

fn main() {
    let mut output = Vec::new();
    if std::env::args().nth(1).as_deref() == Some("izhikevich") {
        output = izhikevich();
    } else if let Some(seed) = std::env::args().nth(1) {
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
