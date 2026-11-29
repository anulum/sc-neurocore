// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Autonomous-learning state codec

//! Bounds-checked, endian-stable, versioned state transport for native rule layers.
//!
//! Version 2 serialises full ELIGENT (`sum_weights`) and BCM (`activity_avg`)
//! state. Decoding remains backward compatible with version 1 checkpoints
//! produced before those fields were persisted, enforcing exact per-version
//! record widths and rejecting malformed or cross-version layouts atomically.

const MAGIC: &[u8; 4] = b"SCAL";
pub(crate) const LEGACY_VERSION: u32 = 1;
pub(crate) const VERSION: u32 = 2;
const HEADER_BYTES: usize = 12;
const RECORD_HEADER_BYTES: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RuleState {
    pub(crate) rule_id: u32,
    pub(crate) values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpectedRuleLayout {
    pub(crate) rule_id: u32,
    pub(crate) current_len: usize,
    pub(crate) legacy_v1_len: usize,
}

fn push_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(input: &[u8], offset: &mut usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let bytes: [u8; 4] = input.get(*offset..end)?.try_into().ok()?;
    *offset = end;
    Some(u32::from_le_bytes(bytes))
}

fn encode_with_version(records: &[RuleState], version: u32) -> Option<Vec<u8>> {
    let count = u32::try_from(records.len()).ok()?;
    let payload_bytes = records.iter().try_fold(0usize, |total, record| {
        let values_bytes = record.values.len().checked_mul(4)?;
        total
            .checked_add(RECORD_HEADER_BYTES)?
            .checked_add(values_bytes)
    })?;
    let capacity = HEADER_BYTES.checked_add(payload_bytes)?;
    let mut output = Vec::with_capacity(capacity);
    output.extend_from_slice(MAGIC);
    push_u32(&mut output, version);
    push_u32(&mut output, count);
    for record in records {
        if record.values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        push_u32(&mut output, record.rule_id);
        push_u32(&mut output, u32::try_from(record.values.len()).ok()?);
        for value in &record.values {
            output.extend_from_slice(&value.to_le_bytes());
        }
    }
    debug_assert_eq!(output.len(), capacity);
    Some(output)
}

pub(crate) fn encode(records: &[RuleState]) -> Option<Vec<u8>> {
    encode_with_version(records, VERSION)
}

pub(crate) fn decode(input: &[u8], expected: &[ExpectedRuleLayout]) -> Option<Vec<RuleState>> {
    if input.get(..4)? != MAGIC {
        return None;
    }
    let mut offset = 4;
    let version = read_u32(input, &mut offset)?;
    if version != VERSION && version != LEGACY_VERSION {
        return None;
    }
    if usize::try_from(read_u32(input, &mut offset)?).ok()? != expected.len() {
        return None;
    }
    let mut records = Vec::with_capacity(expected.len());
    for &layout in expected {
        let expected_values = if version == VERSION {
            layout.current_len
        } else {
            layout.legacy_v1_len
        };
        let rule_id = read_u32(input, &mut offset)?;
        let value_count = usize::try_from(read_u32(input, &mut offset)?).ok()?;
        if rule_id != layout.rule_id || value_count != expected_values {
            return None;
        }
        let byte_count = value_count.checked_mul(4)?;
        let end = offset.checked_add(byte_count)?;
        let payload = input.get(offset..end)?;
        let mut values = Vec::with_capacity(value_count);
        for &bytes in payload.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(bytes);
            if !value.is_finite() {
                return None;
            }
            values.push(value);
        }
        records.push(RuleState { rule_id, values });
        offset = end;
    }
    (offset == input.len()).then_some(records)
}

#[cfg(test)]
mod tests {
    use super::{
        decode, encode, encode_with_version, ExpectedRuleLayout, RuleState, LEGACY_VERSION, VERSION,
    };

    fn records() -> Vec<RuleState> {
        vec![RuleState {
            rule_id: 1,
            values: vec![0.5, 0.25, -0.125],
        }]
    }

    fn layout(rule_id: u32, current_len: usize, legacy_v1_len: usize) -> ExpectedRuleLayout {
        ExpectedRuleLayout {
            rule_id,
            current_len,
            legacy_v1_len,
        }
    }

    #[test]
    fn round_trip_is_exact() {
        let encoded = encode(&records()).expect("valid state must encode");
        assert_eq!(decode(&encoded, &[layout(1, 3, 3)]), Some(records()));
    }

    #[test]
    fn decodes_legacy_v1_layout_and_rejects_mismatched_version_widths() {
        let legacy_records = vec![RuleState {
            rule_id: 0,
            values: vec![0.5, 1.0, 0.25],
        }];
        let v1_bytes = encode_with_version(&legacy_records, LEGACY_VERSION)
            .expect("valid v1 state must encode");
        let expected = [layout(0, 4, 3)];
        assert_eq!(decode(&v1_bytes, &expected), Some(legacy_records.clone()));

        // v2 header with legacy 3-float width must be rejected.
        let bad_v2 = encode_with_version(&legacy_records, VERSION).expect("encodes raw");
        assert_eq!(decode(&bad_v2, &expected), None);

        // v1 header with expanded 4-float width must be rejected.
        let v2_records = vec![RuleState {
            rule_id: 0,
            values: vec![0.5, 1.0, 0.25, 0.5],
        }];
        let bad_v1 = encode_with_version(&v2_records, LEGACY_VERSION).expect("encodes raw");
        assert_eq!(decode(&bad_v1, &expected), None);

        // Unknown version must be rejected.
        let bad_ver = encode_with_version(&v2_records, 3).expect("encodes raw");
        assert_eq!(decode(&bad_ver, &expected), None);
    }

    #[test]
    fn rejects_every_truncation() {
        let encoded = encode(&records()).expect("valid state must encode");
        for end in 0..encoded.len() {
            assert_eq!(decode(&encoded[..end], &[layout(1, 3, 3)]), None);
        }
    }

    #[test]
    fn rejects_trailing_bytes_and_wrong_layout() {
        let mut encoded = encode(&records()).expect("valid state must encode");
        encoded.push(0);
        assert_eq!(decode(&encoded, &[layout(1, 3, 3)]), None);
        assert_eq!(
            decode(&encoded[..encoded.len() - 1], &[layout(2, 3, 3)]),
            None
        );
        assert_eq!(
            decode(&encoded[..encoded.len() - 1], &[layout(1, 4, 3)]),
            None
        );
    }

    #[test]
    fn rejects_non_finite_values() {
        let record = RuleState {
            rule_id: 1,
            values: vec![f32::NAN],
        };
        assert_eq!(encode(&[record]), None);
    }
}
