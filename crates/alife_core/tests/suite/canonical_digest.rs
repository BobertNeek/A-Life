use alife_core::CanonicalDigestBuilder;

#[test]
fn canonical_digest_normalizes_signed_zero_and_rejects_nonfinite_values() {
    let expected = [0x8bf8_8789_29d6_7d01, 0x0ad9_0c8e_d9c3_1691, 0x64d8_58d4_9290_37f3, 0xdce4_ce20_dd10_5f23];
    for zero in [0.0, -0.0] {
        let mut builder = CanonicalDigestBuilder::new(b"alife.test.canonical.v1");
        builder.write_u16(0x1234);
        builder.write_some();
        builder.write_sequence_len(2);
        builder.write_f32(zero).unwrap();
        builder.write_f32(1.5).unwrap();
        builder.write_bytes(b"ab");
        assert_eq!(builder.finish256(), expected);
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut builder = CanonicalDigestBuilder::new(b"alife.test.float.v1");
        assert!(builder.write_f32(invalid as f32).is_err());
        assert!(builder.write_f64(invalid).is_err());
    }
}
