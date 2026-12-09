use alife_core::CanonicalDigestBuilder;

#[test]
fn canonical_builder_has_a_stable_typed_golden_vector() {
    let mut builder = CanonicalDigestBuilder::new(b"alife.test.canonical.v1");
    builder.write_u16(0x1234);
    builder.write_some();
    builder.write_sequence_len(2);
    builder.write_f32(-0.0).unwrap();
    builder.write_f32(1.5).unwrap();
    builder.write_bytes(b"ab");

    assert_eq!(
        builder.finish256(),
        [
            0x8bf8_8789_29d6_7d01,
            0x0ad9_0c8e_d9c3_1691,
            0x64d8_58d4_9290_37f3,
            0xdce4_ce20_dd10_5f23,
        ]
    );
}

#[test]
fn canonical_builder_rejects_non_finite_floats_and_normalizes_signed_zero() {
    let mut positive = CanonicalDigestBuilder::new(b"alife.test.float.v1");
    positive.write_f32(0.0).unwrap();
    let mut negative = CanonicalDigestBuilder::new(b"alife.test.float.v1");
    negative.write_f32(-0.0).unwrap();

    assert_eq!(positive.finish256(), negative.finish256());
    let mut invalid = CanonicalDigestBuilder::new(b"alife.test.float.v1");
    assert!(invalid.write_f32(f32::NAN).is_err());
    assert!(invalid.write_f64(f64::INFINITY).is_err());
}
