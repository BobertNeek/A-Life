//! Disabled-receptor compilation and sleep shader validation.

const ABI: &str = include_str!("../shaders/closed_loop_abi.wgsl");
const CONSOLIDATE: &str = include_str!("../shaders/closed_loop_consolidate.wgsl");
const REPLAY: &str = include_str!("../shaders/closed_loop_replay_learning.wgsl");

#[test]
fn sleep_shaders_validate_without_hardware() {
    for source in [CONSOLIDATE, REPLAY] {
        let module = naga::front::wgsl::parse_str(&format!("{ABI}\n{source}")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}
