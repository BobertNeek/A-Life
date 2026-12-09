use alife_core::{
    Confidence, MemoryBankConfig, MemorySidecarState, OrganismId, SensorProfile,
    SensorProfileIdentity, SensoryAbiVersion, Tick, TopologicalMapConfig, TopologySidecar,
};
use alife_world::{
    persistence::{
        GpuBrainAssetRef, MemorySidecarSaveState, PortableAssetDigest, TopologySidecarSaveSummary,
    },
    PhysicalTrackingProvenance, StablePhysicalDescriptor, TrackedObjectRegistry,
    TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION,
};

fn profile(profile: SensorProfile) -> SensorProfileIdentity {
    SensorProfileIdentity {
        profile_id: profile.into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    }
}

fn asset(label: &str) -> GpuBrainAssetRef {
    GpuBrainAssetRef {
        asset_id: label.to_string(),
        digest: PortableAssetDigest::for_bytes(label.as_bytes()),
    }
}

fn provenance(world_seed: u64, spawn_sequence: u64) -> PhysicalTrackingProvenance {
    PhysicalTrackingProvenance {
        schema_version: 1,
        world_seed,
        zone_id: 3,
        spawn_sequence,
        lineage_key: 77 + spawn_sequence,
    }
}

fn descriptor(seed: f32) -> StablePhysicalDescriptor {
    StablePhysicalDescriptor([
        seed, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, -0.1, 0.2, -0.3, 0.4, 0.5, 0.6,
    ])
}

fn populated_registry() -> (TrackedObjectRegistry, OrganismId) {
    let organism = OrganismId(9);
    let mut registry = TrackedObjectRegistry::new(0x000A_11FE, 4).unwrap();
    registry
        .observe(
            organism,
            provenance(registry.world_seed(), 1),
            descriptor(0.1),
            Tick::new(10),
        )
        .unwrap();
    registry
        .observe(
            organism,
            provenance(registry.world_seed(), 2),
            descriptor(0.15),
            Tick::new(11),
        )
        .unwrap();
    (registry, organism)
}

#[test]
fn tracked_object_state_roundtrips_and_never_reuses_an_id() {
    let (registry, organism) = populated_registry();
    let saved = registry.save_state(organism).unwrap();

    assert_eq!(
        saved.schema_version,
        TRACKED_OBJECT_REGISTRY_SAVE_SCHEMA_VERSION
    );
    assert_eq!(saved.organism_id, organism);
    assert_eq!(saved.records.len(), 2);
    assert!(saved
        .records
        .windows(2)
        .all(|pair| pair[0].tracking_key < pair[1].tracking_key));

    let expected_next_id = saved.next_id;
    let mut restored = TrackedObjectRegistry::from_save_state(saved).unwrap();
    let receipt = restored
        .observe(
            organism,
            provenance(restored.world_seed(), 3),
            descriptor(0.2),
            Tick::new(12),
        )
        .unwrap();

    assert_eq!(receipt.tracked_object_id.raw(), expected_next_id);
    assert_eq!(receipt.next_id, expected_next_id + 1);
}

#[test]
fn memory_and_topology_summaries_bind_exact_owner_and_profile() {
    for sensor_profile in [
        SensorProfile::PrivilegedAffordanceV1,
        SensorProfile::GroundedObjectSlotsV1,
        SensorProfile::GroundedTerrainVisionV1,
    ] {
        let organism = OrganismId(41);
        let identity = profile(sensor_profile);
        let memory = MemorySidecarState::new_profiled(
            organism,
            identity,
            MemoryBankConfig::new(64, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
        )
        .unwrap();
        let saved_memory =
            MemorySidecarSaveState::from_sidecar(&memory, asset("memory-active"), None, None)
                .unwrap();
        saved_memory.validate_for(organism, identity).unwrap();
        assert_eq!(saved_memory.summary.profile, identity);
        assert_eq!(saved_memory.summary.record_count, 0);

        let topology =
            TopologySidecar::new_profiled(organism, identity, TopologicalMapConfig::default())
                .unwrap();
        let saved_topology =
            TopologySidecarSaveSummary::from_sidecar(&topology, asset("topology")).unwrap();
        saved_topology.validate_for(organism, identity).unwrap();
        assert_eq!(saved_topology.profile, identity);

        let other = profile(match sensor_profile {
            SensorProfile::PrivilegedAffordanceV1 => SensorProfile::GroundedObjectSlotsV1,
            SensorProfile::GroundedObjectSlotsV1 => SensorProfile::PrivilegedAffordanceV1,
            SensorProfile::GroundedTerrainVisionV1 => SensorProfile::GroundedObjectSlotsV1,
            SensorProfile::GroundedTerrainObjectPortsV2 => SensorProfile::GroundedObjectSlotsV1,
        });
        assert!(saved_memory.validate_for(organism, other).is_err());
        assert!(saved_topology.validate_for(organism, other).is_err());
        assert!(saved_memory
            .validate_for(OrganismId(organism.raw() + 1), identity)
            .is_err());
        assert!(saved_topology
            .validate_for(OrganismId(organism.raw() + 1), identity)
            .is_err());
    }
}
