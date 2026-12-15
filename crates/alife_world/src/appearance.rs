//! Renderer-neutral creature appearance genes for saved state and lineage.
//!
//! The production renderer may project these small integer genes into meshes,
//! colors, and markings, but this module stays Bevy- and renderer-free.

use alife_core::{GenomeId, OrganismId, ScaffoldContractError};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

pub const CREATURE_APPEARANCE_SCHEMA_VERSION: u16 = 2;
pub const CREATURE_APPEARANCE_SPECIES_COUNT: u8 = 16;
pub const CREATURE_APPEARANCE_GENE_BUCKETS: u8 = 16;
pub const LEGACY_CREATURE_PART_FAMILY_COUNT: u16 = 8;
pub const PRODUCTION_CREATURE_PART_FAMILY_COUNT: u16 = 12;

const FOUNDER_PART_FAMILY_BY_SPECIES: [u16; CREATURE_APPEARANCE_SPECIES_COUNT as usize] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 3, 6, 9, 0];

const SPECIES_LABELS: [&str; CREATURE_APPEARANCE_SPECIES_COUNT as usize] = [
    "roundling-cave-kid",
    "longtail-scout",
    "broadpaw-digger",
    "wide-ear-nightling",
    "river-muzzle-gatherer",
    "peak-ear-climber",
    "sleepy-longarm",
    "mask-face-forager",
    "desert-ear-skipper",
    "tiny-tusk-rooter",
    "woolly-fluff",
    "shaggy-bearcat",
    "plume-tail-climber",
    "tundra-muzzle",
    "yak-fluffball",
    "bigfoot-hopper",
];

const BODY_PLAN_SIGNATURES: [&str; CREATURE_APPEARANCE_SPECIES_COUNT as usize] = [
    "round-head-short-limbs",
    "long-tail-slim-scout",
    "wide-paws-low-shoulders",
    "giant-ears-small-body",
    "sleek-torso-river-muzzle",
    "upright-climber-peak-ears",
    "long-arms-sleepy-hunch",
    "masked-face-grabber-hands",
    "tall-ears-spring-feet",
    "small-tusks-stocky-rooter",
    "wool-dome-short-feet",
    "shaggy-pear-body",
    "plume-tail-high-cheeks",
    "seal-muzzle-round-belly",
    "heavy-fluff-wide-stance",
    "hopper-feet-compact-torso",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CreaturePartFamilyId(pub u16);

impl CreaturePartFamilyId {
    pub const INVALID: Self = Self(u16::MAX);

    pub const fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.0 == Self::INVALID.0 {
            Err(ScaffoldContractError::InvalidId)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CreaturePartSlotKey {
    Head,
    Torso,
    Arms,
    Legs,
    Tail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreaturePartSources {
    pub head: CreaturePartFamilyId,
    pub torso: CreaturePartFamilyId,
    pub arms: CreaturePartFamilyId,
    pub legs: CreaturePartFamilyId,
    pub tail: CreaturePartFamilyId,
}

impl CreaturePartSources {
    pub const fn coherent(family: CreaturePartFamilyId) -> Self {
        Self {
            head: family,
            torso: family,
            arms: family,
            legs: family,
            tail: family,
        }
    }

    pub fn distinct_family_count(self) -> usize {
        self.iter_slots()
            .into_iter()
            .map(|(_, family)| family)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    pub const fn iter_slots(self) -> [(CreaturePartSlotKey, CreaturePartFamilyId); 5] {
        [
            (CreaturePartSlotKey::Head, self.head),
            (CreaturePartSlotKey::Torso, self.torso),
            (CreaturePartSlotKey::Arms, self.arms),
            (CreaturePartSlotKey::Legs, self.legs),
            (CreaturePartSlotKey::Tail, self.tail),
        ]
    }

    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        for (_, family) in self.iter_slots() {
            family.validate()?;
        }
        Ok(())
    }

    pub fn inherited_from(self, parent_a: Self, parent_b: Self) -> bool {
        self.iter_slots()
            .into_iter()
            .zip(parent_a.iter_slots())
            .zip(parent_b.iter_slots())
            .all(|(((slot, child), (slot_a, a)), (slot_b, b))| {
                slot == slot_a && slot == slot_b && (child == a || child == b)
            })
    }
}

/// Sex is fixed at conception and determines which parent carries a pregnancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppearanceSex {
    Female,
    Male,
}

impl AppearanceSex {
    fn at_conception(seed: u64) -> Self {
        if gene(seed, 0x70A1_0008) & 1 == 0 {
            Self::Female
        } else {
            Self::Male
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CreatureAppearanceGenome {
    pub schema_version: u16,
    pub species_archetype: u8,
    pub part_sources: CreaturePartSources,
    pub palette_family: u8,
    pub fur_pattern: u8,
    pub marking_density: u8,
    pub accessory_trait: u8,
    pub ear_muzzle_trait: u8,
    pub tail_trait: u8,
    pub body_mass_trait: u8,
    pub mutation_count: u16,
    pub bipedal_caveman_furry: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    birth_sex: Option<AppearanceSex>,
}

#[derive(Deserialize)]
struct CreatureAppearanceGenomeWire {
    schema_version: u16,
    species_archetype: u8,
    #[serde(default)]
    part_sources: Option<CreaturePartSources>,
    palette_family: u8,
    fur_pattern: u8,
    marking_density: u8,
    accessory_trait: u8,
    ear_muzzle_trait: u8,
    tail_trait: u8,
    body_mass_trait: u8,
    mutation_count: u16,
    bipedal_caveman_furry: bool,
    #[serde(default)]
    birth_sex: Option<AppearanceSex>,
}

impl<'de> Deserialize<'de> for CreatureAppearanceGenome {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = CreatureAppearanceGenomeWire::deserialize(deserializer)?;
        let part_sources = match wire.schema_version {
            1 => migrate_v1_part_sources(wire.species_archetype),
            CREATURE_APPEARANCE_SCHEMA_VERSION => wire
                .part_sources
                .ok_or_else(|| D::Error::missing_field("part_sources"))?,
            version => {
                return Err(D::Error::custom(format!(
                    "unsupported creature appearance schema version {version}"
                )));
            }
        };
        let appearance = Self {
            schema_version: CREATURE_APPEARANCE_SCHEMA_VERSION,
            species_archetype: wire.species_archetype,
            part_sources,
            palette_family: wire.palette_family,
            fur_pattern: wire.fur_pattern,
            marking_density: wire.marking_density,
            accessory_trait: wire.accessory_trait,
            ear_muzzle_trait: wire.ear_muzzle_trait,
            tail_trait: wire.tail_trait,
            body_mass_trait: wire.body_mass_trait,
            mutation_count: wire.mutation_count,
            bipedal_caveman_furry: wire.bipedal_caveman_furry,
            birth_sex: wire.birth_sex,
        };
        appearance
            .validate()
            .map_err(|error| D::Error::custom(format!("invalid creature appearance: {error}")))?;
        Ok(appearance)
    }
}

pub const fn migrate_v1_part_sources(species_archetype: u8) -> CreaturePartSources {
    CreaturePartSources::coherent(CreaturePartFamilyId(
        (species_archetype as u16) % LEGACY_CREATURE_PART_FAMILY_COUNT,
    ))
}

pub const fn founder_part_sources(species_archetype: u8) -> CreaturePartSources {
    let species = species_archetype % CREATURE_APPEARANCE_SPECIES_COUNT;
    CreaturePartSources::coherent(CreaturePartFamilyId(
        FOUNDER_PART_FAMILY_BY_SPECIES[species as usize],
    ))
}

impl Default for CreatureAppearanceGenome {
    fn default() -> Self {
        Self::founder_for_species(0, 0xA11F_0001)
    }
}

impl CreatureAppearanceGenome {
    pub fn sex(self) -> AppearanceSex {
        // Old saves have no sex marker. Use their immutable cosmetic genes,
        // preserving the original bytes when a legacy creature is saved again.
        self.birth_sex.unwrap_or_else(|| {
            AppearanceSex::at_conception(u64::from(u32::from_le_bytes([
                self.ear_muzzle_trait,
                self.tail_trait,
                self.fur_pattern,
                self.accessory_trait,
            ])))
        })
    }

    /// Apply once, at birth. The core body genes modulate the cosmetic genes
    /// without erasing variation in a cohort with identical founder biology.
    pub fn with_body_phenotype(mut self, body: &alife_core::BodyPhenotype) -> Self {
        let project =
            |gene: u8, body: f32| (f32::from(gene) * 0.8 + body.clamp(0., 1.) * 3.).round() as u8;
        self.palette_family = project(self.palette_family, body.appearance_hue);
        self.body_mass_trait = project(self.body_mass_trait, body.size_scale);
        self
    }

    pub(crate) fn complement_founder(mut self, partner: Self) -> Self {
        self.birth_sex = Some(match partner.sex() {
            AppearanceSex::Female => AppearanceSex::Male,
            AppearanceSex::Male => AppearanceSex::Female,
        });
        self
    }

    pub fn founder_for_species(species_archetype: u8, seed: u64) -> Self {
        let species_archetype = species_archetype % CREATURE_APPEARANCE_SPECIES_COUNT;
        Self {
            schema_version: CREATURE_APPEARANCE_SCHEMA_VERSION,
            species_archetype,
            part_sources: founder_part_sources(species_archetype),
            palette_family: gene(seed, 0x70A1_0001),
            fur_pattern: gene(seed, 0x70A1_0002),
            marking_density: 5 + gene(seed, 0x70A1_0003) % 9,
            accessory_trait: gene(seed, 0x70A1_0004),
            ear_muzzle_trait: gene(seed, 0x70A1_0005),
            tail_trait: gene(seed, 0x70A1_0006),
            body_mass_trait: gene(seed, 0x70A1_0007),
            mutation_count: 0,
            bipedal_caveman_furry: true,
            birth_sex: Some(AppearanceSex::at_conception(seed)),
        }
    }

    pub fn from_ids(
        organism_id: OrganismId,
        genome_id: GenomeId,
        population_slot: usize,
        world_seed: u64,
    ) -> Self {
        let species = (population_slot % usize::from(CREATURE_APPEARANCE_SPECIES_COUNT)) as u8;
        let seed = mix_seed(
            world_seed,
            organism_id.raw(),
            genome_id.raw(),
            population_slot as u64,
        );
        Self::founder_for_species(species, seed)
    }

    pub fn offspring_from_parents(parent_a: Self, parent_b: Self, mutation_seed: u64) -> Self {
        Self::offspring_with_mutation(parent_a, parent_b, mutation_seed, true)
    }

    pub(crate) fn offspring_with_mutation(
        parent_a: Self,
        parent_b: Self,
        mutation_seed: u64,
        allow_mutation: bool,
    ) -> Self {
        let blend = |a, b, salt| blend_gene(a, b, mutation_seed, salt, allow_mutation);
        Self {
            schema_version: CREATURE_APPEARANCE_SCHEMA_VERSION,
            species_archetype: if gene(mutation_seed, 0x0F1) & 1 == 0 {
                parent_a.species_archetype
            } else {
                parent_b.species_archetype
            },
            part_sources: CreaturePartSources {
                head: choose_family(
                    parent_a.part_sources.head,
                    parent_b.part_sources.head,
                    mutation_seed,
                    0x1F1,
                ),
                torso: choose_family(
                    parent_a.part_sources.torso,
                    parent_b.part_sources.torso,
                    mutation_seed,
                    0x1F2,
                ),
                arms: choose_family(
                    parent_a.part_sources.arms,
                    parent_b.part_sources.arms,
                    mutation_seed,
                    0x1F3,
                ),
                legs: choose_family(
                    parent_a.part_sources.legs,
                    parent_b.part_sources.legs,
                    mutation_seed,
                    0x1F4,
                ),
                tail: choose_family(
                    parent_a.part_sources.tail,
                    parent_b.part_sources.tail,
                    mutation_seed,
                    0x1F5,
                ),
            },
            palette_family: blend(parent_a.palette_family, parent_b.palette_family, 0x0F2),
            fur_pattern: blend(parent_a.fur_pattern, parent_b.fur_pattern, 0x0F3),
            marking_density: blend(parent_a.marking_density, parent_b.marking_density, 0x0F4),
            accessory_trait: blend(parent_a.accessory_trait, parent_b.accessory_trait, 0x0F5),
            ear_muzzle_trait: blend(parent_a.ear_muzzle_trait, parent_b.ear_muzzle_trait, 0x0F6),
            tail_trait: blend(parent_a.tail_trait, parent_b.tail_trait, 0x0F7),
            body_mass_trait: blend(parent_a.body_mass_trait, parent_b.body_mass_trait, 0x0F8),
            mutation_count: parent_a
                .mutation_count
                .max(parent_b.mutation_count)
                .saturating_add(1),
            bipedal_caveman_furry: parent_a.bipedal_caveman_furry && parent_b.bipedal_caveman_furry,
            birth_sex: Some(AppearanceSex::at_conception(mutation_seed)),
        }
    }

    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != CREATURE_APPEARANCE_SCHEMA_VERSION
            || self.species_archetype >= CREATURE_APPEARANCE_SPECIES_COUNT
            || self.palette_family >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.fur_pattern >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.marking_density >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.accessory_trait >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.ear_muzzle_trait >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.tail_trait >= CREATURE_APPEARANCE_GENE_BUCKETS
            || self.body_mass_trait >= CREATURE_APPEARANCE_GENE_BUCKETS
            || !self.bipedal_caveman_furry
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.part_sources.validate()?;
        Ok(())
    }

    pub fn inherited_from(self, parent_a: Self, parent_b: Self) -> bool {
        let species_inherited = self.species_archetype == parent_a.species_archetype
            || self.species_archetype == parent_b.species_archetype;
        let palette_inherited_or_mutated = self.palette_family < CREATURE_APPEARANCE_GENE_BUCKETS;
        species_inherited
            && palette_inherited_or_mutated
            && self
                .part_sources
                .inherited_from(parent_a.part_sources, parent_b.part_sources)
            && self.mutation_count > parent_a.mutation_count.max(parent_b.mutation_count)
    }

    pub fn species_label(self) -> &'static str {
        SPECIES_LABELS[self.species_archetype as usize]
    }

    pub fn body_plan_signature(self) -> &'static str {
        BODY_PLAN_SIGNATURES[self.species_archetype as usize]
    }

    pub fn signature_line(self) -> String {
        format!(
            "{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}",
            self.schema_version,
            self.species_archetype,
            self.part_sources.head.0,
            self.part_sources.torso.0,
            self.part_sources.arms.0,
            self.part_sources.legs.0,
            self.part_sources.tail.0,
            self.palette_family,
            self.fur_pattern,
            self.marking_density,
            self.accessory_trait,
            self.ear_muzzle_trait,
            self.tail_trait,
            self.body_mass_trait,
            self.mutation_count,
            self.bipedal_caveman_furry
        )
    }
}

fn choose_family(
    parent_a: CreaturePartFamilyId,
    parent_b: CreaturePartFamilyId,
    seed: u64,
    salt: u64,
) -> CreaturePartFamilyId {
    if mix_seed(seed, salt, u64::from(parent_a.0), u64::from(parent_b.0)) & 1 == 0 {
        parent_a
    } else {
        parent_b
    }
}

/// Independent, bounded dominance per quantitative trait. Both parents
/// contribute 30-70%. Quantization can choose either adjacent bucket. A
/// rare one-step mutation cannot turn a light coat into a dark one.
fn blend_gene(a: u8, b: u8, seed: u64, salt: u64, allow_mutation: bool) -> u8 {
    let bits = mix_seed(seed, salt, u64::from(a), u64::from(b));
    let weight = 3 + (bits % 5) as u16;
    let rounding = ((bits >> 8) % 10) as u16;
    let mean = (u16::from(a) * weight + u16::from(b) * (10 - weight) + rounding) / 10;
    if !allow_mutation {
        return mean as u8;
    }
    let mutation = match (bits >> 16) & 0xf {
        0 => -1,
        1 => 1,
        _ => 0,
    };
    (mean as i16 + mutation).clamp(0, i16::from(CREATURE_APPEARANCE_GENE_BUCKETS - 1)) as u8
}

fn gene(seed: u64, salt: u64) -> u8 {
    (mix_seed(seed, salt, 0xA11F_705E, 0xC0DE_F00D) % u64::from(CREATURE_APPEARANCE_GENE_BUCKETS))
        as u8
}

fn mix_seed(a: u64, b: u64, c: u64, d: u64) -> u64 {
    let mut x = a ^ b.rotate_left(17) ^ c.rotate_left(31) ^ d.rotate_left(47);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabling_new_variation_preserves_the_parental_blend() {
        for seed in 1..=64 {
            assert_eq!(blend_gene(7, 7, seed, 1, false), 7);
            assert!((4..=11).contains(&blend_gene(0, 15, seed, 1, false)));
        }
        assert!((1..=64).any(|seed| blend_gene(7, 7, seed, 1, true) != 7));
    }

    #[test]
    fn quantitative_traits_blend_both_parents_and_vary_among_siblings() {
        let uniform = |value| CreatureAppearanceGenome {
            palette_family: value,
            fur_pattern: value,
            marking_density: value,
            accessory_trait: value,
            ear_muzzle_trait: value,
            tail_trait: value,
            body_mass_trait: value,
            ..CreatureAppearanceGenome::default()
        };
        let mut siblings = std::collections::BTreeSet::new();
        for seed in 1..=128 {
            let child =
                CreatureAppearanceGenome::offspring_from_parents(uniform(0), uniform(15), seed);
            let traits = [
                child.palette_family,
                child.fur_pattern,
                child.marking_density,
                child.accessory_trait,
                child.ear_muzzle_trait,
                child.tail_trait,
                child.body_mass_trait,
            ];
            assert!(traits.iter().all(|value| (3..=12).contains(value)));
            siblings.insert(traits);
            let repeated =
                CreatureAppearanceGenome::offspring_from_parents(uniform(0), uniform(15), seed);
            assert_eq!(child, repeated);
        }
        assert!(siblings.len() > 100);
    }

    #[test]
    fn legacy_appearance_preserves_its_bytes_and_has_a_stable_sex() {
        let mut legacy = CreatureAppearanceGenome::founder_for_species(4, 512);
        legacy.birth_sex = None;
        let bytes = serde_json::to_vec(&legacy).unwrap();
        assert!(!std::str::from_utf8(&bytes).unwrap().contains("birth_sex"));
        let restored: CreatureAppearanceGenome = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored.sex(), legacy.sex());
        assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
    }

    #[test]
    fn schema_v1_migration_remains_frozen_to_the_original_eight_families() {
        for species in 0..CREATURE_APPEARANCE_SPECIES_COUNT {
            assert_eq!(
                migrate_v1_part_sources(species),
                CreaturePartSources::coherent(CreaturePartFamilyId(u16::from(species) % 8)),
                "legacy species {species} must retain its historical family"
            );
        }
    }

    #[test]
    fn offspring_can_inherit_appended_family_ids_per_slot() {
        let mut parent_a = CreatureAppearanceGenome::founder_for_species(0, 101);
        parent_a.part_sources = CreaturePartSources {
            head: CreaturePartFamilyId(8),
            torso: CreaturePartFamilyId(9),
            arms: CreaturePartFamilyId(10),
            legs: CreaturePartFamilyId(11),
            tail: CreaturePartFamilyId(8),
        };
        let mut parent_b = CreatureAppearanceGenome::founder_for_species(1, 202);
        parent_b.part_sources = CreaturePartSources {
            head: CreaturePartFamilyId(11),
            torso: CreaturePartFamilyId(10),
            arms: CreaturePartFamilyId(9),
            legs: CreaturePartFamilyId(8),
            tail: CreaturePartFamilyId(11),
        };

        let child = CreatureAppearanceGenome::offspring_from_parents(parent_a, parent_b, 303);

        assert!(child
            .part_sources
            .inherited_from(parent_a.part_sources, parent_b.part_sources));
        assert!(child
            .part_sources
            .iter_slots()
            .into_iter()
            .all(|(_, family)| (8..=11).contains(&family.0)));
    }
}
