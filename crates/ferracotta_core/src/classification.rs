//! Portable library metadata. A tag describes a model for the artist and
//! the library search index. It never grants an action or changes gameplay.
use crate::PartRole;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PartTag {
    pub label: String,
    pub category: PartCategory,
    #[serde(rename = "type")]
    pub kind: String,
    /// Placement preference when this piece is reused from the shelf.
    pub paired: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PartCategory {
    Body,
    Head,
    Mouths,
    Noses,
    Eyes,
    Ears,
    Arms,
    Hands,
    Legs,
    Feet,
    Horns,
    Shells,
    Tails,
    Wings,
    Slime,
    Other,
}

impl PartCategory {
    pub const ALL: [Self; 16] = [
        Self::Body,
        Self::Head,
        Self::Mouths,
        Self::Noses,
        Self::Eyes,
        Self::Ears,
        Self::Arms,
        Self::Hands,
        Self::Legs,
        Self::Feet,
        Self::Horns,
        Self::Shells,
        Self::Tails,
        Self::Wings,
        Self::Slime,
        Self::Other,
    ];

    pub fn title(self) -> &'static str {
        use PartCategory::*;
        match self {
            Body => "Body",
            Head => "Head",
            Mouths => "Mouths",
            Noses => "Noses",
            Eyes => "Eyes",
            Ears => "Ears",
            Arms => "Arms",
            Hands => "Hands",
            Legs => "Legs",
            Feet => "Feet",
            Horns => "Horns",
            Shells => "Shells",
            Tails => "Tails",
            Wings => "Wings",
            Slime => "Slime",
            Other => "Other",
        }
    }

    pub fn types(self) -> &'static [&'static str] {
        use PartCategory::*;
        match self {
            Body => &["Torso", "Chest", "Neck", "Belly", "Pelvis"],
            Head => &["Face", "Skull", "Cheek", "Brow", "Chin"],
            Mouths => &["Jaw", "Muzzle", "Beak", "Tusk", "Tooth", "Mandible", "Tongue"],
            Noses => &["Nose", "Snout", "Trunk", "Nostril"],
            Eyes => &["Round", "Slit", "Compound", "Stalk", "Lid"],
            Ears => &["Pointed", "Long", "Round", "Floppy", "Tufted"],
            Arms => &["Forelimb", "Shoulder", "Forearm", "Tendril"],
            Hands => &["Hand", "Paw", "Claw", "Gripper", "Pincer"],
            Legs => &["Hindlimb", "Thigh", "Calf", "Knee", "Haunch"],
            Feet => &["Foot", "Paw", "Hoof", "Talon", "Pad", "Webbed"],
            Horns => &["Horn", "Antler", "Spine", "Crest", "Spike"],
            Shells => &["Shell", "Plate", "Scute", "Armor"],
            Tails => &["Tail", "Tuft", "Stinger", "Club"],
            Wings => &["Wing", "Fin", "Feather", "Membrane"],
            Slime => &["Droplet", "Tendril", "Frill", "Gel"],
            Other => &["Ornament", "Antenna", "Fur", "Whisker", "Marking", "Accessory"],
        }
    }

    pub fn paired(self) -> bool {
        use PartCategory::*;
        matches!(self, Eyes | Ears | Arms | Hands | Legs | Feet | Horns | Wings)
    }

    pub fn role(self) -> PartRole {
        use PartCategory::*;
        match self {
            Mouths => PartRole::Mouth,
            Noses => PartRole::ChemicalSensor,
            Eyes => PartRole::VisionOrgan,
            Ears => PartRole::HearingOrgan,
            Tails => PartRole::Tail,
            Wings => PartRole::WingOrFin,
            // A rigid imported appendage has no IK chain.
            _ => PartRole::ArmorOrOrnament,
        }
    }
}

impl PartTag {
    pub fn new(label: &str, category: PartCategory) -> Self {
        let label: String = label.trim().chars().filter(|c| !c.is_control()).take(48).collect();
        let name = label.to_lowercase();
        let kind = category.types().iter().find(|s| name.contains(&s.to_lowercase())).unwrap_or(&category.types()[0]);
        Self {
            label: if label.is_empty() { category.title().into() } else { label },
            category,
            kind: (*kind).into(),
            paired: category.paired(),
        }
    }

    pub fn guess(label: &str) -> Self {
        use PartCategory::*;
        // Blender names frequently include a character prefix, side suffix
        // and copy number (e.g. "Bear.Body.L.001"). Prefer an anatomical
        // word over an incidental substring such as "ear" in "bear".
        let chars: Vec<char> = label.chars().collect();
        let mut words = String::with_capacity(label.len() + 4);
        for (i, &c) in chars.iter().enumerate() {
            let prev = i.checked_sub(1).map(|j| chars[j]);
            let next = chars.get(i + 1).copied();
            if c.is_ascii_uppercase() {
                let split_camel = prev.is_some_and(|p| p.is_ascii_lowercase());
                let split_side = prev.is_some_and(|p| matches!(p, 'L' | 'R'))
                    && (i == 1 || chars.get(i - 2).is_some_and(|pp| !pp.is_ascii_alphabetic()))
                    && next.is_some_and(|n| n.is_ascii_lowercase());
                if split_camel || split_side {
                    words.push(' ');
                }
            }
            words.push(c.to_ascii_lowercase());
        }
        let choices: &[(PartCategory, &[&str])] = &[
            (Eyes, &["eye", "pupil", "iris", "lid"]),
            (Ears, &["ear", "pinna"]),
            (Mouths, &["mouth", "jaw", "beak", "fang", "tusk", "tooth", "teeth", "tongue", "muzzle"]),
            (Noses, &["nose", "nostril", "snout"]),
            (Head, &["head", "face", "brow", "cheek", "skull"]),
            (Horns, &["horn", "antler", "crest", "spike"]),
            (Shells, &["shell", "armor", "plate"]),
            (Hands, &["hand", "finger", "claw", "pincer", "grip"]),
            (Arms, &["arm", "shoulder", "forelimb", "forearm", "elbow"]),
            (Feet, &["foot", "feet", "paw", "toe", "hoof", "talon"]),
            (Legs, &["leg", "thigh", "hindlimb", "knee"]),
            (Tails, &["tail", "stinger"]),
            (Wings, &["wing", "fin", "feather", "flipper"]),
            (Slime, &["slime", "droplet", "gel"]),
            (Body, &["body", "chest", "neck", "torso", "belly", "pelvis"]),
        ];
        let group = words
            .rsplit(|c: char| !c.is_ascii_alphabetic())
            .find_map(|word| {
                let word =
                    ["left", "right", "upper", "lower"].iter().find_map(|p| word.strip_prefix(p)).unwrap_or(word);
                choices.iter().find(|(_, names)| names.iter().any(|name| word.starts_with(name))).map(|p| p.0)
            })
            .unwrap_or(Other);
        Self::new(label, group)
    }

    pub(crate) fn hash(&self, h: &mut blake3::Hasher) {
        h.update(b"library-tag");
        for s in [self.category.title(), self.kind.as_str(), self.label.as_str()] {
            h.update(&(s.len() as u32).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update(&[self.paired as u8]);
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        for (s, max) in [(&self.label, 48), (&self.kind, 32)] {
            if s.is_empty() || s.trim() != s || s.chars().count() > max || s.chars().any(char::is_control) {
                return Err("Use a label of 1–48 characters and a type of 1–32 characters");
            }
        }
        Ok(())
    }
}

#[test]
fn file_prefixes_and_copy_numbers_do_not_steal_the_part_category() {
    use PartCategory::*;
    for (name, expected) in [
        ("EarStudy body", Body),
        ("Bear.Body.L.001", Body),
        ("Bear", Other),
        ("LeftEar.L", Ears),
        ("leftforearm", Arms),
        ("Forearm.Brace", Arms),
        ("ear_tip.002", Ears),
        ("Clear Shell", Shells),
        ("EyeLid_R", Eyes),
        ("LHand", Hands),
        ("REar", Ears),
        ("TailFlipper", Wings),
    ] {
        assert_eq!(PartTag::guess(name).category, expected, "{name}");
    }
}
