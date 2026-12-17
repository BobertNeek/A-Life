//! A portable face assignment for guided model import. The assignments
//! refer to the evaluated, oriented model rather than to Blender object IDs.
use crate::{blueprint::MAX_ATTACHMENTS, PartTag, SourceMesh};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImportMode {
    Part,
    Creature,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ImportPlan {
    pub version: u8,
    pub mode: ImportMode,
    /// Refuse to apply face numbers to a changed model or a different mode.
    pub source_digest: String,
    /// Entry zero is the torso for a creature or the only mesh in part mode.
    pub groups: Vec<PartTag>,
    /// One zero-based group index per triangle, in the evaluated source order.
    pub assignments: Vec<u8>,
}

impl ImportPlan {
    pub fn new(mode: ImportMode, mesh: &SourceMesh, groups: Vec<PartTag>, assignments: Vec<u8>) -> Self {
        let mut digest = blake3::Hasher::new();
        mesh.hash_geometry(&mut digest);
        Self { version: 1, mode, source_digest: digest.finalize().to_hex().to_string(), groups, assignments }
    }

    pub fn check(&self, original: &ImportPlan) -> Result<(), String> {
        if self.version != 1
            || self.source_digest != original.source_digest
            || self.mode != original.mode
            || self.assignments.len() != original.assignments.len()
        {
            return Err("This plan is for another model or import mode. Generate a fresh plan.".into());
        }
        if self.groups.is_empty()
            || self.groups.len() > MAX_ATTACHMENTS + 1
            || (self.mode == ImportMode::Part && self.groups.len() != 1)
        {
            return Err("Choose one part or a body with up to 32 selections".into());
        }
        let mut counts = vec![0; self.groups.len()];
        for &group in &self.assignments {
            *counts.get_mut(usize::from(group)).ok_or("A triangle references a missing selection")? += 1;
        }
        for (i, tag) in self.groups.iter().enumerate() {
            tag.validate()?;
            if counts[i] == 0 {
                return Err(if i == 0 {
                    "Leave some faces on the body".into()
                } else {
                    format!("Paint faces for {} or remove the empty selection", tag.label)
                });
            }
        }
        Ok(())
    }

    pub fn remove(&mut self, index: usize) {
        if index == 0 || index >= self.groups.len() {
            return;
        }
        self.groups.remove(index);
        for id in &mut self.assignments {
            if *id as usize == index {
                *id = 0;
            } else if *id as usize > index {
                *id -= 1;
            }
        }
    }
}
