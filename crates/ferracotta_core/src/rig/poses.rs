//! User clips use the same local XYZ angles as Flex. Time is in seconds.
//! A positive first key implicitly starts at rest. An explicit zero key
//! allows a held pose or a transition that starts away from rest.
use super::*;
const MAX_KEYS: usize = 128;
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseKey {
    pub time: f32,
    pub angles: Vec<V>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseClip {
    pub name: String,
    pub keys: Vec<PoseKey>,
    /// Drive this open-to-closed motion from the character's eyelids.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub eyelids: bool,
    /// Repeat this pose sequence during locomotion instead of the captured stride.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub walk: bool,
    /// Play this pose sequence while the character is signalling.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub greet: bool,
}
impl PoseClip {
    // Extra keys shape the motion. A single saved pose is the closed target.
    // Differences from the opening key leave any stationary joints untouched.
    pub(super) fn eyelid_bends(&self, amount: f32) -> Vec<V> {
        let Some(last) = self.keys.last() else { return Vec::new() };
        if self.keys.len() == 1 {
            return last.angles.iter().map(|v| scale(*v, amount)).collect();
        }
        let first = &self.keys[0];
        let mut pose = self.sample(last.time * amount);
        if first.time == 0. {
            for (angle, start) in pose.iter_mut().zip(&first.angles) {
                *angle = sub(*angle, *start);
            }
        }
        pose
    }

    pub fn duration(&self) -> f32 {
        self.keys.last().map_or(0., |k| k.time).max(0.1)
    }
    pub fn sample(&self, time: f32) -> Vec<V> {
        let time = time.clamp(0., self.duration());
        let i = self.keys.partition_point(|k| k.time < time);
        let Some(right) = self.keys.get(i) else {
            return self.keys.last().map_or_else(Vec::new, |k| k.angles.clone());
        };
        if time == right.time {
            return right.angles.clone();
        }
        let left = i.checked_sub(1).map(|j| &self.keys[j]);
        let t0 = left.map_or(0., |k| k.time);
        let t = (time - t0) / (right.time - t0);
        right.angles.iter().enumerate().map(|(j, &end)| lerp3(left.map_or([0.; 3], |k| k.angles[j]), end, t)).collect()
    }
    pub(super) fn valid(&self, n: usize) -> bool {
        !self.name.trim().is_empty()
            && self.name.len() <= 64
            && !self.name.chars().any(char::is_control)
            && !["Walk", "Greet", "Flex"].iter().any(|s| s.eq_ignore_ascii_case(&self.name))
            && (1..=MAX_KEYS).contains(&self.keys.len())
            && self.keys.windows(2).all(|v| v[0].time < v[1].time)
            && self.keys.iter().all(|k| {
                (0.0..=60.).contains(&k.time)
                    && k.angles.len() == n
                    && k.angles.iter().flatten().all(|x| (-180.0..=180.).contains(x))
            })
    }
    pub(super) fn hash(&self, h: &mut blake3::Hasher) {
        h.update(&[self.name.len() as u8, self.keys.len() as u8]);
        h.update(self.name.as_bytes());
        if self.eyelids {
            h.update(b"eyelid_driver");
        }
        if self.walk {
            h.update(b"walk_driver");
        }
        if self.greet {
            h.update(b"greet_driver");
        }
        for k in &self.keys {
            h.update(&k.time.to_le_bytes());
            for x in k.angles.iter().flatten() {
                h.update(&x.to_le_bytes());
            }
        }
    }
}
impl Rig {
    pub fn apply_pose(&mut self, name: &str, time: f32) -> Result<(), String> {
        if !(0.0..=60.).contains(&time) {
            return Err("Use a clip time between 0 and 60 seconds".into());
        }
        let clip = self.animations.iter().find(|c| c.name == name).ok_or("Select a saved clip first")?;
        for (b, v) in self.bones.iter_mut().zip(clip.sample(time)) {
            b.flex = v;
        }
        Ok(())
    }
    pub(super) fn hold(&mut self, name: &str, bone: &str, branch: bool) -> Result<(), String> {
        let joint = self.index(bone)?;
        let mut mask = if branch { self.branch_mask(joint)? } else { vec![false; self.bones.len()] };
        mask[joint] = true;
        let clip = self.animations.iter_mut().find(|c| c.name == name).ok_or("Select a saved clip first")?;
        // Clips can start with an implicit rest pose. Materialize it only
        // when a nonzero hold would otherwise fade in from rest.
        if clip.keys.first().is_some_and(|key| key.time > 0.)
            && self.bones.iter().zip(&mask).any(|(b, &on)| on && b.flex != [0.; 3])
        {
            if clip.keys.len() == MAX_KEYS {
                return Err("This hold needs a key at zero. Free a key or move the first key to zero.".into());
            }
            clip.keys.insert(0, PoseKey { time: 0., angles: vec![[0.; 3]; self.bones.len()] });
        }
        for (i, &on) in mask.iter().enumerate() {
            if on {
                for key in &mut clip.keys {
                    key.angles[i] = self.bones[i].flex;
                }
            }
        }
        Ok(())
    }

    pub(super) fn key(&mut self, name: &str, time: f32, remove: bool) -> Result<(), String> {
        if !(0.0..=60.).contains(&time) {
            return Err("Use a key time between 0 and 60 seconds".into());
        }
        let index = match self.animations.iter().position(|c| c.name == name) {
            Some(i) => i,
            None if remove => return Err("Unknown clip".into()),
            None => {
                self.animations.push(PoseClip {
                    name: name.into(),
                    keys: vec![],
                    eyelids: false,
                    walk: false,
                    greet: false,
                });
                self.animations.len() - 1
            }
        };
        let keys = &mut self.animations[index].keys;
        let found = keys.binary_search_by(|k| k.time.partial_cmp(&time).unwrap());
        if remove {
            keys.remove(found.map_err(|_| "No key at this time")?);
            if keys.is_empty() {
                self.animations.remove(index);
            }
        } else {
            let key = PoseKey { time, angles: self.bones.iter().map(|b| b.flex).collect() };
            match found {
                Ok(i) => keys[i] = key,
                Err(i) => keys.insert(i, key),
            }
        }
        Ok(())
    }
}
