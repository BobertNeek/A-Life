use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FeedbackRule {
    FoodProgress {
        target: String,
    },
    MovementCommand {
        target: String,
        cue_offset_ticks: u16,
        intent: MovementIntent,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementIntent {
    Approach,
    Retreat,
}

#[derive(Clone)]
pub(super) struct TeachingFeedback {
    target: WorldEntityId,
    command: Option<CommandTimer>,
}

#[derive(Clone)]
struct CommandTimer {
    tokens: Vec<LanguageTokenId>,
    offset: u16,
    intent: MovementIntent,
    heard: bool,
    since: Option<u64>,
    done: bool,
}

impl CommandTimer {
    fn should_prompt(
        &mut self,
        tick: u64,
        just_heard: bool,
        actionable: bool,
        moved: bool,
    ) -> bool {
        if tick < u64::from(self.offset) || self.done {
            return false;
        }
        self.heard |= just_heard;
        if !self.heard {
            return false;
        }
        if moved {
            self.done = true;
            return false;
        }
        if !actionable {
            self.since = None;
            return false;
        }
        let start = *self.since.get_or_insert(tick);
        if tick - start < 3 * u64::from(alife_core::WORLD_TICKS_PER_SECOND) {
            return false;
        }
        self.done = true;
        true
    }
}

impl TeachingFeedback {
    pub(super) fn new(
        rule: &FeedbackRule,
        resolver: &RoomTargetResolver,
        cues: &[Utterance],
    ) -> Result<Self> {
        let (target, command) = match rule {
            FeedbackRule::FoodProgress { target } => (target, None),
            FeedbackRule::MovementCommand {
                target,
                cue_offset_ticks,
                intent,
            } => {
                let mut matching = cues
                    .iter()
                    .filter(|cue| cue.spec.offset_ticks == *cue_offset_ticks);
                let cue = matching.next().ok_or_else(|| {
                    Error::request(
                        "movement feedback requires a scheduled command at its cue offset",
                    )
                })?;
                if matching.next().is_some() {
                    return Err(Error::request(
                        "movement feedback requires a unique command at its cue offset",
                    ));
                }
                (
                    target,
                    Some(CommandTimer {
                        tokens: cue.tokens.clone(),
                        offset: *cue_offset_ticks,
                        intent: *intent,
                        heard: false,
                        since: None,
                        done: false,
                    }),
                )
            }
        };
        Ok(Self {
            target: resolver.resolve(target)?,
            command,
        })
    }
}

impl RoomRun {
    pub(super) fn apply_teaching_feedback(
        &mut self,
        evidence: &DecisionEvidenceRow,
    ) -> Result<f32> {
        let (Some(before), Some(after)) = (self.pose_before, self.actor_position()) else {
            return Ok(0.0);
        };
        let Some(feedback) = self.teaching_feedback.as_mut() else {
            return Ok(0.0);
        };
        let world = &mut self.room.world;
        let actor = self.room.actor;
        let Some(object) = world.entity(feedback.target) else {
            return Ok(0.0);
        };
        if object.consumed || object.carried_by.is_some() {
            if object.consumed || object.carried_by == Some(actor) {
                if let Some(command) = &mut feedback.command {
                    command.done = true;
                }
            }
            return Ok(0.0);
        }
        let goal = object.position;
        let Some(record) = world.organism_registry().get(actor) else {
            return Ok(0.0);
        };
        let drives = &record.biochemistry().homeostasis.drives;
        let pain = drives.pain;
        let d = distance_change(goal, before, after);
        let dx = goal.x - before.x;
        let dz = goal.z - before.z;
        let dist = dx.hypot(dz);
        let moved = (after.x - before.x).hypot(after.z - before.z) > 0.001;
        let dose = if let Some(command) = &mut feedback.command {
            let wanted = match command.intent {
                MovementIntent::Approach => 101,
                MovementIntent::Retreat => 102,
            };
            let offered = evidence
                .candidates
                .iter()
                .any(|c| c.target.entity == Some(feedback.target) && c.action_id.raw() == wanted);
            let end = match command.intent {
                MovementIntent::Approach => goal,
                MovementIntent::Retreat if dist > 0.0001 => Vec3f {
                    x: before.x - 0.12 * dx / dist,
                    y: before.y,
                    z: before.z - 0.12 * dz / dist,
                },
                MovementIntent::Retreat => before,
            };
            let clear = offered && world.route_segment_is_clear(before, end);
            let heard = evidence
                .patch
                .pre_action()
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .collect::<Vec<_>>();
            let match_cue = heard.windows(command.tokens.len()).any(|w| {
                w.iter()
                    .zip(&command.tokens)
                    .enumerate()
                    .all(|(i, (h, t))| {
                        h.utterance_id == w[0].utterance_id
                            && h.source_kind == UtteranceSourceKind::Player
                            && h.addressee.is_none_or(|to| to == actor)
                            && h.sequence_position as usize == i
                            && h.token_id == u32::from(t.raw())
                    })
            });
            if !command.should_prompt(
                evidence.tick.saturating_sub(self.cut_tick),
                match_cue,
                clear,
                moved,
            ) {
                return Ok(0.0);
            }
            0.02
        } else {
            // Feedback must be independent of optional observation logging.
            let appetite = f64::from(evidence.patch.pre_action().homeostasis().drives.hunger);
            if object.kind != WorldObjectKind::Food
                || appetite <= 0.15
                || d <= 0.001
                || !world.route_segment_is_clear(before, goal)
            {
                return Ok(0.0);
            }
            (0.02 * ((appetite - 0.15) / 0.85).clamp(0.0, 1.0)) as f32
        };
        let new_pain = (pain + dose).min(1.0);
        world
            .apply_organism_chemical_overrides(
                actor,
                &alife_core::ChemicalOverrides {
                    pain: Some(new_pain),
                    ..Default::default()
                },
            )
            .map_err(Error::request)?;
        Ok(new_pain - pain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movement_feedback_needs_one_unambiguous_cue() {
        let mut resolver = RoomTargetResolver::default();
        resolver.insert("fruit".into(), WorldEntityId(1));
        let rule = FeedbackRule::MovementCommand {
            target: "fruit".into(),
            cue_offset_ticks: 6,
            intent: MovementIntent::Approach,
        };
        let cue = Utterance {
            spec: ScheduledUtteranceSpec {
                offset_ticks: 6,
                source_position: Vec3f {
                    x: 0.,
                    y: 0.,
                    z: 0.,
                },
                addressee_organism: false,
                address_peer: false,
                words: vec!["come".into()],
            },
            addressee: None,
            tokens: vec![LanguageTokenId::new(1).unwrap()],
        };
        assert!(TeachingFeedback::new(&rule, &resolver, &[]).is_err());
        assert!(TeachingFeedback::new(&rule, &resolver, std::slice::from_ref(&cue)).is_ok());
        assert!(TeachingFeedback::new(&rule, &resolver, &[cue.clone(), cue]).is_err());
    }

    #[test]
    fn cue_must_be_heard_and_actionable_for_three_simulated_seconds() {
        let template = CommandTimer {
            tokens: vec![],
            offset: 6,
            intent: MovementIntent::Approach,
            heard: false,
            since: None,
            done: false,
        };
        let mut timer = template.clone();
        assert!(!timer.should_prompt(10, false, true, false));
        assert!(!timer.should_prompt(14, true, true, false));
        assert!(!timer.should_prompt(34, false, false, false));
        assert!(!timer.should_prompt(40, false, true, false));
        assert!(!timer.should_prompt(99, false, true, false));
        assert!(timer.should_prompt(100, false, true, false));
        assert!(!timer.should_prompt(180, false, true, false));
        let mut moving = template;
        assert!(!moving.should_prompt(10, true, true, true));
        assert!(!moving.should_prompt(100, false, true, false));
    }
}
