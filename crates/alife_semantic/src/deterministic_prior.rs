//! Deterministic semantic hypotheses from coarse observation clauses.
//!
//! Word relations suggest associations, not observed referents. Physical
//! prototypes use sensed shape and chemistry, without object identity or hidden
//! lesson labels. These are rule-generated hints, not recorded model replies.

use alife_core::BASIC_VOCABULARY_V1;

use crate::local_slm_prior::CA27_MAX_PROMPT_CHARS;
use crate::{
    BoundedSlmPriorProvider, LocalSlmPriorOutput, LocalSlmPriorRequest, SlmLexiconAssociation,
    CA27_SLM_PRIOR_OUTPUT_SCHEMA, CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION,
};

pub const DETERMINISTIC_PRIOR_ID: &str = "deterministic-foundation-prior-v1";
/// Match the live providers' requested hint bandwidth, despite the wider CA27 schema.
pub const DETERMINISTIC_MAX_ASSOCIATIONS: usize = 3;
const MAX_TAGS: usize = 4;

/// Stateless, bounded semantic associations for the current 18-word codebook.
/// All scores are confidence-like hints, never motor or action-selection scores.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicPriorProvider;

#[derive(Debug, Default)]
struct Context {
    heard: [bool; 18],
    heard_clause: bool,
    hunger: Option<bool>,
    tiredness: Option<bool>,
    smell: Option<[f32; 3]>,
    touch: Option<[f32; 2]>,
    objects: Vec<ObjectCue>,
    terrain: bool,
}

#[derive(Debug)]
struct ObjectCue {
    shape: [f32; 3],
    chemical: [f32; 3],
}

impl BoundedSlmPriorProvider for DeterministicPriorProvider {
    fn generate_prior(
        &self,
        bounded_context: &str,
        _unusable_hint_feedback: bool,
    ) -> Result<LocalSlmPriorOutput, String> {
        LocalSlmPriorRequest {
            request_id: 1,
            prompt: bounded_context.to_string(),
        }
        .validate(CA27_MAX_PROMPT_CHARS)
        .map_err(|error| format!("invalid deterministic prior context: {error:?}"))?;
        let context = Context::parse(bounded_context)?;
        let mut scores = [0.0_f32; 18];

        for (index, heard) in context.heard.iter().enumerate() {
            if !heard {
                continue;
            }
            scores[index] = 0.9;
            // General word relations. They never declare an observed object,
            // current need, legal action, or a correct lesson response.
            let relations: &[(&str, f32)] = match BASIC_VOCABULARY_V1[index].0 {
                "food" => &[("eat", 0.45)],
                "toy" => &[("play", 0.45)],
                "obstacle" => &[("look", 0.3)],
                "approach" | "retreat" => &[("look", 0.3)],
                "eat" => &[("food", 0.6)],
                "rest" => &[("tired", 0.45)],
                "hungry" => &[("food", 0.45), ("eat", 0.35)],
                "tired" => &[("rest", 0.45)],
                "play" => &[("toy", 0.55), ("activity", 0.35)],
                "ball" => &[("toy", 0.6), ("play", 0.45)],
                "root" | "fruit" | "seed" => &[("food", 0.6)],
                "activity" => &[("toy", 0.45), ("play", 0.4)],
                _ => &[],
            };
            for &(token, score) in relations {
                merge(&mut scores, token, score);
            }
        }
        if context.hunger == Some(true) {
            merge(&mut scores, "hungry", 0.65);
        }
        if context.tiredness == Some(true) {
            merge(&mut scores, "tired", 0.65);
            merge(&mut scores, "rest", 0.35);
        }

        for object in &context.objects {
            merge(&mut scores, "look", 0.2);
            // These small physical recipes are coarse hypotheses about current
            // sensed shape + chemistry, not raw world-kind classifications.
            // 0.061 admits the canonical builder's one-decimal rounding only.
            for (name, shape, chemical) in [
                ("root", [0.45, 0.9, 0.45], [0.8, 0.25, 0.35]),
                ("fruit", [0.85, 0.8, 0.85], [0.85, 0.65, 0.8]),
                ("seed", [0.55, 0.35, 0.45], [0.75, 0.1, 0.15]),
            ] {
                if near(object.shape, shape) && near(object.chemical, chemical) {
                    merge(&mut scores, name, 0.55);
                    merge(&mut scores, "food", 0.6);
                }
            }
            if near(object.chemical, [0.0; 3]) {
                if near(object.shape, [0.8; 3]) {
                    merge(&mut scores, "ball", 0.55);
                    merge(&mut scores, "toy", 0.5);
                } else if near(object.shape, [0.9, 0.65, 0.6]) {
                    merge(&mut scores, "activity", 0.55);
                    merge(&mut scores, "toy", 0.5);
                }
            }
        }
        if context.terrain {
            // The clause reports a solid surface, without its identity or
            // traversability. It supports attention, not an obstacle claim.
            merge(&mut scores, "look", 0.2);
        }
        // Smell is a partial signed-band sample and grip is generic contact.
        // Neither proves food, edibility, a held item, or its kind.

        let mut ranked: Vec<usize> = (0..scores.len())
            .filter(|&index| scores[index] > 0.0)
            .collect();
        ranked.sort_by(|&left, &right| {
            scores[right]
                .total_cmp(&scores[left])
                .then_with(|| left.cmp(&right))
        });
        ranked.truncate(DETERMINISTIC_MAX_ASSOCIATIONS);
        let known = !ranked.is_empty();
        let associations = if known {
            ranked
                .iter()
                .map(|&index| SlmLexiconAssociation {
                    token: BASIC_VOCABULARY_V1[index].0.into(),
                    salience: scores[index],
                })
                .collect()
        } else {
            // The schema requires a row. Zero carries no receiver input, and
            // keeps the interface within its fixed 18-word vocabulary.
            vec![SlmLexiconAssociation {
                token: "activity".into(),
                salience: 0.0,
            }]
        };
        let mut tags = vec!["deterministic-rules".into(), "uncertain-hypotheses".into()];
        if context.heard.iter().any(|value| *value) {
            tags.push("heard-words".into());
        }
        if context.hunger == Some(true) || context.tiredness == Some(true) {
            tags.push("bodily-needs".into());
        }
        if !context.objects.is_empty() || context.terrain {
            tags.push("visual-cues".into());
        }
        if context.smell.is_some() || context.touch.is_some() {
            tags.push("unclassified-senses".into());
        }
        tags.truncate(MAX_TAGS);
        let output = LocalSlmPriorOutput {
            schema: CA27_SLM_PRIOR_OUTPUT_SCHEMA.into(),
            schema_version: CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION,
            model: DETERMINISTIC_PRIOR_ID.into(),
            salience_labels: if known {
                ranked
                    .iter()
                    .take(DETERMINISTIC_MAX_ASSOCIATIONS)
                    .map(|&index| BASIC_VOCABULARY_V1[index].0.into())
                    .collect()
            } else {
                vec!["unknown".into()]
            },
            context_summary: if known {
                "Rule candidates from heard words, needs and sensed cues; identity and edibility unknown".into()
            } else {
                "No supported vocabulary association; identity and edibility unknown".into()
            },
            lexicon_associations: associations,
            perception_tags: tags,
            can_issue_actions: false,
            can_rewrite_weights: false,
            can_bypass_arbitration: false,
            hidden_vector_injection: false,
            bounded_context_only: true,
        };
        output
            .validate()
            .map_err(|error| format!("invalid deterministic prior output: {error:?}"))?;
        Ok(output)
    }
}

fn merge(scores: &mut [f32; 18], token: &str, score: f32) {
    if let Some(index) = BASIC_VOCABULARY_V1
        .iter()
        .position(|&(word, _)| word == token)
    {
        scores[index] = scores[index].max(score);
    }
}

fn near(actual: [f32; 3], prototype: [f32; 3]) -> bool {
    actual
        .iter()
        .zip(prototype)
        .all(|(actual, prototype)| (*actual - prototype).abs() <= 0.061)
}

impl Context {
    fn parse(text: &str) -> Result<Self, String> {
        let mut context = Self::default();
        for clause in text
            .split(';')
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            if let Some(words) = clause.strip_prefix("heard words ") {
                if context.heard_clause || words.split_whitespace().count() > 6 {
                    return Err("duplicate or oversized heard-word clause".into());
                }
                context.heard_clause = true;
                for word in words.split_whitespace() {
                    if let Some(index) = BASIC_VOCABULARY_V1
                        .iter()
                        .position(|&(known, _)| known == word)
                    {
                        context.heard[index] = true;
                    }
                }
            } else if clause == "heard words" {
                if context.heard_clause {
                    return Err("duplicate heard-word clause".into());
                }
                context.heard_clause = true;
            } else if let Some(level) = clause.strip_prefix("hunger ") {
                parse_need(&mut context.hunger, level)?;
            } else if let Some(level) = clause.strip_prefix("tiredness ") {
                parse_need(&mut context.tiredness, level)?;
            } else if let Some(values) = clause.strip_prefix("smells chemical levels ") {
                if context.smell.is_some() {
                    return Err("duplicate smell clause".into());
                }
                context.smell = Some(parse_triple(values, 0.0, 1.0)?);
            } else if let Some(values) = clause.strip_prefix("feels contact pressure ") {
                if context.touch.is_some() {
                    return Err("duplicate touch clause".into());
                }
                let (pressure, grip) = values
                    .split_once(" grip ")
                    .ok_or("invalid contact clause")?;
                context.touch = Some([
                    parse_scalar(pressure, 0.0, 1.0)?,
                    parse_scalar(grip, 0.0, 1.0)?,
                ]);
            } else if let Some(values) = clause.strip_prefix("sees object color ") {
                if context.objects.len() == 2 {
                    return Err("too many sensed object clauses".into());
                }
                let (color, rest) = values
                    .split_once(" shape ")
                    .ok_or("invalid object clause")?;
                let (shape, chemical) = rest
                    .split_once(" chemical ")
                    .ok_or("invalid object clause")?;
                // Validate color, but do not derive meaning from it.
                parse_triple(color, 0.0, 1.0)?;
                context.objects.push(ObjectCue {
                    shape: parse_triple(shape, 0.0, 1.0)?,
                    chemical: parse_triple(chemical, -1.0, 1.0)?,
                });
            } else if clause == "sees nearby terrain surface" {
                context.terrain = true;
            }
            // Unrecognized clauses are not facts. In particular, appended
            // names, labels, IDs, goals or hidden positions cannot bias hints.
        }
        Ok(context)
    }
}

fn parse_need(destination: &mut Option<bool>, level: &str) -> Result<(), String> {
    if destination.is_some() {
        return Err("duplicate or conflicting bodily-need clause".into());
    }
    *destination = Some(match level {
        "high" => true,
        "low" => false,
        _ => return Err("invalid bodily-need level".into()),
    });
    Ok(())
}

fn parse_scalar(text: &str, minimum: f32, maximum: f32) -> Result<f32, String> {
    let value: f32 = text.parse().map_err(|_| "invalid sensory scalar")?;
    if !value.is_finite() || !(minimum..=maximum).contains(&value) {
        return Err("sensory scalar outside canonical bounds".into());
    }
    Ok(value)
}

fn parse_triple(text: &str, minimum: f32, maximum: f32) -> Result<[f32; 3], String> {
    let mut values = text.split(',');
    let mut output = [0.0; 3];
    for value in &mut output {
        *value = parse_scalar(
            values.next().ok_or("missing sensory component")?,
            minimum,
            maximum,
        )?;
    }
    if values.next().is_some() {
        return Err("too many sensory components".into());
    }
    Ok(output)
}
