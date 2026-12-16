//! Deterministic semantic hypotheses from coarse observation clauses.

use alife_core::BASIC_VOCABULARY_V1;

use crate::local_slm_prior::{validate_prompt_str, CA27_MAX_PROMPT_CHARS};
use crate::{
    BoundedSlmPriorProvider, LocalSlmPriorOutput, SlmLexiconAssociation, CA27_SLM_PRIOR_OUTPUT_SCHEMA,
    CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION,
};

pub const DETERMINISTIC_PRIOR_ID: &str = "deterministic-foundation-prior-v1";
pub const DETERMINISTIC_MAX_ASSOCIATIONS: usize = 3;
const MAX_TAGS: usize = 4;

#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicPriorProvider;

#[derive(Debug, Default, Clone, Copy)]
struct ObjectCue {
    shape: [f32; 3],
    chemical: [f32; 3],
}

#[derive(Debug, Default)]
struct Context {
    heard: [bool; 18],
    heard_clause: bool,
    hunger: Option<bool>,
    tiredness: Option<bool>,
    smell: Option<[f32; 3]>,
    touch: Option<[f32; 2]>,
    objects: [ObjectCue; 2],
    object_count: usize,
    terrain: bool,
}

impl BoundedSlmPriorProvider for DeterministicPriorProvider {
    fn generate_prior(
        &self,
        bounded_context: &str,
        _unusable_hint_feedback: bool,
    ) -> Result<LocalSlmPriorOutput, String> {
        validate_prompt_str(bounded_context, CA27_MAX_PROMPT_CHARS)
            .map_err(|e| format!("invalid deterministic prior context: {e:?}"))?;
        let ctx = Context::parse(bounded_context)?;
        let mut scores = [0.0_f32; 18];

        for (i, &heard) in ctx.heard.iter().enumerate() {
            if !heard {
                continue;
            }
            scores[i] = 0.9;
            let rels: &[(&str, f32)] = match BASIC_VOCABULARY_V1[i].0 {
                "food" => &[("eat", 0.45)],
                "toy" => &[("play", 0.45)],
                "obstacle" | "approach" | "retreat" => &[("look", 0.3)],
                "eat" | "root" | "fruit" | "seed" => &[("food", 0.6)],
                "rest" => &[("tired", 0.45)],
                "hungry" => &[("food", 0.45), ("eat", 0.35)],
                "tired" => &[("rest", 0.45)],
                "play" => &[("toy", 0.55), ("activity", 0.35)],
                "ball" => &[("toy", 0.6), ("play", 0.45)],
                "activity" => &[("toy", 0.45), ("play", 0.4)],
                _ => &[],
            };
            for &(tok, sc) in rels {
                merge(&mut scores, tok, sc);
            }
        }
        if ctx.hunger == Some(true) {
            merge(&mut scores, "hungry", 0.65);
        }
        if ctx.tiredness == Some(true) {
            merge(&mut scores, "tired", 0.65);
            merge(&mut scores, "rest", 0.35);
        }

        for obj in &ctx.objects[..ctx.object_count] {
            merge(&mut scores, "look", 0.2);
            for (name, shape, chem) in [
                ("root", [0.45, 0.9, 0.45], [0.8, 0.25, 0.35]),
                ("fruit", [0.85, 0.8, 0.85], [0.85, 0.65, 0.8]),
                ("seed", [0.55, 0.35, 0.45], [0.75, 0.1, 0.15]),
            ] {
                if near(obj.shape, shape) && near(obj.chemical, chem) {
                    merge(&mut scores, name, 0.55);
                    merge(&mut scores, "food", 0.6);
                }
            }
            if near(obj.chemical, [0.0; 3]) {
                if near(obj.shape, [0.8; 3]) {
                    merge(&mut scores, "ball", 0.55);
                    merge(&mut scores, "toy", 0.5);
                } else if near(obj.shape, [0.9, 0.65, 0.6]) {
                    merge(&mut scores, "activity", 0.55);
                    merge(&mut scores, "toy", 0.5);
                }
            }
        }
        if ctx.terrain {
            merge(&mut scores, "look", 0.2);
        }

        let mut ranked = [0_usize; 18];
        let mut rlen = 0;
        for (i, &s) in scores.iter().enumerate() {
            if s > 0.0 {
                ranked[rlen] = i;
                rlen += 1;
            }
        }
        let top = &mut ranked[..rlen];
        top.sort_by(|&l, &r| scores[r].total_cmp(&scores[l]).then_with(|| l.cmp(&r)));
        let top = &top[..rlen.min(DETERMINISTIC_MAX_ASSOCIATIONS)];
        let known = !top.is_empty();
        let lexicon_associations = if known {
            top.iter()
                .map(|&i| SlmLexiconAssociation { token: BASIC_VOCABULARY_V1[i].0.into(), salience: scores[i] })
                .collect()
        } else {
            vec![SlmLexiconAssociation { token: "activity".into(), salience: 0.0 }]
        };
        let mut perception_tags = Vec::with_capacity(MAX_TAGS);
        perception_tags.push("deterministic-rules".into());
        perception_tags.push("uncertain-hypotheses".into());
        for (cond, tag) in [
            (ctx.heard.iter().any(|&v| v), "heard-words"),
            (ctx.hunger == Some(true) || ctx.tiredness == Some(true), "bodily-needs"),
            (ctx.object_count > 0 || ctx.terrain, "visual-cues"),
            (ctx.smell.is_some() || ctx.touch.is_some(), "unclassified-senses"),
        ] {
            if cond && perception_tags.len() < MAX_TAGS {
                perception_tags.push(tag.into());
            }
        }
        let output = LocalSlmPriorOutput {
            schema: CA27_SLM_PRIOR_OUTPUT_SCHEMA.into(),
            schema_version: CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION,
            model: DETERMINISTIC_PRIOR_ID.into(),
            salience_labels: if known {
                top.iter().map(|&i| BASIC_VOCABULARY_V1[i].0.into()).collect()
            } else {
                vec!["unknown".into()]
            },
            context_summary: if known {
                "Rule candidates from heard words, needs and sensed cues; identity and edibility unknown".into()
            } else {
                "No supported vocabulary association; identity and edibility unknown".into()
            },
            lexicon_associations,
            perception_tags,
            can_issue_actions: false,
            can_rewrite_weights: false,
            can_bypass_arbitration: false,
            hidden_vector_injection: false,
            bounded_context_only: true,
        };
        output.validate().map_err(|e| format!("invalid deterministic prior output: {e:?}"))?;
        Ok(output)
    }
}

fn merge(scores: &mut [f32; 18], token: &str, score: f32) {
    if let Some(i) = BASIC_VOCABULARY_V1.iter().position(|&(w, _)| w == token) {
        scores[i] = scores[i].max(score);
    }
}

fn near(a: [f32; 3], p: [f32; 3]) -> bool {
    a.iter().zip(p).all(|(x, y)| (*x - y).abs() <= 0.061)
}

impl Context {
    fn parse(text: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for clause in text.split(';').map(str::trim).filter(|v| !v.is_empty()) {
            if let Some(words) = clause.strip_prefix("heard words ") {
                if ctx.heard_clause || words.split_whitespace().count() > 6 {
                    return Err("duplicate or oversized heard-word clause".into());
                }
                ctx.heard_clause = true;
                for w in words.split_whitespace() {
                    if let Some(i) = BASIC_VOCABULARY_V1.iter().position(|&(known, _)| known == w) {
                        ctx.heard[i] = true;
                    }
                }
            } else if clause == "heard words" {
                if ctx.heard_clause {
                    return Err("duplicate heard-word clause".into());
                }
                ctx.heard_clause = true;
            } else if let Some(lvl) = clause.strip_prefix("hunger ") {
                parse_need(&mut ctx.hunger, lvl)?;
            } else if let Some(lvl) = clause.strip_prefix("tiredness ") {
                parse_need(&mut ctx.tiredness, lvl)?;
            } else if let Some(vals) = clause.strip_prefix("smells chemical levels ") {
                if ctx.smell.is_some() {
                    return Err("duplicate smell clause".into());
                }
                ctx.smell = Some(parse_triple(vals, 0.0, 1.0)?);
            } else if let Some(vals) = clause.strip_prefix("feels contact pressure ") {
                if ctx.touch.is_some() {
                    return Err("duplicate touch clause".into());
                }
                let (p, g) = vals.split_once(" grip ").ok_or("invalid contact clause")?;
                ctx.touch = Some([parse_scalar(p, 0.0, 1.0)?, parse_scalar(g, 0.0, 1.0)?]);
            } else if let Some(vals) = clause.strip_prefix("sees object color ") {
                if ctx.object_count == 2 {
                    return Err("too many sensed object clauses".into());
                }
                let (color, rest) = vals.split_once(" shape ").ok_or("invalid object clause")?;
                let (shape, chem) = rest.split_once(" chemical ").ok_or("invalid object clause")?;
                parse_triple(color, 0.0, 1.0)?;
                ctx.objects[ctx.object_count] =
                    ObjectCue { shape: parse_triple(shape, 0.0, 1.0)?, chemical: parse_triple(chem, -1.0, 1.0)? };
                ctx.object_count += 1;
            } else if clause == "sees nearby terrain surface" {
                ctx.terrain = true;
            }
        }
        Ok(ctx)
    }
}

fn parse_need(dest: &mut Option<bool>, lvl: &str) -> Result<(), String> {
    if dest.is_some() {
        return Err("duplicate or conflicting bodily-need clause".into());
    }
    *dest = Some(match lvl {
        "high" => true,
        "low" => false,
        _ => return Err("invalid bodily-need level".into()),
    });
    Ok(())
}

fn parse_scalar(text: &str, min: f32, max: f32) -> Result<f32, String> {
    let v: f32 = text.parse().map_err(|_| "invalid sensory scalar")?;
    if !v.is_finite() || !(min..=max).contains(&v) {
        return Err("sensory scalar outside canonical bounds".into());
    }
    Ok(v)
}

fn parse_triple(text: &str, min: f32, max: f32) -> Result<[f32; 3], String> {
    let mut vals = text.split(',');
    let out = [
        parse_scalar(vals.next().ok_or("missing sensory component")?, min, max)?,
        parse_scalar(vals.next().ok_or("missing sensory component")?, min, max)?,
        parse_scalar(vals.next().ok_or("missing sensory component")?, min, max)?,
    ];
    if vals.next().is_some() {
        return Err("too many sensory components".into());
    }
    Ok(out)
}
