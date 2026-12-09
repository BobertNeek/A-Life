use std::collections::{BTreeMap, BTreeSet};

use alife_core::{
    Confidence, LanguageCodebookV1, LanguageTokenId, NovelLanguageToken, ScaffoldContractError,
    SpeechActKind, SpeechMotorPayload, SpeechTranslationInput, SpeechTranslationReceipt,
    SpeechTranslationRequest, SurfaceTokenBinding, Validate,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "local-llamacpp")]
use crate::{
    local_llamacpp::{validate_local_llamacpp_host, LlamaCppServerClient},
    local_slm_prior::{
        parse_llamacpp_chat_response, CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS,
        CA27_DEFAULT_LLAMA_CPP_SLM_PORT,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationAssistance {
    Disabled,
    SlmAssisted,
}

#[derive(Debug, Clone)]
pub struct BoundedSpeechTranslator {
    model_identity: String,
}

impl BoundedSpeechTranslator {
    pub fn new(
        model_identity: impl Into<String>,
        assistance: TranslationAssistance,
    ) -> Result<Self, ScaffoldContractError> {
        let model_identity = model_identity.into();
        if model_identity.trim().is_empty()
            || model_identity.chars().count() > 128
            || assistance == TranslationAssistance::SlmAssisted
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(Self { model_identity })
    }

    pub fn translate(
        &self,
        request: &SpeechTranslationRequest,
    ) -> Result<SpeechTranslationReceipt, ScaffoldContractError> {
        request.validate_contract()?;
        let bindings = request
            .known_bindings
            .iter()
            .map(|binding| (binding.surface.as_str(), binding.token))
            .collect::<BTreeMap<_, _>>();
        let codebook = LanguageCodebookV1::canonical();

        let (literal_tokens, novel_tokens, rendered_words, uncertain) = match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let words = normalized_words(text);
                let mut used = request
                    .known_bindings
                    .iter()
                    .map(|binding| binding.token.raw())
                    .collect::<BTreeSet<_>>();
                let mut novel_assignments = BTreeMap::<String, LanguageTokenId>::new();
                let mut literal_tokens = Vec::with_capacity(words.len());
                let mut novel_tokens = Vec::new();
                for word in words
                    .into_iter()
                    .take(usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS))
                {
                    if let Some(token) = bindings.get(word.as_str()).copied() {
                        literal_tokens.push(token);
                    } else {
                        let token = if let Some(token) = novel_assignments.get(&word).copied() {
                            token
                        } else {
                            let token = allocate_novel_token(&word, &mut used)?;
                            novel_assignments.insert(word.clone(), token);
                            novel_tokens.push(NovelLanguageToken {
                                token,
                                surface: word.clone(),
                            });
                            token
                        };
                        literal_tokens.push(token);
                    }
                }
                if literal_tokens.is_empty() {
                    return Err(ScaffoldContractError::InvalidPerceptionFrame);
                }
                let rendered_words = literal_tokens
                    .iter()
                    .copied()
                    .map(|token| codebook.pronounceable_symbol(token))
                    .collect::<Vec<_>>();
                let uncertain = !novel_tokens.is_empty();
                (literal_tokens, novel_tokens, rendered_words, uncertain)
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let by_token = request
                    .known_bindings
                    .iter()
                    .map(|binding| (binding.token, binding.surface.as_str()))
                    .collect::<BTreeMap<_, _>>();
                let mut uncertain = false;
                let rendered_words = tokens
                    .iter()
                    .copied()
                    .map(|token| {
                        by_token.get(&token).map_or_else(
                            || {
                                uncertain = true;
                                codebook.pronounceable_symbol(token)
                            },
                            |surface| (*surface).to_string(),
                        )
                    })
                    .collect::<Vec<_>>();
                (tokens.clone(), Vec::new(), rendered_words, uncertain)
            }
        };

        let known_tokens = request
            .known_bindings
            .iter()
            .map(|binding| binding.token)
            .collect::<BTreeSet<_>>();
        let known_count = literal_tokens
            .iter()
            .filter(|token| known_tokens.contains(token))
            .count();
        let confidence_value = if uncertain {
            (known_count as f32 / literal_tokens.len() as f32).max(0.25)
        } else {
            1.0
        };
        let rendered = rendered_words.join(" ");
        let receipt = SpeechTranslationReceipt {
            utterance_id: request.utterance_id,
            addressee: request.addressee,
            literal_text: literal_tokens
                .iter()
                .copied()
                .map(|token| codebook.pronounceable_symbol(token))
                .collect::<Vec<_>>()
                .join(" "),
            literal_tokens,
            novel_tokens,
            rendered_text: if uncertain {
                format!("[uncertain] {rendered}")
            } else {
                rendered
            },
            confidence: Confidence::new(confidence_value)?,
            model_identity: self.model_identity.clone(),
            assisted: false,
            uncertain,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    /// Translate natural player English into bounded Creature English tokens
    /// using deterministic phrase/contraction normalization, filler stripping,
    /// and inflectional lemmatization while keeping unknown content words as
    /// dynamic novel tokens (`129..=192`).
    pub fn translate_natural_english(
        &self,
        request: &SpeechTranslationRequest,
    ) -> Result<SpeechTranslationReceipt, ScaffoldContractError> {
        match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let normalized = normalize_creature_english_words(text);
                let normalized_text = if normalized.is_empty() {
                    text.clone()
                } else {
                    normalized.join(" ")
                };
                let normalized_request = SpeechTranslationRequest::try_new(
                    request.utterance_id,
                    request.addressee,
                    SpeechTranslationInput::PlayerText {
                        text: normalized_text,
                    },
                    request.known_bindings.clone(),
                )?;
                self.translate(&normalized_request)
            }
            SpeechTranslationInput::CreatureTokens { .. } => self.translate(request),
        }
    }
}

/// Deterministic natural English -> Creature English canonical lemma normalizer.
/// Strips conversational filler, expands negations/phrases, and lemmatizes
/// inflections & common synonyms into canonical root lemmas while preserving
/// unknown content words verbatim for dynamic novel-token grounding.
pub fn normalize_creature_english_words(text: &str) -> Vec<String> {
    let raw_words = normalized_words(text);
    let mut expanded: Vec<String> = Vec::with_capacity(raw_words.len());
    for word in raw_words {
        match word.as_str() {
            "don't" | "dont" | "doesn't" | "doesnt" | "didn't" | "didnt" | "can't" | "cant"
            | "cannot" | "won't" | "wont" | "wouldn't" | "shouldn't" | "couldn't" | "isn't"
            | "aren't" | "wasn't" | "weren't" | "never" | "nope" | "nah" => {
                expanded.push("no".to_string());
            }
            "i'm" | "im" | "i" | "myself" | "mine" => expanded.push("me".to_string()),
            "you're" | "youre" | "yourself" | "yours" => expanded.push("you".to_string()),
            "we're" | "let's" | "lets" | "us" | "ours" => expanded.push("we".to_string()),
            "they're" | "them" | "theirs" => expanded.push("they".to_string()),
            "what's" | "whats" => expanded.push("what".to_string()),
            "where's" | "wheres" => expanded.push("where".to_string()),
            "who's" | "whos" => expanded.push("who".to_string()),
            "it's" | "its" | "that's" | "there's" => {}
            _ => expanded.push(word),
        }
    }

    // Two-word phrasal verb / directive normalization
    let mut phrased: Vec<String> = Vec::with_capacity(expanded.len());
    let mut idx = 0usize;
    while idx < expanded.len() {
        if idx + 1 < expanded.len() {
            let pair = (expanded[idx].as_str(), expanded[idx + 1].as_str());
            let replacement: Option<&[&str]> = match pair {
                ("pick", "up") | ("picked", "up") | ("picking", "up") => Some(&["get"]),
                ("put", "down") | ("set", "down") | ("let", "go") | ("drop", "it") => {
                    Some(&["drop"])
                }
                ("look", "at") | ("looking", "at") | ("looked", "at") | ("check", "out") => {
                    Some(&["look"])
                }
                ("go", "away")
                | ("back", "off")
                | ("back", "up")
                | ("step", "back")
                | ("run", "away") => Some(&["retreat"]),
                ("stay", "away") | ("keep", "away") => Some(&["no", "approach"]),
                ("watch", "out") | ("look", "out") | ("be", "careful") => Some(&["danger"]),
                ("come", "over") | ("move", "closer") | ("walk", "over") => Some(&["approach"]),
                ("good", "job") | ("well", "done") | ("good", "boy") | ("good", "girl") => {
                    Some(&["good"])
                }
                _ => None,
            };
            if let Some(rep) = replacement {
                for &w in rep {
                    phrased.push(w.to_string());
                }
                idx += 2;
                continue;
            }
        }
        phrased.push(expanded[idx].clone());
        idx += 1;
    }

    let mut out = Vec::with_capacity(phrased.len());
    for word in phrased {
        if is_english_filler(&word) {
            continue;
        }
        let lemma = canonicalize_english_lemma(&word);
        if !lemma.is_empty() && !is_english_filler(&lemma) {
            out.push(lemma);
        }
    }
    if out.is_empty() {
        return normalized_words(text);
    }
    out
}

fn is_english_filler(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "the"
            | "please"
            | "pls"
            | "hey"
            | "hi"
            | "hello"
            | "oh"
            | "um"
            | "uh"
            | "just"
            | "very"
            | "really"
            | "so"
            | "too"
            | "that"
            | "this"
            | "those"
            | "these"
            | "it"
            | "to"
            | "of"
            | "for"
            | "with"
            | "at"
            | "on"
            | "in"
            | "into"
            | "from"
            | "by"
            | "about"
            | "is"
            | "am"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "can"
            | "could"
            | "will"
            | "would"
            | "should"
            | "may"
            | "might"
            | "have"
            | "has"
            | "had"
            | "my"
            | "your"
            | "our"
            | "their"
            | "his"
            | "her"
            | "some"
            | "any"
            | "and"
            | "or"
            | "but"
            | "then"
            | "okay"
            | "ok"
            | "alright"
            | "over"
            | "go"
    )
}

fn canonicalize_english_lemma(word: &str) -> String {
    let direct = match word {
        // Food / edible synonyms & inflections
        "foods" | "snack" | "snacks" | "treat" | "treats" | "dinner" | "lunch" | "breakfast"
        | "yummy" | "yum" | "nibble" | "chomp" | "munch" => Some("food"),
        "berries" => Some("berry"),
        "apples" => Some("apple"),
        "fruits" | "melon" | "melons" | "plum" | "plums" | "pear" | "pears" | "peach"
        | "peaches" | "grape" | "grapes" => Some("fruit"),
        "roots" | "carrot" | "carrots" | "turnip" | "potato" => Some("root"),
        "seeds" | "kernels" | "beans" => Some("seed"),
        "mushrooms" | "fungi" | "fungus" => Some("mushroom"),
        "nuts" | "acorn" | "acorns" => Some("nut"),
        "leaves" | "foliage" => Some("leaf"),
        "herbs" => Some("herb"),
        "grains" | "wheat" | "oats" => Some("grain"),
        "meals" => Some("meal"),
        "plants" | "crop" | "crops" | "bush" | "shrub" | "tree" => Some("plant"),
        "flowers" | "blossom" | "blossoms" => Some("flower"),
        "drinks" | "drinking" | "drank" | "sip" => Some("drink"),
        "eats" | "eating" | "ate" | "eaten" | "bite" | "bites" | "chew" | "chews" | "feed" => {
            Some("eat")
        }
        // Toys / manipulables
        "toys" | "plaything" | "ring" | "rings" => Some("toy"),
        "balls" | "orb" | "sphere" | "wheel" | "wheels" => Some("ball"),
        "rattles" | "shaker" => Some("rattle"),
        "bells" | "chime" => Some("bell"),
        "drums" => Some("drum"),
        "sticks" | "twig" | "branch" => Some("stick"),
        "stones" | "rock" | "rocks" | "pebble" => Some("stone"),
        "blocks" | "cube" | "cubes" | "brick" => Some("block"),
        "lanterns" | "lamp" | "lamps" | "torch" => Some("lantern"),
        "buttons" | "pad" | "switch" => Some("button"),
        "levers" | "handle" => Some("lever"),
        "doors" => Some("door"),
        "gates" => Some("gate"),
        "walls" | "barrier" | "fence" => Some("wall"),
        "obstacles" | "blockage" => Some("obstacle"),
        "nests" => Some("nest"),
        "beds" | "pillow" | "blanket" | "cot" => Some("bed"),
        "boxes" | "crate" => Some("box"),
        "keys" => Some("key"),
        "cups" | "mug" => Some("cup"),
        "bowls" | "dish" => Some("bowl"),
        // Hazards & sensations
        "burning" | "burned" | "burns" | "burnt" | "scorch" => Some("burn"),
        "fiery" | "flame" | "flames" | "blaze" => Some("fire"),
        "boiling" | "heat" | "warmth" => Some("hot"),
        "icy" | "chilly" | "freezing" | "frozen" => Some("cold"),
        "thorns" | "spike" | "spikes" | "spiky" | "prickly" | "briar" => Some("thorn"),
        "toxins" | "toxic" | "venom" => Some("toxin"),
        "poisonous" | "poisons" => Some("poison"),
        "pains" | "painful" | "ouch" | "ow" | "sting" | "stings" | "shock" | "ache" => Some("pain"),
        "hurts" | "hurting" | "wound" | "wounded" | "injured" => Some("hurt"),
        "dangerous" | "hazard" | "hazards" | "unsafe" | "careful" | "beware" => Some("danger"),
        "rotten" | "spoiled" | "yuck" | "yucky" | "nasty" | "bitter" | "gross" => Some("bad"),
        // Action directives
        "grab" | "grabs" | "grabbed" | "grabbing" | "fetch" | "fetched" | "fetching" | "gets"
        | "getting" | "got" | "gotten" | "collect" | "gather" | "pick" | "picks" => Some("get"),
        "takes" | "taking" | "took" | "taken" => Some("take"),
        "drops" | "dropped" | "dropping" | "release" | "released" | "put" => Some("drop"),
        "gives" | "giving" | "gave" | "given" | "toss" | "throw" | "throws" => Some("give"),
        "carries" | "carrying" | "carried" => Some("carry"),
        "holds" | "holding" | "held" => Some("hold"),
        "looks" | "looking" | "looked" | "see" | "sees" | "watch" | "watches" | "watching"
        | "inspect" | "check" | "listen" | "listens" => Some("look"),
        "approaches" | "approaching" | "approached" | "closer" | "walk" | "walks" | "walking"
        | "run" | "runs" | "running" | "move" => Some("approach"),
        "retreats" | "retreating" | "retreated" | "flee" | "escape" | "away" => Some("retreat"),
        "comes" | "coming" | "came" => Some("come"),
        "follows" | "following" | "followed" => Some("follow"),
        "stays" | "staying" | "stayed" | "stand" | "standing" => Some("stay"),
        "waits" | "waiting" | "waited" => Some("wait"),
        "stops" | "stopping" | "stopped" | "halt" | "freeze" => Some("stop"),
        "plays" | "playing" | "played" | "bounce" | "bouncing" | "roll" | "rolling" => Some("play"),
        "rests" | "resting" | "rested" | "nap" | "napping" | "relax" | "sit" | "sitting" => {
            Some("rest")
        }
        "sleeps" | "sleeping" | "slept" => Some("sleep"),
        "touches" | "touching" | "touched" | "poke" | "pokes" | "tap" | "pat" => Some("touch"),
        "pushes" | "pushing" | "pushed" | "shove" => Some("push"),
        "pulls" | "pulling" | "pulled" | "tug" => Some("pull"),
        "opens" | "opening" | "opened" => Some("open"),
        "closes" | "closing" | "closed" | "shut" => Some("close"),
        "brings" | "bringing" | "brought" => Some("bring"),
        "finds" | "finding" | "found" | "search" => Some("find"),
        "shares" | "sharing" | "shared" => Some("share"),
        "helps" | "helping" | "helped" => Some("help"),
        "speaks" | "speaking" | "spoke" | "talk" | "say" => Some("speak"),
        "learns" | "learning" | "learned" => Some("learn"),
        // Drives, emotions, social
        "starving" | "famished" | "peckish" => Some("hungry"),
        "exhausted" | "weary" | "drowsy" => Some("tired"),
        "afraid" | "frightened" | "terrified" => Some("scared"),
        "glad" | "joyful" | "cheerful" => Some("happy"),
        "unhappy" | "upset" => Some("sad"),
        "mad" | "furious" => Some("angry"),
        "creatures" | "critter" | "norn" | "pet" => Some("creature"),
        "friends" | "pal" | "pals" | "buddy" | "buddies" | "mate" => Some("friend"),
        "peers" => Some("peer"),
        "teachers" | "mentor" => Some("teacher"),
        "babies" | "infant" | "little" => Some("baby"),
        "parents" | "mom" | "dad" => Some("parent"),
        "wake" | "waking" => Some("awake"),
        // Polarity / affirmations / spatial
        "yeah" | "yep" | "yup" | "sure" | "true" => Some("yes"),
        "nice" | "great" | "awesome" | "well" => Some("good"),
        "wrong" | "nope" => Some("no"),
        "nearby" | "close" => Some("near"),
        "distant" => Some("far"),
        "ahead" | "front" => Some("forward"),
        "behind" => Some("back"),
        "quickly" | "quick" | "hurry" => Some("fast"),
        "slowly" | "gentle" | "gently" => Some("slow"),
        _ => None,
    };
    if let Some(hit) = direct {
        return hit.to_string();
    }
    // Lightweight English plural stripping ONLY for regular -ies/-s words > 4 chars
    // that are not already canonical words ending in 's' (like "yes", "grass", "less", "glass").
    if word.len() > 4 && word.ends_with("ies") {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.len() > 4
        && word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
    {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

/// Honest, zero-hallucination rendering of a creature's neural SpeechMotorPayload.
/// Renders strictly the creature's emitted tokens (bound English lemma when known,
/// honest phonetic babble symbol otherwise) with minimal SpeechActKind punctuation.
pub fn render_creature_english_payload(
    payload: &SpeechMotorPayload,
    known_bindings: &[SurfaceTokenBinding],
) -> String {
    let codebook = LanguageCodebookV1::canonical();
    let by_token = known_bindings
        .iter()
        .map(|binding| (binding.token, binding.surface.as_str()))
        .collect::<BTreeMap<_, _>>();
    let words = payload
        .tokens
        .iter()
        .copied()
        .map(|token| {
            by_token
                .get(&token)
                .map(|surface| (*surface).to_string())
                .unwrap_or_else(|| codebook.pronounceable_symbol(token))
        })
        .collect::<Vec<_>>();
    let body = words.join(" ");
    match payload.speech_act {
        SpeechActKind::QueryWhat | SpeechActKind::QueryWhy => format!("{body}?"),
        SpeechActKind::Refuse => format!("{body}!"),
        SpeechActKind::ExpressState if payload.confidence.raw() >= 0.75 => format!("{body}!"),
        _ => body,
    }
}

#[cfg(feature = "local-llamacpp")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCppSpeechTranslationConfig {
    pub host: String,
    pub port: u16,
    pub model: String,
    pub timeout_ms: u64,
    pub num_predict: u16,
}

#[cfg(feature = "local-llamacpp")]
impl Default for LlamaCppSpeechTranslationConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: CA27_DEFAULT_LLAMA_CPP_SLM_PORT,
            model: CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS.to_string(),
            timeout_ms: 5_000,
            num_predict: 96,
        }
    }
}

#[cfg(feature = "local-llamacpp")]
impl LlamaCppSpeechTranslationConfig {
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        if validate_local_llamacpp_host(&self.host).is_err()
            || self.port == 0
            || self.model.trim().is_empty()
            || self.model.contains("http")
            || self.timeout_ms == 0
            || self.timeout_ms > 30_000
            || self.num_predict == 0
            || self.num_predict > 256
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
    }
}

#[cfg(feature = "local-llamacpp")]
#[derive(Debug, Clone)]
pub struct LlamaCppSpeechTranslator {
    config: LlamaCppSpeechTranslationConfig,
}

#[cfg(feature = "local-llamacpp")]
impl LlamaCppSpeechTranslator {
    pub fn new(config: LlamaCppSpeechTranslationConfig) -> Result<Self, ScaffoldContractError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn translate(
        &self,
        request: &SpeechTranslationRequest,
    ) -> Result<SpeechTranslationReceipt, String> {
        request
            .validate_contract()
            .map_err(|error| format!("invalid speech translation request: {error:?}"))?;
        let input = match &request.input {
            SpeechTranslationInput::PlayerText { text } => serde_json::json!({
                "kind": "player_text",
                "text": text,
                "known_surfaces": request.known_bindings.iter().map(|binding| binding.surface.as_str()).collect::<Vec<_>>(),
            }),
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let codebook = LanguageCodebookV1::canonical();
                serde_json::json!({
                    "kind": "creature_tokens",
                    "tokens": tokens.iter().map(|token| token.raw()).collect::<Vec<_>>(),
                    "literal_words": tokens.iter().copied().map(|token| codebook.pronounceable_symbol(token)).collect::<Vec<_>>(),
                    "known_bindings": request.known_bindings.iter().map(|binding| serde_json::json!({"token": binding.token.raw(), "surface": binding.surface})).collect::<Vec<_>>(),
                })
            }
        };
        let system = concat!(
            "Translate only within the supplied bounded A-Life codebook. Return one JSON object and no prose. ",
            "For player_text return normalized_words, using only words present in text. ",
            "For creature_tokens return rendered_words with exactly one supplied literal or bound word per token. ",
            "Never return actions, rewards, targets, scores, desirability, entities, or hidden concepts."
        );
        let body = serde_json::json!({
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": input.to_string()}
            ],
            "stream": false,
            "temperature": 0.0,
            "max_tokens": self.config.num_predict,
            "response_format": {"type": "json_object"}
        })
        .to_string();
        let client = LlamaCppServerClient::new(
            self.config.host.clone(),
            self.config.port,
            self.config.timeout_ms,
        )
        .map_err(|error| format!("invalid local speech translator config: {error:?}"))?;
        let response = client.post_json("/v1/chat/completions", &body)?;
        let content = parse_llamacpp_chat_response(&response)?;
        let output = serde_json::from_str::<SlmSpeechTranslationOutput>(&content)
            .map_err(|error| format!("invalid local speech translation JSON: {error}"))?;
        self.receipt_from_output(request, output)
    }

    fn receipt_from_output(
        &self,
        request: &SpeechTranslationRequest,
        output: SlmSpeechTranslationOutput,
    ) -> Result<SpeechTranslationReceipt, String> {
        let unaided = BoundedSpeechTranslator::new(
            "alife-bounded-unaided-v1",
            TranslationAssistance::Disabled,
        )
        .map_err(|error| format!("invalid unaided translator: {error:?}"))?;
        let mut receipt = match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let words = output
                    .normalized_words
                    .ok_or_else(|| "player translation omitted normalized_words".to_string())?;
                if output.rendered_words.is_some()
                    || words.is_empty()
                    || words.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
                {
                    return Err("player translation returned the wrong bounded shape".to_string());
                }
                let source = normalized_words(text).into_iter().collect::<BTreeSet<_>>();
                let normalized = words
                    .into_iter()
                    .map(|word| normalize_model_word(&word))
                    .collect::<Result<Vec<_>, _>>()?;
                if normalized.iter().any(|word| !source.contains(word)) {
                    return Err("local model invented an ungrounded speech concept".to_string());
                }
                let translated_request = SpeechTranslationRequest::try_new(
                    request.utterance_id,
                    request.addressee,
                    SpeechTranslationInput::PlayerText {
                        text: normalized.join(" "),
                    },
                    request.known_bindings.clone(),
                )
                .map_err(|error| format!("invalid normalized speech request: {error:?}"))?;
                unaided
                    .translate(&translated_request)
                    .map_err(|error| format!("bounded translation failed: {error:?}"))?
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let words = output
                    .rendered_words
                    .ok_or_else(|| "creature translation omitted rendered_words".to_string())?;
                if output.normalized_words.is_some() || words.len() != tokens.len() {
                    return Err("creature translation returned the wrong bounded shape".to_string());
                }
                let codebook = LanguageCodebookV1::canonical();
                let normalized = words
                    .into_iter()
                    .map(|word| normalize_model_word(&word))
                    .collect::<Result<Vec<_>, _>>()?;
                for (token, word) in tokens.iter().copied().zip(&normalized) {
                    let literal = codebook.pronounceable_symbol(token).to_lowercase();
                    let allowed = request
                        .known_bindings
                        .iter()
                        .filter(|binding| binding.token == token)
                        .any(|binding| binding.surface.eq_ignore_ascii_case(word));
                    if word != &literal && !allowed {
                        return Err("local model invented creature speech content".to_string());
                    }
                }
                let mut receipt = unaided
                    .translate(request)
                    .map_err(|error| format!("bounded translation failed: {error:?}"))?;
                receipt.rendered_text = normalized.join(" ");
                receipt
            }
        };
        receipt.model_identity = self.config.model.clone();
        receipt.assisted = true;
        receipt
            .validate_contract()
            .map_err(|error| format!("invalid assisted speech receipt: {error:?}"))?;
        Ok(receipt)
    }
}

#[cfg(feature = "local-llamacpp")]
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SlmSpeechTranslationOutput {
    #[serde(default)]
    normalized_words: Option<Vec<String>>,
    #[serde(default)]
    rendered_words: Option<Vec<String>>,
}

#[cfg(feature = "local-llamacpp")]
fn normalize_model_word(word: &str) -> Result<String, String> {
    let normalized = normalized_words(word);
    if normalized.len() != 1 || normalized[0].chars().count() > 48 {
        return Err("local model returned an invalid bounded speech word".to_string());
    }
    Ok(normalized.into_iter().next().expect("one normalized word"))
}

fn normalized_words(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric() && ch != '\'' && ch != '-')
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn allocate_novel_token(
    surface: &str,
    used: &mut BTreeSet<u16>,
) -> Result<LanguageTokenId, ScaffoldContractError> {
    let mut hash = 0x811c_9dc5_u32;
    for byte in surface.as_bytes() {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let start = 129 + (hash % 64) as u16;
    for offset in 0..64_u16 {
        let raw = 129 + ((start - 129 + offset) % 64);
        if used.insert(raw) {
            return LanguageTokenId::new(raw);
        }
    }
    Err(ScaffoldContractError::InvalidPerceptionFrame)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageEvaluationScores {
    pub unaided_trials: u64,
    pub unaided_successes: u64,
    pub assisted_trials: u64,
    pub assisted_successes: u64,
}

#[cfg(all(test, feature = "local-llamacpp"))]
mod tests {
    use super::*;
    use alife_core::{OrganismId, SurfaceTokenBinding, UtteranceId};

    #[test]
    fn assisted_player_translation_cannot_add_an_unspoken_known_word() {
        let request = SpeechTranslationRequest::try_new(
            UtteranceId::new(1).unwrap(),
            Some(OrganismId(7)),
            SpeechTranslationInput::PlayerText {
                text: "come".to_string(),
            },
            vec![
                SurfaceTokenBinding::try_new("come", LanguageTokenId::new(1).unwrap()).unwrap(),
                SurfaceTokenBinding::try_new("eat", LanguageTokenId::new(2).unwrap()).unwrap(),
            ],
        )
        .unwrap();
        let translator =
            LlamaCppSpeechTranslator::new(LlamaCppSpeechTranslationConfig::default()).unwrap();
        let output = SlmSpeechTranslationOutput {
            normalized_words: Some(vec!["come".to_string(), "eat".to_string()]),
            rendered_words: None,
        };

        assert!(translator.receipt_from_output(&request, output).is_err());
    }
}

impl LanguageEvaluationScores {
    pub fn record(&mut self, assisted: bool, success: bool) {
        if assisted {
            self.assisted_trials = self.assisted_trials.saturating_add(1);
            self.assisted_successes = self.assisted_successes.saturating_add(u64::from(success));
        } else {
            self.unaided_trials = self.unaided_trials.saturating_add(1);
            self.unaided_successes = self.unaided_successes.saturating_add(u64::from(success));
        }
    }
}
