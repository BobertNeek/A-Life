use std::collections::BTreeMap;

use alife_core::{
    Confidence, LanguageCodebookV1, LanguageTokenId, NovelLanguageToken, ScaffoldContractError, SpeechActKind,
    SpeechMotorPayload, SpeechTranslationInput, SpeechTranslationReceipt, SpeechTranslationRequest,
    SurfaceTokenBinding, Validate,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "local-llamacpp")]
use crate::{
    local_llamacpp::{validate_llamacpp_base, LlamaCppServerClient},
    local_slm_prior::{
        parse_llamacpp_chat_response, CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS, CA27_DEFAULT_LLAMA_CPP_SLM_PORT,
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
        let codebook = LanguageCodebookV1::canonical();
        let (literal_tokens, novel_tokens, rendered_words, uncertain) = match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let bindings: BTreeMap<&str, LanguageTokenId> =
                    request.known_bindings.iter().map(|b| (b.surface.as_str(), b.token)).collect();
                let mut used_mask = 0_u64;
                for b in &request.known_bindings {
                    let r = b.token.raw();
                    if (129..=192).contains(&r) {
                        used_mask |= 1_u64 << (r - 129);
                    }
                }
                let mut novel_assignments = BTreeMap::<String, LanguageTokenId>::new();
                let mut literal_tokens = Vec::new();
                let mut novel_tokens = Vec::new();
                for word in normalized_words(text).into_iter().take(usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)) {
                    let token = if let Some(&t) = bindings.get(word.as_str()) {
                        t
                    } else if let Some(&t) = novel_assignments.get(&word) {
                        t
                    } else {
                        let t = allocate_novel_token(&word, &mut used_mask)?;
                        novel_assignments.insert(word.clone(), t);
                        novel_tokens.push(NovelLanguageToken { token: t, surface: word });
                        t
                    };
                    literal_tokens.push(token);
                }
                if literal_tokens.is_empty() {
                    return Err(ScaffoldContractError::InvalidPerceptionFrame);
                }
                let rendered: Vec<_> = literal_tokens.iter().map(|&t| codebook.pronounceable_symbol(t)).collect();
                let uncertain = !novel_tokens.is_empty();
                (literal_tokens, novel_tokens, rendered, uncertain)
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let by_token: BTreeMap<LanguageTokenId, &str> =
                    request.known_bindings.iter().map(|b| (b.token, b.surface.as_str())).collect();
                let mut uncertain = false;
                let rendered: Vec<_> = tokens
                    .iter()
                    .map(|&t| {
                        by_token.get(&t).map_or_else(
                            || {
                                uncertain = true;
                                codebook.pronounceable_symbol(t)
                            },
                            |&s| s.to_string(),
                        )
                    })
                    .collect();
                (tokens.clone(), Vec::new(), rendered, uncertain)
            }
        };

        let known_count =
            literal_tokens.iter().filter(|t| request.known_bindings.iter().any(|b| b.token == **t)).count();
        let conf = if uncertain { (known_count as f32 / literal_tokens.len() as f32).max(0.25) } else { 1.0 };
        let rendered = rendered_words.join(" ");
        let literal_text =
            literal_tokens.iter().map(|&t| codebook.pronounceable_symbol(t)).collect::<Vec<_>>().join(" ");
        let receipt = SpeechTranslationReceipt {
            utterance_id: request.utterance_id,
            addressee: request.addressee,
            literal_text,
            literal_tokens,
            novel_tokens,
            rendered_text: if uncertain { format!("[uncertain] {rendered}") } else { rendered },
            confidence: Confidence::new(conf)?,
            model_identity: self.model_identity.clone(),
            assisted: false,
            uncertain,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    pub fn translate_natural_english(
        &self,
        request: &SpeechTranslationRequest,
    ) -> Result<SpeechTranslationReceipt, ScaffoldContractError> {
        match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let normalized = normalize_creature_english_words(text);
                let text = if normalized.is_empty() { text.clone() } else { normalized.join(" ") };
                let req = SpeechTranslationRequest::try_new(
                    request.utterance_id,
                    request.addressee,
                    SpeechTranslationInput::PlayerText { text },
                    request.known_bindings.clone(),
                )?;
                self.translate(&req)
            }
            SpeechTranslationInput::CreatureTokens { .. } => self.translate(request),
        }
    }
}

pub fn normalize_creature_english_words(text: &str) -> Vec<String> {
    let raw_words = normalized_words(text);
    let mut expanded = Vec::with_capacity(raw_words.len());
    for word in raw_words {
        match word.as_str() {
            "don't" | "dont" | "doesn't" | "doesnt" | "didn't" | "didnt" | "can't" | "cant" | "cannot" | "won't"
            | "wont" | "wouldn't" | "shouldn't" | "couldn't" | "isn't" | "aren't" | "wasn't" | "weren't" | "never"
            | "nope" | "nah" => expanded.push("no".to_string()),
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
    let mut out = Vec::with_capacity(expanded.len());
    let mut idx = 0;
    while idx < expanded.len() {
        let rep: Option<&[&str]> = if idx + 1 < expanded.len() {
            match (expanded[idx].as_str(), expanded[idx + 1].as_str()) {
                ("pick" | "picked" | "picking", "up") => Some(&["get"]),
                ("put" | "set", "down") | ("let", "go") | ("drop", "it") => Some(&["drop"]),
                ("look" | "looking" | "looked", "at") | ("check", "out") => Some(&["look"]),
                ("go" | "run", "away") | ("back", "off" | "up") | ("step", "back") => Some(&["retreat"]),
                ("stay" | "keep", "away") => Some(&["no", "approach"]),
                ("watch" | "look", "out") | ("be", "careful") => Some(&["danger"]),
                ("come" | "walk", "over") | ("move", "closer") => Some(&["approach"]),
                ("good", "job" | "boy" | "girl") | ("well", "done") => Some(&["good"]),
                _ => None,
            }
        } else {
            None
        };
        if let Some(words) = rep {
            for &w in words {
                if !is_english_filler(w) {
                    let lemma = canonicalize_english_lemma(w);
                    if !lemma.is_empty() && !is_english_filler(&lemma) {
                        out.push(lemma);
                    }
                }
            }
            idx += 2;
        } else {
            let w = &expanded[idx];
            if !is_english_filler(w) {
                let lemma = canonicalize_english_lemma(w);
                if !lemma.is_empty() && !is_english_filler(&lemma) {
                    out.push(lemma);
                }
            }
            idx += 1;
        }
    }
    if out.is_empty() {
        normalized_words(text)
    } else {
        out
    }
}

fn is_english_filler(w: &str) -> bool {
    matches!(
        w,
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

fn canonicalize_english_lemma(w: &str) -> String {
    let direct = match w {
        "foods" | "snack" | "snacks" | "treat" | "treats" | "dinner" | "lunch" | "breakfast" | "yummy" | "yum"
        | "nibble" | "chomp" | "munch" => Some("food"),
        "berries" => Some("berry"),
        "apples" => Some("apple"),
        "fruits" | "melon" | "melons" | "plum" | "plums" | "pear" | "pears" | "peach" | "peaches" | "grape"
        | "grapes" => Some("fruit"),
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
        "eats" | "eating" | "ate" | "eaten" | "bite" | "bites" | "chew" | "chews" | "feed" => Some("eat"),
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
        "grab" | "grabs" | "grabbed" | "grabbing" | "fetch" | "fetched" | "fetching" | "gets" | "getting" | "got"
        | "gotten" | "collect" | "gather" | "pick" | "picks" => Some("get"),
        "takes" | "taking" | "took" | "taken" => Some("take"),
        "drops" | "dropped" | "dropping" | "release" | "released" | "put" => Some("drop"),
        "gives" | "giving" | "gave" | "given" | "toss" | "throw" | "throws" => Some("give"),
        "carries" | "carrying" | "carried" => Some("carry"),
        "holds" | "holding" | "held" => Some("hold"),
        "looks" | "looking" | "looked" | "see" | "sees" | "watch" | "watches" | "watching" | "inspect" | "check"
        | "listen" | "listens" => Some("look"),
        "approaches" | "approaching" | "approached" | "closer" | "walk" | "walks" | "walking" | "run" | "runs"
        | "running" | "move" => Some("approach"),
        "retreats" | "retreating" | "retreated" | "flee" | "escape" | "away" => Some("retreat"),
        "comes" | "coming" | "came" => Some("come"),
        "follows" | "following" | "followed" => Some("follow"),
        "stays" | "staying" | "stayed" | "stand" | "standing" => Some("stay"),
        "waits" | "waiting" | "waited" => Some("wait"),
        "stops" | "stopping" | "stopped" | "halt" | "freeze" => Some("stop"),
        "plays" | "playing" | "played" | "bounce" | "bouncing" | "roll" | "rolling" => Some("play"),
        "rests" | "resting" | "rested" | "nap" | "napping" | "relax" | "sit" | "sitting" => Some("rest"),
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
    if w.len() > 4 && w.ends_with("ies") {
        return format!("{}y", &w[..w.len() - 3]);
    }
    if w.len() > 4 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

pub fn render_creature_english_payload(payload: &SpeechMotorPayload, known_bindings: &[SurfaceTokenBinding]) -> String {
    let codebook = LanguageCodebookV1::canonical();
    let by_token: BTreeMap<LanguageTokenId, &str> =
        known_bindings.iter().map(|b| (b.token, b.surface.as_str())).collect();
    let body = payload
        .tokens
        .iter()
        .map(|&t| by_token.get(&t).map(|&s| s.to_string()).unwrap_or_else(|| codebook.pronounceable_symbol(t)))
        .collect::<Vec<_>>()
        .join(" ");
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
        validate_llamacpp_base(&self.host, self.port, &self.model, self.timeout_ms, 30_000, self.num_predict, 256)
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

    pub fn translate(&self, request: &SpeechTranslationRequest) -> Result<SpeechTranslationReceipt, String> {
        request.validate_contract().map_err(|e| format!("invalid speech translation request: {e:?}"))?;
        let input = match &request.input {
            SpeechTranslationInput::PlayerText { text } => serde_json::json!({
                "kind": "player_text", "text": text,
                "known_surfaces": request.known_bindings.iter().map(|b| b.surface.as_str()).collect::<Vec<_>>(),
            }),
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let cb = LanguageCodebookV1::canonical();
                serde_json::json!({
                    "kind": "creature_tokens",
                    "tokens": tokens.iter().map(|t| t.raw()).collect::<Vec<_>>(),
                    "literal_words": tokens.iter().map(|&t| cb.pronounceable_symbol(t)).collect::<Vec<_>>(),
                    "known_bindings": request.known_bindings.iter().map(|b| serde_json::json!({"token": b.token.raw(), "surface": b.surface})).collect::<Vec<_>>(),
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
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": input.to_string()}],
            "stream": false, "temperature": 0.0, "max_tokens": self.config.num_predict,
            "response_format": {"type": "json_object"}
        })
        .to_string();
        let client = LlamaCppServerClient::new(self.config.host.clone(), self.config.port, self.config.timeout_ms)
            .map_err(|e| format!("invalid local speech translator config: {e:?}"))?;
        let content = parse_llamacpp_chat_response(&client.post_json("/v1/chat/completions", &body)?)?;
        let output: SlmSpeechTranslationOutput =
            serde_json::from_str(&content).map_err(|e| format!("invalid local speech translation JSON: {e}"))?;
        self.receipt_from_output(request, output)
    }

    fn receipt_from_output(
        &self,
        request: &SpeechTranslationRequest,
        output: SlmSpeechTranslationOutput,
    ) -> Result<SpeechTranslationReceipt, String> {
        let unaided = BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)
            .map_err(|e| format!("invalid unaided translator: {e:?}"))?;
        let mut receipt = match &request.input {
            SpeechTranslationInput::PlayerText { text } => {
                let words = output.normalized_words.ok_or("player translation omitted normalized_words")?;
                if output.rendered_words.is_some()
                    || words.is_empty()
                    || words.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
                {
                    return Err("player translation returned the wrong bounded shape".into());
                }
                let source: std::collections::BTreeSet<_> = normalized_words(text).into_iter().collect();
                let norm: Vec<_> = words.into_iter().map(|w| normalize_model_word(&w)).collect::<Result<_, _>>()?;
                if norm.iter().any(|w| !source.contains(w)) {
                    return Err("local model invented an ungrounded speech concept".into());
                }
                let req = SpeechTranslationRequest::try_new(
                    request.utterance_id,
                    request.addressee,
                    SpeechTranslationInput::PlayerText { text: norm.join(" ") },
                    request.known_bindings.clone(),
                )
                .map_err(|e| format!("invalid normalized speech request: {e:?}"))?;
                unaided.translate(&req).map_err(|e| format!("bounded translation failed: {e:?}"))?
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                let words = output.rendered_words.ok_or("creature translation omitted rendered_words")?;
                if output.normalized_words.is_some() || words.len() != tokens.len() {
                    return Err("creature translation returned the wrong bounded shape".into());
                }
                let cb = LanguageCodebookV1::canonical();
                let norm: Vec<_> = words.into_iter().map(|w| normalize_model_word(&w)).collect::<Result<_, _>>()?;
                for (&token, word) in tokens.iter().zip(&norm) {
                    let literal = cb.pronounceable_symbol(token).to_lowercase();
                    let allowed =
                        request.known_bindings.iter().any(|b| b.token == token && b.surface.eq_ignore_ascii_case(word));
                    if word != &literal && !allowed {
                        return Err("local model invented creature speech content".into());
                    }
                }
                let mut receipt =
                    unaided.translate(request).map_err(|e| format!("bounded translation failed: {e:?}"))?;
                receipt.rendered_text = norm.join(" ");
                receipt
            }
        };
        receipt.model_identity = self.config.model.clone();
        receipt.assisted = true;
        receipt.validate_contract().map_err(|e| format!("invalid assisted speech receipt: {e:?}"))?;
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
    let norm = normalized_words(word);
    if norm.len() != 1 || norm[0].chars().count() > 48 {
        return Err("local model returned an invalid bounded speech word".into());
    }
    Ok(norm.into_iter().next().expect("one normalized word"))
}

fn normalized_words(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric() && ch != '\'' && ch != '-')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn allocate_novel_token(surface: &str, used_mask: &mut u64) -> Result<LanguageTokenId, ScaffoldContractError> {
    let mut hash = 0x811c_9dc5_u32;
    for &b in surface.as_bytes() {
        hash = (hash ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    let start = (hash % 64) as u16;
    for offset in 0..64_u16 {
        let slot = (start + offset) % 64;
        let bit = 1_u64 << slot;
        if *used_mask & bit == 0 {
            *used_mask |= bit;
            return LanguageTokenId::new(129 + slot);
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

#[cfg(all(test, feature = "local-llamacpp"))]
mod tests {
    use super::*;
    use alife_core::{OrganismId, SurfaceTokenBinding, UtteranceId};

    #[test]
    fn assisted_player_translation_cannot_add_an_unspoken_known_word() {
        let request = SpeechTranslationRequest::try_new(
            UtteranceId::new(1).unwrap(),
            Some(OrganismId(7)),
            SpeechTranslationInput::PlayerText { text: "come".to_string() },
            vec![
                SurfaceTokenBinding::try_new("come", LanguageTokenId::new(1).unwrap()).unwrap(),
                SurfaceTokenBinding::try_new("eat", LanguageTokenId::new(2).unwrap()).unwrap(),
            ],
        )
        .unwrap();
        let translator = LlamaCppSpeechTranslator::new(LlamaCppSpeechTranslationConfig::default()).unwrap();
        let output = SlmSpeechTranslationOutput {
            normalized_words: Some(vec!["come".to_string(), "eat".to_string()]),
            rendered_words: None,
        };
        assert!(translator.receipt_from_output(&request, output).is_err());
    }
}
