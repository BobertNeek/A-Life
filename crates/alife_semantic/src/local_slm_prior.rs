//! Private perception and context hints from a local llama.cpp SLM.
//! Validated responses supply associations rather than actions or weight updates.

use std::{
    collections::{BTreeSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError},
        Arc,
    },
    thread,
    time::Duration,
};

use alife_core::ScaffoldContractError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::local_llamacpp::{
    llamacpp_response_body, validate_llamacpp_base, LlamaCppServerClient, CA26_DEFAULT_LLAMA_CPP_HOST,
};

pub const CA27_SLM_PRIOR_OUTPUT_SCHEMA: &str = "alife.ca27.local_slm_prior_output.v1";
pub const CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION: u16 = 1;
pub const CA27_LOCAL_SLM_PRIOR_ID: &str = "qwen3-4b-local-slm-prior";
pub const CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS: &str = "alife-qwen3-4b-prior";
pub const CA27_DEFAULT_LLAMA_CPP_SLM_PORT: u16 = 18_081;
pub const CA27_MAX_PROMPT_CHARS: usize = 768;
pub const CA27_MAX_CONTEXT_SUMMARY_CHARS: usize = 160;
pub const CA27_MAX_SALIENCE_LABELS: usize = 4;
pub const CA27_MAX_LEXICON_ASSOCIATIONS: usize = 6;
pub const CA27_MAX_PERCEPTION_TAGS: usize = 6;
pub const CA27_MAX_QUEUE_DEPTH: usize = 4;
pub const CA27_UNUSABLE_HINT_FEEDBACK_VERSION: &str = "unusable-hint-reconsideration-v1";
pub const CA27_UNUSABLE_HINT_FEEDBACK: &str = concat!(
    " Feedback: the previous reply was schema-valid but supplied no usable receiver-vocabulary association for this rich-information lesson. ",
    "Reconsider only associations supported by this same context or the heard words. ",
    "Use positive salience only for a meaningful association; if none applies, keep zero salience. ",
    "Do not invent observations, prescribe actions, or change the context."
);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCppSlmPriorConfig {
    pub host: String,
    pub port: u16,
    pub model: String,
    pub timeout_ms: u64,
    pub max_prompt_chars: usize,
    pub max_queue_depth: usize,
    pub num_predict: u16,
    pub association_vocabulary: Vec<String>,
}

impl Default for LlamaCppSlmPriorConfig {
    fn default() -> Self {
        Self {
            host: CA26_DEFAULT_LLAMA_CPP_HOST.to_string(),
            port: CA27_DEFAULT_LLAMA_CPP_SLM_PORT,
            model: CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS.to_string(),
            timeout_ms: 180_000,
            max_prompt_chars: CA27_MAX_PROMPT_CHARS,
            max_queue_depth: CA27_MAX_QUEUE_DEPTH,
            num_predict: 192,
            association_vocabulary: Vec::new(),
        }
    }
}

impl LlamaCppSlmPriorConfig {
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        validate_llamacpp_base(&self.host, self.port, &self.model, self.timeout_ms, 240_000, self.num_predict, 512)?;
        if self.max_prompt_chars == 0
            || self.max_prompt_chars > CA27_MAX_PROMPT_CHARS
            || self.max_queue_depth == 0
            || self.max_queue_depth > CA27_MAX_QUEUE_DEPTH
            || self.association_vocabulary.len() > 256
            || self.association_vocabulary.iter().any(|w| !is_bounded_label(w, 24))
            || self.association_vocabulary.iter().collect::<BTreeSet<_>>().len() != self.association_vocabulary.len()
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
    }
}

pub(crate) fn validate_prompt_str(prompt: &str, max_prompt_chars: usize) -> Result<(), ScaffoldContractError> {
    let chars = prompt.chars().count();
    if chars == 0 || chars > max_prompt_chars || contains_forbidden_runtime_text(prompt) {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    Ok(())
}

pub(crate) fn bounded_prior_json_schema(vocab: &[String]) -> Value {
    let label = json!({"type":"string","minLength":1,"maxLength":24});
    let token = if vocab.is_empty() { label.clone() } else { json!({"type":"string","enum":vocab}) };
    json!({
        "type":"object", "additionalProperties":false,
        "required":["salience_labels","context_summary","lexicon_associations","perception_tags"],
        "properties":{
            "salience_labels":{"type":"array","minItems":1,"maxItems":3,"items":label},
            "context_summary":{"type":"string","minLength":1,"maxLength":96},
            "lexicon_associations":{"type":"array","minItems":1,"maxItems":3,"items":{
                "type":"object","additionalProperties":false,"required":["token","salience"],
                "properties":{"token":token,"salience":{"type":"number","minimum":0,"maximum":1}}
            }},
            "perception_tags":{"type":"array","minItems":1,"maxItems":4,"items":label}
        }
    })
}

pub(crate) fn check_association_vocabulary(vocab: &[String], output: &LocalSlmPriorOutput) -> Result<(), String> {
    if !vocab.is_empty() && output.lexicon_associations.iter().any(|a| !vocab.contains(&a.token)) {
        return Err("association outside receiver vocabulary".into());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalSlmPriorRequest {
    pub request_id: u64,
    pub prompt: String,
}

impl LocalSlmPriorRequest {
    pub fn validate(&self, max_prompt_chars: usize) -> Result<(), ScaffoldContractError> {
        if self.request_id == 0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        validate_prompt_str(&self.prompt, max_prompt_chars)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlmLexiconAssociation {
    pub token: String,
    pub salience: f32,
}

impl SlmLexiconAssociation {
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        if !is_bounded_label(&self.token, 32) || !self.salience.is_finite() || !(0.0..=1.0).contains(&self.salience) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalSlmPriorOutput {
    pub schema: String,
    pub schema_version: u16,
    pub model: String,
    pub salience_labels: Vec<String>,
    pub context_summary: String,
    pub lexicon_associations: Vec<SlmLexiconAssociation>,
    pub perception_tags: Vec<String>,
    pub can_issue_actions: bool,
    pub can_rewrite_weights: bool,
    pub can_bypass_arbitration: bool,
    pub hidden_vector_injection: bool,
    pub bounded_context_only: bool,
}

impl LocalSlmPriorOutput {
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        if self.schema != CA27_SLM_PRIOR_OUTPUT_SCHEMA
            || self.schema_version != CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION
            || self.model.trim().is_empty()
            || self.salience_labels.is_empty()
            || self.salience_labels.len() > CA27_MAX_SALIENCE_LABELS
            || !is_bounded_label(&self.context_summary, CA27_MAX_CONTEXT_SUMMARY_CHARS)
            || self.lexicon_associations.is_empty()
            || self.lexicon_associations.len() > CA27_MAX_LEXICON_ASSOCIATIONS
            || self.perception_tags.is_empty()
            || self.perception_tags.len() > CA27_MAX_PERCEPTION_TAGS
            || self.can_issue_actions
            || self.can_rewrite_weights
            || self.can_bypass_arbitration
            || self.hidden_vector_injection
            || !self.bounded_context_only
            || contains_forbidden_runtime_text(&self.context_summary)
            || self
                .salience_labels
                .iter()
                .chain(&self.perception_tags)
                .any(|v| !is_bounded_label(v, 32) || contains_forbidden_runtime_text(v))
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        for a in &self.lexicon_associations {
            a.validate()?;
            if contains_forbidden_runtime_text(&a.token) {
                return Err(ScaffoldContractError::ScalarOutOfRange);
            }
        }
        Ok(())
    }

    pub fn signature_line(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}:{}:{}:{}",
            self.schema_version,
            self.model,
            self.salience_labels.len(),
            self.lexicon_associations.len(),
            self.perception_tags.len(),
            self.can_issue_actions,
            self.can_rewrite_weights,
            self.hidden_vector_injection
        )
    }
}

#[derive(Debug, Clone)]
pub struct LocalSlmPriorQueue {
    config: LlamaCppSlmPriorConfig,
    pending: VecDeque<LocalSlmPriorRequest>,
}

#[derive(Debug)]
enum LocalSlmPriorWork {
    Generate(LocalSlmPriorRequest, mpsc::Sender<Result<LocalSlmPriorOutput, String>>, bool),
}

pub trait BoundedSlmPriorProvider: Send + 'static {
    fn generate_prior(
        &self,
        bounded_context: &str,
        unusable_hint_feedback: bool,
    ) -> Result<LocalSlmPriorOutput, String>;
}

#[derive(Debug)]
pub struct LocalSlmPriorAsyncQueue {
    config: LlamaCppSlmPriorConfig,
    sender: SyncSender<LocalSlmPriorWork>,
    alive: Arc<AtomicBool>,
}

impl LocalSlmPriorAsyncQueue {
    pub fn new(config: LlamaCppSlmPriorConfig) -> Result<Self, ScaffoldContractError> {
        let provider = LlamaCppSlmPriorProvider::new(config.clone())?;
        Self::with_provider(config, Box::new(provider))
    }

    pub fn with_provider(
        config: LlamaCppSlmPriorConfig,
        provider: Box<dyn BoundedSlmPriorProvider>,
    ) -> Result<Self, ScaffoldContractError> {
        config.validate()?;
        let max_prompt_chars = config.max_prompt_chars;
        let (sender, receiver) = mpsc::sync_channel(config.max_queue_depth);
        let alive = Arc::new(AtomicBool::new(true));
        let worker_alive = alive.clone();
        thread::Builder::new()
            .name("alife-bounded-semantic-prior".into())
            .spawn(move || {
                while let Ok(LocalSlmPriorWork::Generate(req, reply, feedback)) = receiver.recv() {
                    if !worker_alive.load(Ordering::Acquire) {
                        break;
                    }
                    let res = req
                        .validate(max_prompt_chars)
                        .map_err(|e| format!("CA27 queued request invalid: {e:?}"))
                        .and_then(|_| provider.generate_prior(&req.prompt, feedback));
                    let _ = reply.send(res);
                }
            })
            .map_err(|_| ScaffoldContractError::MissingPhaseData)?;
        Ok(Self { config, sender, alive })
    }

    pub fn capacity(&self) -> usize {
        self.config.max_queue_depth
    }
    pub fn timeout_ms(&self) -> u64 {
        self.config.timeout_ms
    }

    pub fn submit(
        &self,
        request: LocalSlmPriorRequest,
    ) -> Result<Receiver<Result<LocalSlmPriorOutput, String>>, ScaffoldContractError> {
        self.submit_inner(request, false)
    }

    pub fn submit_unusable_hint_retry(
        &self,
        request: LocalSlmPriorRequest,
    ) -> Result<Receiver<Result<LocalSlmPriorOutput, String>>, ScaffoldContractError> {
        self.submit_inner(request, true)
    }

    fn submit_inner(
        &self,
        request: LocalSlmPriorRequest,
        feedback: bool,
    ) -> Result<Receiver<Result<LocalSlmPriorOutput, String>>, ScaffoldContractError> {
        request.validate(self.config.max_prompt_chars)?;
        let (tx, rx) = mpsc::channel();
        match self.sender.try_send(LocalSlmPriorWork::Generate(request, tx, feedback)) {
            Ok(()) => Ok(rx),
            Err(TrySendError::Full(_)) => Err(ScaffoldContractError::ScalarOutOfRange),
            Err(TrySendError::Disconnected(_)) => Err(ScaffoldContractError::MissingPhaseData),
        }
    }

    pub fn wait_for(
        &self,
        receiver: Receiver<Result<LocalSlmPriorOutput, String>>,
    ) -> Result<LocalSlmPriorOutput, String> {
        match receiver.recv_timeout(Duration::from_millis(self.config.timeout_ms)) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => {
                Err(format!("USER_ACTION_REQUIRED: local SLM prior timed out after {} ms", self.config.timeout_ms))
            }
            Err(RecvTimeoutError::Disconnected) => {
                Err("USER_ACTION_REQUIRED: local SLM prior worker disconnected".to_string())
            }
        }
    }
}

impl Drop for LocalSlmPriorAsyncQueue {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
    }
}

impl LocalSlmPriorQueue {
    pub fn new(config: LlamaCppSlmPriorConfig) -> Result<Self, ScaffoldContractError> {
        config.validate()?;
        Ok(Self { config, pending: VecDeque::new() })
    }
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
    pub fn enqueue(&mut self, request: LocalSlmPriorRequest) -> Result<(), ScaffoldContractError> {
        request.validate(self.config.max_prompt_chars)?;
        if self.pending.len() >= self.config.max_queue_depth {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.pending.push_back(request);
        Ok(())
    }
    pub fn process_next(&mut self, provider: &LlamaCppSlmPriorProvider) -> Result<Option<LocalSlmPriorOutput>, String> {
        let Some(req) = self.pending.pop_front() else { return Ok(None) };
        req.validate(self.config.max_prompt_chars).map_err(|e| format!("CA27 queued request invalid: {e:?}"))?;
        provider.generate_prior(&req.prompt).map(Some)
    }
}

#[derive(Debug, Clone)]
pub struct LlamaCppSlmPriorProvider {
    pub config: LlamaCppSlmPriorConfig,
}

impl BoundedSlmPriorProvider for LlamaCppSlmPriorProvider {
    fn generate_prior(
        &self,
        bounded_context: &str,
        unusable_hint_feedback: bool,
    ) -> Result<LocalSlmPriorOutput, String> {
        self.generate_prior_inner(bounded_context, unusable_hint_feedback)
    }
}

impl LlamaCppSlmPriorProvider {
    pub fn new(config: LlamaCppSlmPriorConfig) -> Result<Self, ScaffoldContractError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn generate_prior(&self, bounded_context: &str) -> Result<LocalSlmPriorOutput, String> {
        self.generate_prior_inner(bounded_context, false)
    }

    fn generate_prior_inner(&self, bounded_context: &str, feedback: bool) -> Result<LocalSlmPriorOutput, String> {
        self.config.validate().map_err(|e| format!("invalid CA27 local SLM prior config: {e:?}"))?;
        validate_prompt_str(bounded_context, self.config.max_prompt_chars)
            .map_err(|e| format!("invalid CA27 SLM context: {e:?}"))?;
        let system_prompt = concat!(
            "You are a private A-Life subconscious semantic prior. Return exactly one compact JSON object and no prose. ",
            "Do not include thinking text, markdown fences, commands, motor plans, weight changes, vectors, Bevy entities, or arbitration text. ",
            "Allowed keys only: salience_labels, context_summary, lexicon_associations, perception_tags. ",
            "Base salience labels, summary, and perception tags on the supplied context. Do not invent sensed objects or treat absent objects as present."
        );
        let mut user_prompt = format!(
            concat!(
                "salience_labels: array of 1-3 relevant labels. ",
                "context_summary: summarize in at most 12 words and 96 characters; do not copy numbers or the full input. ",
                "lexicon_associations: array of 1-3 objects with token and numeric salience from 0 to 1. ",
                "perception_tags: array of 1-4 supported labels. Use short lowercase labels. ",
                "Word associations may be general knowledge; perception must describe only the supplied context. Context: {}"
            ),
            bounded_context
        );
        if !self.config.association_vocabulary.is_empty() {
            user_prompt.push_str(&format!(
                " Receiver association vocabulary: {}. Associate the heard words using these codes; general associations may include a heard word itself. These are hints, not commands.",
                self.config.association_vocabulary.join(", ")
            ));
        }
        if feedback {
            user_prompt.push_str(CA27_UNUSABLE_HINT_FEEDBACK);
        }
        let body = json!({
            "model": self.config.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "stream": false, "temperature": 0.0, "max_tokens": self.config.num_predict,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "bounded_semantic_prior", "strict": true, "schema": bounded_prior_json_schema(&self.config.association_vocabulary)
            }}
        }).to_string();
        let client = LlamaCppServerClient::new(self.config.host.clone(), self.config.port, self.config.timeout_ms)
            .map_err(|e| format!("invalid local llama.cpp client config: {e:?}"))?;
        let raw = parse_llamacpp_chat_response(&client.post_json("/v1/chat/completions", &body)?)?;
        let output = parse_slm_prior_json(&self.config.model, &raw)?;
        check_association_vocabulary(&self.config.association_vocabulary, &output)?;
        Ok(output)
    }
}

#[derive(Debug, Deserialize)]
struct LlamaCppChatResponse {
    choices: Vec<LlamaCppChatChoice>,
}
#[derive(Debug, Deserialize)]
struct LlamaCppChatChoice {
    message: LlamaCppChatMessage,
}
#[derive(Debug, Deserialize)]
struct LlamaCppChatMessage {
    content: String,
}

pub(crate) fn parse_llamacpp_chat_response(response: &str) -> Result<String, String> {
    let body = llamacpp_response_body(
        response,
        "local llama.cpp generation response missing HTTP body",
        "USER_ACTION_REQUIRED: local llama.cpp SLM prior request failed",
    )?;
    let resp: LlamaCppChatResponse = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let content = resp
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .ok_or_else(|| "local llama.cpp returned no chat choices".to_string())?;
    let trimmed = content.trim();
    let start =
        trimmed.find('{').ok_or_else(|| "local llama.cpp SLM output did not contain a JSON object".to_string())?;
    let end = trimmed.rfind('}').ok_or_else(|| "local llama.cpp SLM output JSON object was incomplete".to_string())?;
    if end < start {
        return Err("local llama.cpp SLM output JSON bounds are invalid".to_string());
    }
    let json_text = &trimmed[start..=end];
    if json_text.trim().is_empty() {
        return Err("local llama.cpp returned empty CA27 SLM output".to_string());
    }
    Ok(json_text.to_string())
}

pub fn parse_slm_prior_json(model: &str, json: &str) -> Result<LocalSlmPriorOutput, String> {
    if json.chars().count() > 2_048 || contains_forbidden_runtime_text(json) {
        return Err("CA27 SLM output contains forbidden runtime authority text".to_string());
    }
    let value: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let obj = value.as_object().ok_or_else(|| "CA27 SLM output must be a JSON object".to_string())?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "salience_labels" | "context_summary" | "lexicon_associations" | "perception_tags") {
            return Err(format!("CA27 SLM output contains forbidden key: {key}"));
        }
    }
    let salience_labels = bounded_string_array(
        obj.get("salience_labels").ok_or("missing salience_labels")?,
        CA27_MAX_SALIENCE_LABELS,
        32,
    )?;
    let context_summary =
        obj.get("context_summary").and_then(Value::as_str).ok_or("missing context_summary")?.trim().to_string();
    let perception_tags = bounded_string_array(
        obj.get("perception_tags").ok_or("missing perception_tags")?,
        CA27_MAX_PERCEPTION_TAGS,
        32,
    )?;
    let lexicon_associations =
        parse_lexicon_associations(obj.get("lexicon_associations").ok_or("missing lexicon_associations")?)?;
    let output = LocalSlmPriorOutput {
        schema: CA27_SLM_PRIOR_OUTPUT_SCHEMA.to_string(),
        schema_version: CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION,
        model: model.to_string(),
        salience_labels,
        context_summary,
        lexicon_associations,
        perception_tags,
        can_issue_actions: false,
        can_rewrite_weights: false,
        can_bypass_arbitration: false,
        hidden_vector_injection: false,
        bounded_context_only: true,
    };
    output.validate().map_err(|e| format!("CA27 SLM prior output failed validation: {e:?}"))?;
    Ok(output)
}

fn parse_lexicon_associations(value: &Value) -> Result<Vec<SlmLexiconAssociation>, String> {
    let associations = if let Some(obj) = value.as_object() {
        obj.iter()
            .map(|(k, v)| SlmLexiconAssociation {
                token: k.trim().to_string(),
                salience: v.as_f64().unwrap_or(f64::NAN) as f32,
            })
            .collect::<Vec<_>>()
    } else if let Some(arr) = value.as_array() {
        arr.iter()
            .map(|item| {
                let item = item.as_object().ok_or("lexicon association must be an object")?;
                Ok(SlmLexiconAssociation {
                    token: item.get("token").and_then(Value::as_str).unwrap_or_default().trim().to_string(),
                    salience: item.get("salience").and_then(Value::as_f64).unwrap_or(f64::NAN) as f32,
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    } else {
        return Err("lexicon_associations must be an object or array".to_string());
    };
    if associations.is_empty() || associations.len() > CA27_MAX_LEXICON_ASSOCIATIONS {
        return Err("lexicon association count is out of range".to_string());
    }
    for a in &associations {
        a.validate().map_err(|e| format!("invalid lexicon association: {e:?}"))?;
    }
    Ok(associations)
}

fn bounded_string_array(value: &Value, max_len: usize, max_chars: usize) -> Result<Vec<String>, String> {
    let arr = value.as_array().ok_or("expected bounded string array")?;
    if arr.is_empty() || arr.len() > max_len {
        return Err("bounded string array length is out of range".to_string());
    }
    arr.iter()
        .map(|item| {
            let text = item.as_str().ok_or("bounded array item must be a string")?.trim().to_string();
            if !is_bounded_label(&text, max_chars) || contains_forbidden_runtime_text(&text) {
                return Err("bounded string is empty, too long, or forbidden".to_string());
            }
            Ok(text)
        })
        .collect()
}

fn is_bounded_label(v: &str, max_chars: usize) -> bool {
    let n = v.chars().count();
    n > 0 && n <= max_chars && !v.contains("Entity(")
}

fn contains_forbidden_runtime_text(v: &str) -> bool {
    let lower = v.to_ascii_lowercase();
    [
        "actioncommand",
        "action proposal",
        "motor command",
        "motor bypass",
        "rewrite weight",
        "write weights",
        "w_genetic_fixed",
        "h_operational",
        "entity(",
        "bevy entity",
        "arbitration instruction",
        "hidden vector",
    ]
    .iter()
    .any(|n| lower.contains(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_or_authoritative_output_rejects() {
        assert!(parse_slm_prior_json(CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS, "{}").is_err());
        assert!(parse_slm_prior_json(
            CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS,
            r#"{"salience_labels":["food"],"context_summary":"Creature sees food.","lexicon_associations":{"food":0.9},"perception_tags":["near"],"action":"eat now"}"#
        ).is_err());
        assert!(parse_slm_prior_json(
            CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS,
            r#"{"salience_labels":["motor command"],"context_summary":"Creature sees food.","lexicon_associations":{"food":0.9},"perception_tags":["near"]}"#
        ).is_err());
    }

    #[test]
    fn unavailable_local_model_is_user_action_required_not_fake_output() {
        let provider = LlamaCppSlmPriorProvider::new(LlamaCppSlmPriorConfig {
            port: 9,
            timeout_ms: 1_000,
            ..LlamaCppSlmPriorConfig::default()
        })
        .unwrap();
        assert!(provider.generate_prior("teacher token food").unwrap_err().contains("USER_ACTION_REQUIRED"));
    }
}
