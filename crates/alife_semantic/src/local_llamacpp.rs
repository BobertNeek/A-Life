//! Localhost-only HTTP transport for local llama.cpp servers.

use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::Duration,
};

use alife_core::ScaffoldContractError;
use serde::Deserialize;
use serde_json::Value;

pub const CA26_DEFAULT_LLAMA_CPP_HOST: &str = "127.0.0.1";
pub const CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS: &str = "alife-qwen3-4b-prior";
pub const CA27_DEFAULT_LLAMA_CPP_SLM_PORT: u16 = 18_081;
const MAX_LLAMA_CPP_HTTP_RESPONSE_BYTES: u64 = 1_048_576;

pub fn validate_local_llamacpp_host(host: &str) -> Result<(), ScaffoldContractError> {
    match host.trim() {
        "127.0.0.1" | "localhost" => Ok(()),
        _ => Err(ScaffoldContractError::ScalarOutOfRange),
    }
}

pub(crate) fn validate_llamacpp_base(
    host: &str,
    port: u16,
    model: &str,
    timeout_ms: u64,
    max_timeout_ms: u64,
    num_predict: u16,
    max_predict: u16,
) -> Result<(), ScaffoldContractError> {
    if validate_local_llamacpp_host(host).is_err()
        || port == 0
        || model.trim().is_empty()
        || model.contains("http")
        || timeout_ms == 0
        || timeout_ms > max_timeout_ms
        || num_predict == 0
        || num_predict > max_predict
    {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCppServerClient {
    pub host: String,
    pub port: u16,
    pub timeout_ms: u64,
}

impl LlamaCppServerClient {
    pub fn new(host: String, port: u16, timeout_ms: u64) -> Result<Self, ScaffoldContractError> {
        if validate_local_llamacpp_host(&host).is_err() || port == 0 || timeout_ms == 0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(Self { host, port, timeout_ms })
    }

    pub fn address(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub fn post_json(&self, path: &str, body: &str) -> Result<String, String> {
        if !path.starts_with("/v1/") || path.contains("://") {
            return Err("local llama.cpp path must be a relative /v1 endpoint".to_string());
        }
        let address = self.address();
        let timeout = Duration::from_millis(self.timeout_ms);
        let mut stream = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], self.port)), timeout)
            .map_err(|e| format!("USER_ACTION_REQUIRED: local llama.cpp unavailable at {address}: {e}"))?;
        stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        stream.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        let http = format!(
            "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(http.as_bytes()).map_err(|e| format!("local llama.cpp request failed: {e}"))?;
        let mut response = Vec::new();
        stream
            .take(MAX_LLAMA_CPP_HTTP_RESPONSE_BYTES + 1)
            .read_to_end(&mut response)
            .map_err(|e| format!("local llama.cpp response failed: {e}"))?;
        if response.len() as u64 > MAX_LLAMA_CPP_HTTP_RESPONSE_BYTES {
            return Err("local llama.cpp response exceeded the bounded response size".to_string());
        }
        String::from_utf8(response).map_err(|_| "local llama.cpp response was not valid UTF-8".to_string())
    }
}

#[derive(Debug, Deserialize)]
struct LlamaCppErrorResponse {
    error: LlamaCppErrorValue,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LlamaCppErrorValue {
    Message { message: String },
    Text(String),
    Other(Value),
}

pub(crate) fn llamacpp_response_body(
    response: &str,
    missing_body_error: &str,
    request_error_prefix: &str,
) -> Result<String, String> {
    let (header, body) = response.split_once("\r\n\r\n").ok_or_else(|| missing_body_error.to_string())?;
    let body = if header.lines().any(|l| l.eq_ignore_ascii_case("Transfer-Encoding: chunked")) {
        decode_chunked_http_body(body)?
    } else {
        body.to_string()
    };
    if !header.starts_with("HTTP/1.1 200") && !header.starts_with("HTTP/1.0 200") {
        let msg = serde_json::from_str::<LlamaCppErrorResponse>(&body)
            .map(|e| match e.error {
                LlamaCppErrorValue::Message { message } => message,
                LlamaCppErrorValue::Text(t) => t,
                LlamaCppErrorValue::Other(v) => v.to_string(),
            })
            .unwrap_or_else(|_| body.trim().to_string());
        return Err(format!("{request_error_prefix}: {msg}"));
    }
    Ok(body)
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
        "USER_ACTION_REQUIRED: local llama.cpp request failed",
    )?;
    let resp: LlamaCppChatResponse = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let content = resp
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .ok_or_else(|| "local llama.cpp returned no chat choices".to_string())?;
    let trimmed = content.trim();
    let start = trimmed.find('{').ok_or_else(|| "local llama.cpp output did not contain a JSON object".to_string())?;
    let end = trimmed.rfind('}').ok_or_else(|| "local llama.cpp output JSON object was incomplete".to_string())?;
    if end < start {
        return Err("local llama.cpp output JSON bounds are invalid".to_string());
    }
    let json_text = &trimmed[start..=end];
    if json_text.trim().is_empty() {
        return Err("local llama.cpp returned empty output".to_string());
    }
    Ok(json_text.to_string())
}

pub(crate) fn decode_chunked_http_body(body: &str) -> Result<String, String> {
    let mut rem = body.as_bytes();
    let mut decoded = Vec::new();
    loop {
        let line_end = rem
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "chunked llama.cpp response missing chunk size".to_string())?;
        let line = std::str::from_utf8(&rem[..line_end])
            .map_err(|_| "chunked llama.cpp response has invalid chunk size".to_string())?;
        let size = usize::from_str_radix(line.split(';').next().unwrap_or_default().trim(), 16)
            .map_err(|_| "chunked llama.cpp response has invalid chunk size".to_string())?;
        if size == 0 {
            return String::from_utf8(decoded)
                .map_err(|_| "chunked llama.cpp response body was not valid UTF-8".to_string());
        }
        rem = &rem[line_end + 2..];
        if rem.len() < size.saturating_add(2) {
            return Err("chunked llama.cpp response ended inside a chunk".to_string());
        }
        decoded.extend_from_slice(&rem[..size]);
        if !rem[size..].starts_with(b"\r\n") {
            return Err("chunked llama.cpp response missing chunk terminator".to_string());
        }
        rem = &rem[size + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_llamacpp_hosts_are_rejected() {
        assert!(validate_local_llamacpp_host("127.0.0.1").is_ok());
        assert!(validate_local_llamacpp_host("localhost").is_ok());
        assert!(validate_local_llamacpp_host("https://api.example.com").is_err());
        assert!(validate_local_llamacpp_host("192.168.1.5").is_err());
    }
}
