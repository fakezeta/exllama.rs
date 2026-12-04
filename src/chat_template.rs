//! Local checkpoint prompt rendering. Jinja parsing and evaluation are handled
//! by Gregory Bolshakov's hf-chat-template crate, not by the server.

use std::io::Read;
use std::path::Path;

use hf_chat_template::{ChatTemplate, ChatTemplateField, RenderInput, TokenizerConfig};
use serde_json::{json, Value};

use crate::chat::Message;
use crate::json::Json;

const MAX_FILE_BYTES: usize = 8 * 1024 * 1024;
const MAX_PROMPT_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct CheckpointTemplate {
    default: ChatTemplate,
    tool_use: Option<ChatTemplate>,
}

fn read_optional(path: &Path) -> Result<Option<String>, String> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("open {}: {e}", path.display())),
    };
    let mut text = String::new();
    file.take((MAX_FILE_BYTES + 1) as u64)
        .read_to_string(&mut text)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if text.len() > MAX_FILE_BYTES {
        return Err(format!(
            "{} exceeds the template file size limit",
            path.display()
        ));
    }
    Ok(Some(text))
}

impl CheckpointTemplate {
    pub(crate) fn load(dir: &Path) -> Result<Option<Self>, String> {
        let template_path = dir.join("chat_template.jinja");
        let standalone = read_optional(&template_path)?;
        let config_path = dir.join("tokenizer_config.json");
        let mut config = TokenizerConfig::default();
        if let Some(raw) = read_optional(&config_path)? {
            let config_error = |e| format!("parse {}: {e}", config_path.display());
            let mut value: Value = serde_json::from_str(&raw).map_err(config_error)?;
            if standalone.is_some() {
                // The inline field is irrelevant when the file takes precedence.
                if let Some(obj) = value.as_object_mut() {
                    obj.remove("chat_template");
                }
            }
            config = serde_json::from_value(value).map_err(config_error)?;
        }
        if let Some(source) = standalone {
            if source.trim().is_empty() {
                return Err(format!("{} is empty", template_path.display()));
            }
            let default = ChatTemplate::from_template_and_config(&source, &config)
                .map_err(|e| format!("compile {}: {e}", template_path.display()))?;
            return Ok(Some(Self {
                default,
                tool_use: None,
            }));
        }
        let Some(field) = &config.chat_template else {
            return Ok(None);
        };
        let compile_error = |e| format!("compile chat_template in {}: {e}", config_path.display());
        let default = ChatTemplate::from_tokenizer_config(&config).map_err(compile_error)?;
        let tool_use = if matches!(field, ChatTemplateField::Named(list) if list.iter().any(|t| t.name == "tool_use"))
        {
            Some(
                ChatTemplate::builder_from_config(&config)
                    .map_err(compile_error)?
                    .template_name("tool_use")
                    .build()
                    .map_err(compile_error)?,
            )
        } else {
            None
        };
        Ok(Some(Self { default, tool_use }))
    }

    pub(crate) fn render(
        &self,
        messages: Vec<Message>,
        tools: Option<&Json>,
        thinking: bool,
    ) -> Result<String, String> {
        let mut input = RenderInput {
            add_generation_prompt: true,
            ..Default::default()
        };
        input
            .extra
            .insert("enable_thinking".into(), json!(thinking));
        input.extra.insert("documents".into(), Value::Null);
        if let Some(tools) = tools {
            input.tools = tools.as_array().ok_or("tools must be an array")?.clone();
        }
        let template = if input.tools.is_empty() {
            input.extra.insert("tools".into(), Value::Null);
            &self.default
        } else {
            self.tool_use.as_ref().unwrap_or(&self.default)
        };
        for m in messages {
            let mut message = hf_chat_template::Message::new(m.role, m.content);
            for (key, value) in [
                ("name", m.name),
                ("reasoning_content", m.reasoning_content),
                ("tool_call_id", m.tool_call_id),
            ] {
                if let Some(value) = value {
                    message.extra.insert(key.into(), Value::String(value));
                }
            }
            for call in m.tool_calls.into_iter().flatten() {
                // HF templates expect structured arguments, unlike the OpenAI API.
                let arguments: serde_json::Map<String, Value> =
                    serde_json::from_str(&call.arguments)
                        .map_err(|e| format!("invalid tool call arguments: {e}"))?;
                message.tool_calls.push(json!({"id":call.id,"type":"function","function":{"name":call.name,"arguments":arguments}}));
            }
            input.messages.push(message);
        }
        let prompt = template
            .render(&input)
            .map_err(|e| format!("render chat template: {e}"))?;
        if prompt.len() > MAX_PROMPT_BYTES {
            return Err("rendered chat prompt exceeds the size limit".into());
        }
        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{self, TempDir};
    use std::fs;

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn standalone_precedes_inline_and_loads_special_tokens() {
        let dir = TempDir::new();
        assert!(CheckpointTemplate::load(&dir.0).unwrap().is_none());
        fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"bos_token":{"content":"[BOS]"},"chat_template":"{% invalid %}"}"#,
        )
        .unwrap();
        assert!(CheckpointTemplate::load(&dir.0).is_err());
        fs::write(dir.0.join("chat_template.jinja"), "{{ bos_token }}{{ messages[0].content.strip() }}{% if add_generation_prompt and enable_thinking %}<think>{% endif %}").unwrap();
        let template = CheckpointTemplate::load(&dir.0).unwrap().unwrap();
        assert_eq!(
            template
                .render(vec![message("user", " hi ")], None, true)
                .unwrap(),
            "[BOS]hi<think>"
        );
    }

    #[test]
    fn named_inline_template_renders_tool_schemas_and_structured_history() {
        let dir = TempDir::new();
        fs::write(dir.0.join("tokenizer_config.json"), json!({"chat_template":[
            {"name":"default", "template":"{{ 'no tools' if tools is none else 'wrong template' }}"},
            {"name":"tool_use", "template":"{{ tools[0].function.name }}|{{ messages[0].tool_calls[0].function.arguments.city }}|{{ messages[1].tool_call_id }}"}
        ]}).to_string()).unwrap();
        let template = CheckpointTemplate::load(&dir.0).unwrap().unwrap();
        assert_eq!(
            template
                .render(vec![message("user", "hi")], None, false)
                .unwrap(),
            "no tools"
        );
        let mut assistant = message("assistant", "");
        assistant.tool_calls = Some(vec![crate::chat::ToolCall {
            id: "call_1".into(),
            name: "weather".into(),
            arguments: r#"{"city":"Oslo"}"#.into(),
        }]);
        let mut tool = message("tool", "Sunny");
        tool.tool_call_id = Some("call_1".into());
        let tools =
            crate::json::parse(r#"[{"type":"function","function":{"name":"weather"}}]"#).unwrap();
        assert_eq!(
            template
                .render(vec![assistant, tool], Some(&tools), false)
                .unwrap(),
            "weather|Oslo|call_1"
        );
    }

    #[test]
    fn api_uses_checkpoint_template_and_reports_render_errors_before_streaming() {
        let dir = TempDir::new();
        fs::write(dir.0.join("chat_template.jinja"), "{% if messages[0].content == 'fail' %}{{ raise_exception('bad conversation') }}{% endif %}x").unwrap();
        let template = CheckpointTemplate::load(&dir.0).unwrap().unwrap();
        let addr = testutil::start_server_with_engine(
            testutil::tiny_engine().with_chat_template(template),
        );
        let response = testutil::post(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"ignored"}],"n":2,"max_tokens":1}"#,
        );
        assert_eq!(testutil::status(&response), 200, "{response}");
        let body = crate::json::parse(testutil::body(&response)).unwrap();
        assert_eq!(
            body.get("usage")
                .unwrap()
                .get("prompt_tokens")
                .unwrap()
                .as_u64(),
            Some(1)
        );
        let response = testutil::post(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"fail"}],"stream":true}"#,
        );
        assert_eq!(testutil::status(&response), 400, "{response}");
        assert!(testutil::body(&response).contains("bad conversation"));
    }

    #[test]
    #[ignore = "requires public checkpoint template files; see docs/testing.md"]
    fn real_chat_template_parity() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_CHAT_TEMPLATE_FIXTURES")
                .expect("set EXLLAMA_CHAT_TEMPLATE_FIXTURES"),
        );
        let messages = vec![
            message("system", "Be concise."),
            message("user", "Hello 世界"),
        ];
        let qwen = CheckpointTemplate::load(&root.join("qwen"))
            .unwrap()
            .unwrap();
        let llama = CheckpointTemplate::load(&root.join("llama"))
            .unwrap()
            .unwrap();
        // Golden renders from Transformers 5.26.0 (see docs/testing.md).
        let qwen_prefix = "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHello 世界<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            qwen.render(messages.clone(), None, true).unwrap(),
            format!("{qwen_prefix}<think>\n")
        );
        assert_eq!(
            qwen.render(messages.clone(), None, false).unwrap(),
            format!("{qwen_prefix}<think>\n\n</think>\n\n")
        );
        assert_eq!(llama.render(messages, None, false).unwrap(), "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello 世界<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    }
}
