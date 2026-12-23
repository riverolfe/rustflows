//! An agent calling a granted MCP server, against the real CLI.
//!
//! The MCP path was never exercised: the CLI rejected the config shape the
//! runner sent, and `--mcp-config` being variadic ate the flag after it.
//! Both are fixed in `runner::argv`; this test is the proof that the whole
//! chain works — the server starts, its tools are allowed, and the agent can
//! call one.
//!
//! The server is a shell script the test writes: it answers the handshake and
//! one tool call, so the test needs no simulator and no network beyond the
//! agent call itself.
//!
//!     cargo test --test mcp -- --ignored

use std::path::PathBuf;

use rustflows::ext::Extensions;
use rustflows::{AskOpts, ask};
use serde_json::json;

/// A fake MCP server: a shell script that speaks the protocol over stdio.
fn fake_mcp_server() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rf-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("fake-mcp");
    let script = r#"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *initialize*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"fake","version":"0.0.1"}}}\n' "$id" ;;
    *tools/list*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping","description":"Reply with pong","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id" ;;
    *tools/call*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"pong"}],"isError":false}}\n' "$id" ;;
  esac
done
"#;
    std::fs::write(&path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    path
}

#[tokio::test]
#[ignore = "spawns a real agent call"]
async fn an_agent_can_call_a_granted_mcp_server() {
    let server = fake_mcp_server();
    assert!(server.is_file(), "the fake MCP server was not written");

    let mut mcp = serde_json::Map::new();
    mcp.insert(
        "fake".into(),
        json!({"command": server.display().to_string()}),
    );

    let cwd = std::env::temp_dir().join(format!("rf-mcp-cwd-{}", std::process::id()));
    std::fs::create_dir_all(&cwd).unwrap();

    let answer = ask(
        "Call the `ping` tool of the `fake` MCP server, then report exactly what \
         it returned.",
        &json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }),
        AskOpts {
            cwd: cwd.clone(),
            label: "mcp-ping".into(),
            ext: Extensions {
                mcp,
                ..Default::default()
            },
            // A cached answer would pass without spawning anything.
            use_cache: false,
            max_budget_usd: Some(0.50),
            ..Default::default()
        },
    )
    .await;

    let answer = answer.expect("the stage ran").expect("the agent answered");
    let text = answer["answer"].as_str().unwrap_or_default().to_lowercase();
    assert!(
        text.contains("pong"),
        "the agent should have called the MCP tool and reported what it said: {answer}"
    );

    let _ = std::fs::remove_dir_all(&cwd);
    let _ = std::fs::remove_file(&server);
}
