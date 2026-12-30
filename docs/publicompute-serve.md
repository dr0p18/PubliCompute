# Local API and Browser UI (`publicompute serve`)

No account or login required. `serve` uses the local Ed25519 node identity managed by `publicompute-agent`.

## Quick start

```sh
publicompute serve
```

In the TUI, press `[W]` (or `[S]` on the dashboard) to toggle `serve` in the background. Default listen address: `http://127.0.0.1:8421`.

| Interface | Base URL | Endpoints |
| --- | --- | --- |
| Browser Web UI | `http://127.0.0.1:8421/ui/` | Embedded chat UI (no login/cookies) |
| Anthropic API | `http://127.0.0.1:8421` | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| OpenAI Chat Completions | `http://127.0.0.1:8421/v1` | `POST /v1/chat/completions`, `GET /v1/models` |

### Flags

- `--listen HOST:PORT` — bind address (default `127.0.0.1:8421`).
- `--model ID` — default model (`qwen4` resolves to `qwen4-35b-a3b`).
- `--room ROOM_ID` — bind requests to a specific room. Errors if revoked or unavailable.
- `--strict-model` — reject unknown model IDs (otherwise Claude model names map to the default model).
- `--reasoning separate|hide|inline` — reasoning display mode (default `separate`).
- `--strip-history-thinking` — drop reasoning blocks from prior assistant turns.
- `--api URL` — coordinator URL.
- `-v` — log turn, token, cache, and seat details.

Examples use `local` as a placeholder API key. To enforce a local key on API endpoints, export `PUBLICOMPUTE_SERVE_KEY` before starting `serve` and send it as Bearer token or `x-api-key`.

## Browser Web UI

`http://127.0.0.1:8421/ui/` serves static assets embedded in the `publicompute` binary under a strict same-origin CSP. It reads node config from `/ui/config.json` and proxies allowed endpoints (`/ui/models`, `/v1/custom`, `/v1/custom/turns/...`). Chats use `ROOM_E2E_V1`.

## Privacy and concurrency

Every Chain on PubliCompute uses `ROOM_E2E_V1` end-to-end encryption between client and Chain head.

- Coordinator sees scheduling metadata only (room, model, node assignment, seat class, timings, lengths, status, aggregate token counts) — no prompts, code, tools, reasoning, or replies.
- Requests never downgrade silently to plaintext.
- Client verifies the coordinator signing key against a local pin before encrypting (`PUBLICOMPUTE_ROOM_DEV_PIN` for local dev coordinators). Without a trusted key, rooms stay disabled.
- Head and tail hosts process plaintext during inference; pick trusted rooms and check the room ID in the banner.
- Local prompt cache is scoped per room and model.
- Eligible contributors get an assured seat for their first active request; additional concurrent requests share borrowed seats when available.

## Claude Code

Keep `ANTHROPIC_BASE_URL` at the server root. Replace `local` if `PUBLICOMPUTE_SERVE_KEY` is set.
[Claude Code gateway setup](https://code.claude.com/docs/en/llm-gateway-connect)

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8421
export ANTHROPIC_AUTH_TOKEN=local
claude
```

Supports text and client-run tools. Token counting is estimated locally. With stop sequences configured, a normal upstream stop is reported as `stop_sequence` with `stop_sequence: null`.

## Codex CLI

Requires Codex CLI `0.94.0` (`0.95.0` removed Chat Completions). [Release notes](https://github.com/openai/codex/releases/tag/rust-v0.95.0)

Add to `~/.codex/config.toml`:

```toml
[profiles.publicompute]
model = "qwen4-35b-a3b"
model_provider = "publicompute"

[model_providers.publicompute]
name = "PubliCompute"
base_url = "http://127.0.0.1:8421/v1"
wire_api = "chat"
```

If `PUBLICOMPUTE_SERVE_KEY` is set, add `env_key = "PUBLICOMPUTE_SERVE_KEY"` under `[model_providers.publicompute]`.

```sh
npx --yes @openai/codex@0.94.0 --profile publicompute
```

## opencode

V2 (`opencode.json`) — export `PUBLICOMPUTE_SERVE_KEY` if enabled. [Docs](https://opencode.ai/docs/providers/#custom)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "publicompute/qwen4-35b-a3b",
  "providers": {
    "publicompute": {
      "name": "PubliCompute",
      "env": ["PUBLICOMPUTE_SERVE_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8421/v1" },
      "models": { "qwen4-35b-a3b": { "name": "Qwen4" } }
    }
  }
}
```

V1 (`opencode.json`) — replace `local` if auth is enabled. [Docs](https://opencode.ai/v1/docs/providers/#custom-provider)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "publicompute/qwen4-35b-a3b",
  "provider": {
    "publicompute": {
      "name": "PubliCompute",
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8421/v1", "apiKey": "local" },
      "models": { "qwen4-35b-a3b": { "name": "Qwen4" } }
    }
  }
}
```

## Continue

Add to `config.yaml` (replace `local` if auth is enabled). [Docs](https://docs.continue.dev/customize/model-providers/top-level/openai#openai-api-compatible-providers)

```yaml
name: PubliCompute
version: 1.0.0
schema: v1
models:
  - name: PubliCompute Qwen4
    provider: openai
    model: qwen4-35b-a3b
    apiBase: http://127.0.0.1:8421/v1
    apiKey: local
    useResponsesApi: false
    roles: [chat, edit, apply]
    capabilities: [tool_use]
```
