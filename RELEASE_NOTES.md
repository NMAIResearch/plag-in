# Release notes

What to do or to know after an update, newest first. What has been tested and what has not is in the [verification boundary](docs/VERIFICATION.md).

## 0.1.0a5, 2026-12-23

**With `http_proxy` set, earlier versions sent your prompt and the local key to the proxy.** The private test chat, the forward to `llama-server`, both health checks and the `curl` line that `connect` prints all did so, the chat while its screen said "Remote provider: absent". Treat every version before `0.1.0a5` as affected.

- If you never had a proxy set, nothing went out this way.
- If you had one, write a new key into the configuration. The old one was sent too.
- Your own programs may do the same with local addresses. Set both `no_proxy=127.0.0.1` and `NO_PROXY=127.0.0.1` for them.

What PLAG IN sends to this computer now never goes through a proxy, and it follows no redirect.

**On the `llama-server` route, settings of your own could send a part of the work to other computers.** `llama-server` also reads `LLAMA_ARG_` variables and `config.ini` files, and one setting there, `rpc`, does this. Earlier versions passed it on and still reported a local model. If you never set up RPC for llama.cpp, this did not concern you. Now `llama-server` gets no `LLAMA_` variables, no proxy, no `HF_TOKEN` and does not see your own `config.ini`; use `runtime` in PLAG IN's configuration instead. A system-wide `config.ini` cannot be hidden from it, so PLAG IN starts `llama-server` only when that file holds nothing but settings known to be harmless, such as the number of threads. Otherwise the message names the file and the setting.

You may have to act on these:

- A configuration without `security.auth_mode` now needs an API key. Before, it ran open. `serve`, `chat` and `gateway` stop before loading when no key fits the alias. To run without a key, write `"auth_mode": "none"`.
- Every entry in `api_keys` needs an `id` and a `secret` that are text and not empty, also with `none`. A number or an empty secret stops the start.
- A key that has expired, or whose `endpoints` allow no answer, no longer counts when PLAG IN looks for a key at the start.
- `status` and `stop` answer `no_record` in place of `not_running` when they know nothing. They see `llama-server` sessions only.
- On the embedded route, Chat Completions refuses `tools`, a `tool_choice` that asks for one, `response_format` other than text, a filled `stop`, any `n` but 1 and messages with `tool_calls` by name. Before, it dropped them in silence. `max_completion_tokens` now counts.

Good to know:

- An answer on the `llama-server` route names the alias as its `model`. Before, it named the whole path of the model file, with the name of your account when the file lies in your home folder.
- A prompt longer than one batch (512 tokens in the configuration that setup writes) no longer ends the program, and a refused message no longer ends the private chat.
- `chat --trial-model` and `gateway --trial-model` work with the configuration that setup writes.
- On the `llama-server` route an answer may take 120 seconds, not 30; tool calls work past the first turn and in a stream; a request the engine refuses comes back with the engine's status and reason, and an answer it breaks off gives a 502.
- `kill` and Ctrl+C end the model and the gateway too.

## 0.1.0a4, 2026-12-22

- `receipt --check-chain` and `receipt --check-conformance` take `--fail-on-invalid`, which turns an invalid result into exit status 1. Without it the status stays 0, and the JSON field holds the result.
- Where no receipt store exists, the two checks and a lookup by request identifier create nothing, print a typed error and exit with status 1. Before, `--check-chain` created an empty store there and reported it as intact.
- Before a model loads, its estimated memory is compared with the limit that applies to the process, a smaller one on a cgroup above it included. Before, only the fixed ceiling of 12 GiB counted.
- `doctor` says what its `filesystem_changes` line covers. A new field, `interpreter_bytecode_cache`, says whether Python was kept from writing bytecode caches.

## 0.1.0a3

- Documents only: a way to try PLAG IN without a model, and an offline installation.

## 0.1.0a2, 2026-08-29

- New: trials of GGUF models you hold, each marked `unverified`; a text subset of the Responses API; an independent receipt checker.
- A receipt store of an older format is kept and takes no new receipts. `plag-in receipt --initialise-current-store` starts a new one beside it.
