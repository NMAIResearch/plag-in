# PLAG IN 0.1.0a5

## The fault to know about

**With `http_proxy` set, earlier versions sent your prompt and the local key to the proxy.** The private test chat did so while its screen said "Remote provider: absent". The forward to `llama-server`, both health checks and the `curl` line that `connect` prints did the same. This was found in `0.1.0a4`, and calls of the same kind were seen in earlier versions, so treat every version before `0.1.0a5` as affected.

- If you never had a proxy set, nothing went out this way.
- If you had one, write a new key into the configuration. The old one was sent too.
- Your own programs may do the same with local addresses. Set both `no_proxy=127.0.0.1` and `NO_PROXY=127.0.0.1` for them.

What PLAG IN sends to this computer now never goes through a proxy, and it follows no redirect.

**A second way out existed on the `llama-server` route.** `llama-server` also takes settings from `LLAMA_ARG_` variables and from `config.ini` files. One of them, `rpc`, hands part of the work on a prompt to other computers. PLAG IN passed all of this on and still reported a local model. If you never set up RPC for llama.cpp, this did not concern you. Now `llama-server` gets no `LLAMA_` variables, no proxy, no `HF_TOKEN` and does not see your own `config.ini`. What you set there no longer applies; use `runtime` in PLAG IN's configuration. A system-wide `config.ini` cannot be hidden from it, so PLAG IN starts `llama-server` only when that file holds nothing but settings known to be harmless, such as the number of threads. Otherwise the message names the file and the setting.

## Other changes

You may have to act on these:

- A configuration without `security.auth_mode` now needs an API key. Before, it ran open. `serve`, `chat` and `gateway` stop before loading when no key fits the alias. To run without a key, write `"auth_mode": "none"`.
- Every entry in `api_keys` needs an `id` and a `secret` that are text and not empty, also with `none`. A number or an empty secret stops the start.
- A key that has expired, or whose `endpoints` allow no answer, no longer counts when PLAG IN looks for a key at the start.
- `status` and `stop` answer `no_record` in place of `not_running` when they know nothing. They see `llama-server` sessions only.
- On the embedded route, Chat Completions refuses `tools`, a `tool_choice` that asks for one, `response_format` other than text, a filled `stop`, any `n` but 1 and messages with `tool_calls` by name. Before, it dropped them in silence. `max_completion_tokens` now counts.

Mended:

- A prompt longer than one batch (512 tokens in the configuration that setup writes) ended the whole program. It is now read in slices.
- A refused message, for example in a full conversation, no longer ends the private chat.
- `chat --trial-model` and `gateway --trial-model` work with the configuration that setup writes. Before, they loaded the model and then stopped.
- An answer from `llama-server` may take 120 seconds, as on the embedded route. The limit was 30. When `llama-server` refuses a request, its own status and reason reach the client.
- Tool calls on the `llama-server` route work past the first turn. Before, PLAG IN refused the engine's own message, whose `content` is null, when it came back with the result.
- Streamed tool calls carry their `index`, which OpenAI's clients need to put them together.
- An answer on the `llama-server` route names the alias as its `model`. Before, it named the whole path of the model file, with the name of your account when the file lies in your home folder.
- The private chat takes a key that may use Chat Completions. A key for Responses alone led to a 403 at every message.
- An answer that `llama-server` breaks off gives a 502 and a receipt. Before, the connection closed without either.
- Half an emoji, a NUL character, an accent in the key, very large numbers and very deep nesting get a typed answer. Before, the connection closed, or the message was cut without a word.
- `kill` on `serve`, `chat` or `gateway` ends the model and the gateway too. Before, both ran on. Ctrl+C no longer prints a traceback, also while the model is still loading or does not end in time. In that case PLAG IN ends the engine too, and a stop at the moment `serve` prints its first line no longer leaves `llama-server` running.
- An engine that ends during the start is reported at once.
- Setup names the library version it needs. The model list says beforehand when it has to read large files whole.
- When a receipt store is refused, the message names the way to a new one.
- README, specification and client interface: commands that work as written, what you need, and no references to files that are not here.

## Verification boundary

The suite passed 870 of 870 tests, N = 870, on 2026-12-23. For `0.1.0a4` it was 808 of 808. Three older tests relied on the open default and now state `none`. One expected `not_running` and now expects `no_record`.

The suite is synthetic: it runs no model, no `llama-server` and no native library, and a stand-in replaces `systemd-run`. Beside it, route A ran with the real `systemd-run`, a real `llama-server` (llama.cpp build 11370) and Qwen2.5 1.5B Instruct (Q4_K_M) on the processor: one short question, one prompt of 1,429 tokens, one streamed tool call, one Ctrl+C. A proxy in six variables, `LLAMA_ARG_RPC` and two `config.ini` files with an `rpc` line pointed to listeners on the same computer. Started without PLAG IN, `llama-server` called the address in the variable and the one in the user's file. Started by PLAG IN, it called none of them. Route B was not run for this version. The live results below remain specific to `0.1.0a2`.

---

# PLAG IN 0.1.0a4

## Changes

An [outside review of 0.1.0a3 on Crossreview](https://github.com/NMAIResearch/crossreview/issues/3) found three faults, F01 to F03. This version mends them, and two more that were found while checking the review.

- F01: `doctor` now says what its `filesystem_changes` line covers, which is PLAG IN's own configuration and state. A new field, `interpreter_bytecode_cache`, says whether the Python interpreter was kept from writing bytecode caches.
- F02: before a model loads, its estimated memory is compared with the limit that applies to the process. Until now it was compared with the fixed 12 GiB ceiling only.
- A smaller memory limit on a cgroup above the process's own is now seen as well.
- F03: `receipt --check-chain` and `receipt --check-conformance` take `--fail-on-invalid`, which turns an invalid result into exit status 1. Without it the status stays 0, and the JSON field holds the result.
- Where no receipt store exists, the two checks and a lookup by request identifier now create nothing, print a typed error and exit with status 1. Until now `--check-chain` created an empty store there and reported it as intact.
- `SECURITY.md` and `docs/VERIFICATION.md` name the current version. They still named 0.1.0a2.

## Verification boundary

The suite passed 808 of 808 tests, N = 808, on 2026-12-22. Each mend has a test that fails on the 0.1.0a3 source. All of this is synthetic: no model was loaded and no real memory limit was set. Limits above a container's root cannot be read from inside it. The live results and all material limits below remain specific to 0.1.0a2.

---

# PLAG IN 0.1.0a3

## Changes

- Put a model-free source-install quickstart near the top of the README.
- Reuse `plag-in doctor --format json` as the install check and explain the expected unconfigured report.
- Document an offline install using an already available build backend, retaining the `setuptools>=68` requirement.
- State the exact registered native-component requirement before setup, and clarify the limited automatic setup route.
- Explain the source-path test command, loopback-fixture requirement and interactive-terminal requirement.
- Keep package metadata and the module version in agreement.
- Narrow the headline to "Local inference controls with inspectable metadata receipts.", the wording proposed by the project's 30 August red-team review.

## Verification boundary

This release changes documentation and version identifiers only. Installation and synthetic checks do not establish live inference readiness. No new live model, native-runtime, client-compatibility or traffic-capture evidence is claimed. The historical results and all material limits below remain specific to the earlier source alpha.

---

# PLAG IN 0.1.0a2

Purpose: describe the second public source-alpha payload and its verified boundary.

## Included

- General admission for already-held local GGUF models through explicit unverified trials.
- Exact reviewed compatibility records bound to model bytes and a registered native ABI profile.
- A bounded GGUF header, metadata and tensor-descriptor reader with no new dependency.
- Authenticated Chat Completions and Responses text subsets.
- Typed refusal for unsupported tools, images, files, background mode and persistent conversation state.
- Content-free receipt stores with schema generations, authenticated checkpoints and an independent verifier.
- State-file confinement, active-store rollback, body limits, generation bounds and cleanup regressions.
- Product and client-interface specifications.
- Unit and integration tests for the published source.

## Verification

The public suite passed 791 of 791 tests, N = 791, on 2026-08-29.

The local model matrix contained 27 manifest entries, N = 27: 5 `live_pass`, 20 `resource_refused`, 1 `duplicate_effective_identity` and 1 `remote_only`.

The five live trials loaded sequentially, answered the declared requests, produced receipts and released their listener and GPU allocation. Only the exact registered Qwen2.5 3B profile served as `tested`. The other four remained `unverified`.

Raw authenticated HTTP passed both implemented request protocols in streaming and non-streaming form. Actual client evidence remains bounded:

- Codex CLI and Claude Code are `adapter_required` for unsupported protocol semantics.
- Legacy Gemini CLI and Antigravity CLI are `trial_failed`.
- Odysseus is `protocol_compatible_unverified`, not integration tested.

## Material limits

1. The working-set formula is provisional and refused 20 held entries under the declared trial cgroup.
2. Refused models were not loaded, so their runtime behaviour is unassessed.
3. Effective GPU layer offload remains unassessed.
4. No comparative latency, throughput or memory baseline was run.
5. Original Phase 2 per-entry resource measurements were not retained. The released matrix used a separate repair-time measurement.
6. Historical external traffic absence is unassessed because no capture was retained.
7. The operational live-pass criterion does not establish semantic instruction following or model quality.
8. The native loader remains in the gateway process. Valid metadata does not establish that model bytes or native libraries are safe.
9. Per-client key scopes, explicit browser-origin controls and Host-header hardening are not part of this version.
10. Linux is the only supported platform.

## Packaging boundary

- Source distribution only.
- No model weights, native runtime, CUDA library or installer included.
- No internal handoff, host-specific trial script, local state or working evidence trail included.
- No tag or packaged GitHub release is implied by a source update to `main`.

## Licence

Apache License 2.0.
