# Security policy

PLAG IN `0.1.0a5` is an experimental source alpha. Do not use it for sensitive or production workloads.

## Supported scope

Security fixes are considered for the current alpha source. Linux is the only tested platform. No stability or response-time commitment is offered.

## Known fault in earlier versions

Up to and including `0.1.0a4`, PLAG IN sent the prompt and the local key to the proxy when `http_proxy` was set. Use `0.1.0a5`. If you ran an earlier version with a proxy set, write a new key into the configuration.

On the `llama-server` route, the same versions also passed on every `LLAMA_ARG_` variable and let `llama-server` read its `config.ini` files. With `LLAMA_ARG_RPC` or an `rpc` line set there, a `llama-server` built for it hands part of the work on your prompt to the computers named. This was tried with build 11370 of llama.cpp: started with either of them, it calls the address given. Started by `0.1.0a5` in the same surroundings, it does not.

## Reporting

Send non-public vulnerability reports to `NMAIResearch@proton.me`. Include the affected version, operating system, reproduction steps and the security boundary expected.

Do not include model weights, private prompts, credentials or unrelated personal information.

## Implemented controls

- The gateway binds to loopback. It requires an API key unless the configuration says `auth_mode` `none`, and does not start without one.
- Requests PLAG IN sends to its own gateway and engine never go through a proxy and follow no redirect.
- `llama-server` gets no `LLAMA_` variables, no proxy variables and no `HF_TOKEN`, does not see your own `config.ini` and runs with `--offline`. PLAG IN does not start it when `/etc/llama.cpp/config.ini` or `/etc/llama/config.ini` holds a setting that is not on its [short list of harmless ones](src/plag_in/supervisor.py). `GGML_` variables still reach it. They choose hardware, and one of them, `GGML_BACKEND_PATH`, can name an extra library to load.
- Configuration, model loading and receipt-store creation require explicit operator actions.
- Remote fallback is absent.
- Model identity derives from complete local bytes, not from a tag or model response.
- Registered native profiles bind complete component digests.
- Bounded GGUF metadata inspection runs without retaining tensor data.
- Request bodies, generated tokens, memory, swap and concurrency are bounded.
- Receipts retain no prompt, response or digest derived from either.
- Tools, structured output, stop texts and several answers at once are refused by name where the engine cannot do them. The [client interface](CLIENT_INTERFACE.md) lists them for each route.
- Historical receipt stores are preserved rather than rewritten during schema migration.

## Boundary and unassessed risks

- Loopback binding and API-key authentication are application controls. They are not an operating-system firewall.
- Other programs may follow `http_proxy` for local addresses. Set both `no_proxy=127.0.0.1` and `NO_PROXY=127.0.0.1` for programs that talk to PLAG IN.
- With `auth_mode` `none`, any program on the computer can use the model, and a web page open in a browser may be able to.
- The alpha does not claim complete Host-header, DNS-rebinding, browser-origin or CORS protection.
- One generated key authorises the local API. Per-client identities and least-privilege scopes are not implemented.
- On the `llama-server` route the model file is read by the `llama-server` you installed. Keep it current: llama.cpp has published [security advisories](https://github.com/ggml-org/llama.cpp/security/advisories) for reading GGUF files.
- A valid GGUF structure is not evidence that a model is benign. Untrusted bytes still reach native code if the operator confirms a load.
- Native libraries execute in the gateway process and can terminate or corrupt it.
- A registered native digest establishes exact identity, not absence of vulnerabilities.
- Embedded inference does not prove absence of network traffic. Ordinary operation installs no egress policy and performs no continuous traffic observation.
- Content-free receipts do not prove that another process retained no content.
- Local HMAC integrity is operator-verifiable, not third-party authenticity.
- A non-loopback or multi-user deployment requires a separate network, authentication and threat review.
- Prompt injection, unsafe generated content and false model self-identification remain outside the gateway's model-admission evidence.

## Disclosure handling

Reports should identify the exact source version, runtime source digest where available, affected route or state file and whether a model or native loader was involved. A report about an unsupported feature is not a vulnerability unless the gateway accepts it contrary to its declared boundary.
