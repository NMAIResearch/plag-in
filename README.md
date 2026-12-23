# PLAG IN

**Local inference controls with inspectable metadata receipts.**

PLAG IN runs a language model file you already have, on your own Linux computer, and gives your programs one local address and a key for it. For every request that reaches the model it keeps a receipt: which model file answered, with which settings, when, and how many tokens. The receipt never holds the text.

**Early alpha: do not use it for sensitive work.** Version `0.1.0a5` needs Linux and Python 3.14 or newer. It downloads no model, runs no tools and has no route to a remote provider. That is a property of this program, not a guarantee for your computer: see the [security policy](SECURITY.md).

## Try it without a model

Run in your terminal, in the folder that holds `pyproject.toml`:

```text
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/plag-in doctor --format json
```

`doctor` changes none of PLAG IN's own files; Python may still write its bytecode caches. Without a configuration it reports `not_supplied` and `unconfigured`, which is expected, and `model_started: false`. It does not say whether a model would run. The installation may download one build tool, `setuptools`; without a network see [Offline installation](#offline-installation).

## What you need

There are two routes to a real answer. Both need:

- 20 GiB of RAM free at the moment of the start, also for a small model;
- a model file of at most 5 GiB;
- systemd 253 or newer; its `systemd-run` puts the model under a hard memory limit;
- if a graphics card is used: an NVIDIA card with `nvidia-smi`, and free card memory of 1.5 times the model file plus 2 GiB, but at least 4 GiB.

PLAG IN refuses to start when one of these is missing. One answer may take 120 seconds. On a slow computer ask for fewer tokens (`max_tokens`).

### Route A: any GGUF file, with llama-server

You need a GGUF file from a source you trust and a current `llama-server` from the [releases of llama.cpp](https://github.com/ggml-org/llama.cpp/releases). On 2026-12-23 this route ran with a real `llama-server` (build 11370) and Qwen2.5 1.5B Instruct (Q4_K_M) on the processor.

Save this as `config.json` and put in your own two paths:

```json
{
  "model_roots": ["/path/to/models"],
  "engines": {"llama_server": {"executable": "/path/to/llama-server"}},
  "bind": {"host": "127.0.0.1", "port": 19080},
  "security": {"api_keys": [{"id": "me", "secret": ""}]},
  "runtime": {"gpu_layers": "0"}
}
```

`secret` is the key your programs will send. An empty one is refused. This prints a good one. Run in your terminal:

```text
python3 -c "import secrets; print(secrets.token_hex(32))"
```

The file now holds your key, so let only your own account read it. Run in your terminal:

```text
chmod 600 config.json
```

`gpu_layers` `"0"` uses the processor only; `"auto"` uses an NVIDIA card. Start the model. Run in your terminal:

```text
.venv/bin/plag-in serve --config config.json --alias my-model --model-path /path/to/models/model.gguf --engine-port 19081 --state-dir state --ready-timeout 120 --confirm-runtime-profile
```

Leave out the last option to see the settings and be asked first. When the model is ready, one line with the address appears. Ask it something from a second terminal, with your key:

```text
curl --noproxy '*' http://127.0.0.1:19080/v1/chat/completions -H 'Authorization: Bearer YOUR-KEY' -H 'Content-Type: application/json' -d '{"model": "my-model", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Route B: the embedded library, one exact version

Here the model runs inside PLAG IN, without a second server. It works only with the library files of Ollama v0.32.13 (llama.cpp b10380) in `/usr/local/lib/ollama`, the Ollama model `qwen2.5:3b` and an NVIDIA card. Every file is compared with a [registered digest](src/plag_in/native_profiles.py), so an older or newer Ollama is refused. Ollama itself does not have to run.

Open the menu. Run in your terminal:

```text
.venv/bin/plag-in
```

**Choose or configure a local model** checks the files and, after you confirm, writes the configuration with a new key. **Start a private test chat** loads the model. After that you can try another model Ollama holds. Run in your terminal:

```text
.venv/bin/plag-in chat --trial-model NAME:TAG
```

The file must hold a chat template. A trial changes no configuration, and the model stays marked `unverified`.

## Your own programs

- Address on route A: `http://127.0.0.1:19080/v1`, with your key and the alias as the model name. Route B prints its own address.
- **If your system uses a proxy, set both `no_proxy=127.0.0.1` and `NO_PROXY=127.0.0.1` for your own programs.** Where one is set already, add `,127.0.0.1` to it. Otherwise they may hand the text and the key to the proxy. What PLAG IN itself sends never goes through one.
- A key is needed unless the configuration says `"auth_mode": "none"` under `security`. With `none`, every program on the computer can use the model, and a page open in your browser may be able to.
- Ctrl+C in its terminal, or `kill`, ends PLAG IN and the model.

On route A, `stop` ends the model from another terminal, and `status` with the same options shows whether it runs. PLAG IN itself stays open without a model until you press Ctrl+C. Run in your terminal, in the same folder:

```text
.venv/bin/plag-in stop --alias my-model --state-dir state
```

## What it provides

- `/v1/models` and bounded text subsets of `/v1/chat/completions` and `/v1/responses`, by default for this computer only.
- Complete digests of the model file and, on route B, of every library file, checked before loading.
- Receipts in a hash-chained store, with a checker: `.venv/bin/plag-in receipt --check-chain --state-dir state`.
- Limits on request size, answer length, memory and swap.

On `/v1/chat/completions`, route B refuses `tools`, a `tool_choice` that asks for one, `response_format` other than text, `stop`, any `n` but 1 and messages with earlier tool calls by name. Route A hands them to `llama-server` unchanged. On `/v1/responses` both routes refuse tools. A field PLAG IN does not know has no effect on route B. The [client interface](CLIENT_INTERFACE.md) has the details.

PLAG IN is not a model distributor, chat application, agent framework, browser security boundary or substitute for operating-system isolation. Setup writes one key for all your programs, and there is no Host or Origin check.

Two known limits. When `llama-server` ends by itself, `serve` stays open, and your programs get an error (number 502) in place of an answer until you stop and start it again. And avoid a dollar sign in the names of your folders and files: `systemd-run` may read it as a variable.

## Tested and unverified models

Only the exact Qwen2.5 3B file on route B is marked `tested`. Every other model is `unverified`, also after it has answered: a good answer is not a review. What a model says about itself is no evidence of what it is; PLAG IN reports the alias, the digest and the metadata of the file instead.

## Historical evidence (0.1.0a2)

On 2026-08-29 one outcome was recorded for each of 27 held models, N = 27: 5 answered, 20 were refused by the memory rule, 1 was a duplicate and 1 was remote only. That was route B with real models. Codex CLI and Claude Code need more than the text subsets and did not work. The [verification boundary](docs/VERIFICATION.md) has the full results and what was not measured.

## Offline installation

Use this when `setuptools` 68 or newer is already installed for your Python 3.14. Start in a fresh checkout without `.venv`. Run in your terminal:

```text
python3 -m venv --system-site-packages .venv
.venv/bin/python -c "import setuptools; print(setuptools.__version__)"
.venv/bin/python -m pip install --no-index --no-build-isolation .
```

The second line must print 68 or more.

## Verify

The tests take about two minutes and need no model and no installation. They use stand-ins and open ports on this computer. Run in your terminal:

```text
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -t .
```

The receipt checker also works alone. Run in your terminal:

```text
python3 tools/verify_inference_receipts.py --help
```

More: [product specification](PRODUCT_SPEC.md), [client interface](CLIENT_INTERFACE.md), [verification boundary](docs/VERIFICATION.md), [security policy](SECURITY.md) and [release notes](RELEASE_NOTES.md).

## AI assistance and review

Written with AI assistance. By this repository's commits, OpenAI's GPT-5.6 Sol wrote `0.1.0a1` and `0.1.0a2`, with smaller edits by Anthropic's Claude Opus 5 and OpenAI's GPT-6. The commit of `0.1.0a3` names no model. Claude Opus 5.6 wrote `0.1.0a4` and this version. Before release, Gemini 4 Neon, a model of Google, read the changes in this version without running them, and then the mends that followed from its reading. Its last points were mended after that and not read again.

## Licence

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
