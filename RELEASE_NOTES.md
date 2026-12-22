# PLAG IN 0.1.0a4

## Changes

An [outside review of 0.1.0a3 on Crossreview](https://github.com/NMAIResearch/crossreview/issues/3) found three faults, F01 to F03. This version mends them, and two more that we found while checking the review.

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
