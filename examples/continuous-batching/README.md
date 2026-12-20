# xe-serve | Continuous batching and session reuse on Intel Arc

Independent, AI-assisted experiment based on [xe-serve](https://github.com/SergiioB/xe-serve) v0.17.0. B11 is the client integration test, not an official version. The engine patch includes the B10 fix. No agent framework required to try it. See RESULTS.md for measurements and limits.

## First five minutes: CPU checks only

From the root of this branch on Linux (GCC 13.3 or compatible C++20 compiler, Bash, Python 3):

```bash
export KIT="$PWD/examples/continuous-batching"
bash "$KIT/check.sh"
```

This runs scheduler, allocation, EOS and Python fixture checks. Inspect [results](RESULTS.md) and [demo measurements](demo.json). Review relative to v0.17.0 with `git diff b0a0d4eba1c0...HEAD`.

**Scheduler only:** never drive B8 `b2_step` directly. Long contexts span adjacent KV blocks; dispatch checks alone do not protect another request across calls. The scheduler must retain reservations across steps and invalidate evicted histories.

## Optional GPU reproduction

Stay in the repository root. Use an initialized Intel runtime with Level Zero headers and loader, CMake, the matching Mistral Nano 95B NemoChonk checkpoint and v0.17.0 kernel pack. Set MODEL and KERNELS to their paths. Verify indices 0 and 1 are the two free intended cards; these settings are for TP2 without peer access. Use a dedicated host or idle test window, never a second model alongside a resident one. Keep the flags in a disposable shell.

```bash
: "${MODEL:?set MODEL}" "${KERNELS:?set KERNELS}"
cmake -S . -B build-b11 -DCMAKE_BUILD_TYPE=Release && cmake --build build-b11 --target xe-serve -j4 || exit 1
export ZE_AFFINITY_MASK=0,1 XE_TP_NO_P2P=1 XE_NC_GRAPH_REPLAY=0 XE_NC_SCALAR_GDP=0
export XE_B2_SYNTHETIC_TRACE=0 XE_NEMO_B2=1 XE_NEMO_PAIR=1 XE_B3_DRAFT_PAIR=1 XE_B3_LONG=1 XE_B3_FOUR=1 XE_NEMO_B8=1 XE_B3_MEM=1 XE_B4_SPEC=1 XE_B43_LINEAR=1 XE_B43_MOE=1 XE_B43_SPLIT=0 XE_NEMO_ADAPTIVE_MAX_ACTIVE=2
build-b11/xe-serve serve --model "$MODEL" --kernels "$KERNELS" --tp 2 --devices 0,1 --mtp-k 1 --greedy --no-think --no-prefix-cache --max-seq 131072 --max-concurrent 4 --host 127.0.0.1 --port 18175 --served-model-name mistral-nano-95b --prefill-chunk 128
```

In a second shell with Python `requests` installed and KIT set, once ready:

```bash
cd "$KIT" || exit 1
python3 replay.py --isolated && python3 waves.py --isolated
```

Replay checks READY, then three ordered values with the same and fresh keys. Only the same key should reuse tokens. Waves checks distinct headings, completion and overlapping output at widths 2 → 4 → 2. Compare engine `decode_quads` and `spec_pairs` counter deltas around the run; HTTP overlap alone cannot establish packed execution. Use no unrelated traffic: metrics are global. Optional `replay.py --isolated --long` extends the sweep; this exported long mode was not rerun in B11. On failure preserve stderr, build revision, kernel version, flags and counters without keys or prompts. Stop the foreground process and return to your original build to roll back. No production service changes required.

## Review in three parts

1. **Admission and scheduling.** See `src/main.cpp`, `src/http_server.*` and `src/nemo_b2_scheduler.hpp`. Four aligned 65,536-token blocks include generated output. Longer requests take two adjacent blocks up to 131,072. Free space can be fragmented. Chunked prefill (256/128/64) lets decodes progress between chunks. Review cancellation and slot lifetime before performance.
2. **Adaptive verification.** `src/nemochonk_model.*` and the scheduler use depth-one MTP at one or two active streams, ordinary batching above two. This is not four-way speculation. Keep the original path available. In our prototype an accepted draft EOS was already in device KV; retain that token, discard the ungenerated bonus. Do not save an ordinary uncommitted EOS. Start at `tests/test_b10_eos.cpp`. This is not a claim of a stock upstream bug.
3. **Exact continuation.** `src/tokenizer.cpp` preserves no-think history markers. On trusted loopback, generate `secrets.token_hex(32)` once per conversation and send it as `X-XE-Session` on chat turns only. Resend the full transcript unchanged plus the new turn. Require the same private key and a strict extension of the entire committed token prefix. Edits, compaction and eviction can require cold prefill. Never forward a main key to a summary job. This opt-in mechanism is separate from ordinary prefix caching. The header is not authentication; reject browser Origin traffic and do not expose this listener. Reduce debug logging before deployment.