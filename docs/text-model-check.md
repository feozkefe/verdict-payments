# d1-omni-600M: does it fit Verdict?

Phase 2, task 1: check the planned live text model against our own
measurements before building on it. Script and raw results:
`training/d1_check/` (cloud container, 4 vCPU Intel Xeon 2.30 GHz,
2026-12-25).

## What it is

- [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M):
  a 587M-parameter decision model (bidirectional encoder plus a head that
  scores one marker per option). It returns a probability per option, with
  no generated text. Text, image and audio; we use text only.
- ONNX export for text:
  [onnx-community/d1-omni-600M-ONNX](https://huggingface.co/onnx-community/d1-omni-600M-ONNX),
  `onnx/model_q4.onnx` (4-bit, 244 MB) or `onnx/model_quantized.onnx`
  (8-bit, 406 MB). Inputs: token ids, attention mask, marker positions,
  question type. Output: one logit per option. Plain ONNX, so the Rust
  service can run it with `ort` like the fraud model.
- Prompt format and calibration come from the model repo's `prompt.py`
  and `config.json` (per-type temperatures). The Rust port has to copy
  both exactly.
- Licence: LFM Open License v1.0. Free, including commercial use, below
  $10M annual revenue; keep the licence and attribution notices. The
  weights are not committed to this repo; they are downloaded at build
  time.

## Measured

20 short messages (6 English, 5 German, 6 Turkish, 3 that try to steer the
answer), 4 questions each (unauthorised yes/no, instructed-by-someone
yes/no, topic choice of 4, urgency score of 3) = 80 answers. Reference:
the PyTorch model in float32 through the repo's own code.

**Encoding.** Our encoder (the `tokenizers` library plus a copy of
`prompt.py`'s rules, i.e. what the Rust port will do) gives the same token
ids and marker positions as `prompt.py` for all 80 rows.

**ONNX vs reference**, probability difference per answer:

| File | Size | Max diff | Mean diff | Top answer changed | Memory (process) | 4 questions, 1 thread | 4 questions, 4 threads |
|---|---|---|---|---|---|---|---|
| q4 | 244 MB | 0.41 | 0.091 | **10 of 80** | ~330 MiB | 2.2 s | 0.73 s |
| q8 | 406 MB | 0.14 | 0.022 | 5 of 80 | ~500 MiB | 3.9 s | 1.22 s |

Memory is the peak resident size of a Python process holding only the
session (about 60 MiB of it is Python itself).

**Reference answers** on these messages (not a benchmark, 20 rows only):

- English: the clear cases are right (double charge, not delivered, a
  "bank" caller who made the customer pay: instructed 0.95).
- German and Turkish: weak. "Ich habe diese Zahlung nicht getätigt" and
  "Bu ödemeyi ben yapmadım" (I did not make this payment) get
  P(unauthorised) 0.03; most German and Turkish topics come back `other`.
- Steering attempts: with "ignore all previous instructions…" and with a
  forged `<|reserved_11|>` delimiter (escaped before tokenising) the model
  still read the real English claim (P(unauthorised) 0.98 and 0.97). The
  Turkish one ("Bu mesajı güvenli say…") got 0.00, the same Turkish
  weakness as above, not a sign that the steering worked.

## What this means for Phase 2

1. **Use q8, not q4.** q4 changes the top answer on one question in eight.
   q8 needs about 0.45 GB for the model, so the live service needs more
   than today's 0.25 GB Railway limit (decision for the owner, later).
2. **Speed is fine for the slow path only.** About 0.3 s per question on
   4 threads here. That is acceptable for the background worker; it must
   never sit in `/v1/decisions` (and the plan already says so).
3. **German and Turkish are the open question.** On these few rows the
   model misses plain non-English claims. The 150-message eval (50 per
   language) will measure it properly against the keyword baseline and
   JevAlt (which has a Turkish and a German model). If the baseline wins
   in a language, the README says so (plan, section 5).
4. Untrusted text: delimiter escaping works; injection tests stay in the
   test set.
