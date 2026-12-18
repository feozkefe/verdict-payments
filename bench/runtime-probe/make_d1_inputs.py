"""Build d1-omni-600M text inputs and Python onnxruntime reference logits.

Ports the minimum of the model repo's prompt.py (text-only `noul` question) so
the Rust probe can be fed realistic token ids. Fictional messages only.

Usage: python make_d1_inputs.py MODEL_DIR OUT_JSON
  MODEL_DIR holds tokenizer.json, config.json and onnx/model_{q4,quantized}.onnx
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DELIM = {"state": "<|reserved_7|>", "q": "<|reserved_8|>", "opt": "<|reserved_9|>",
         "opt_end": "<|reserved_10|>", "decide": "<|reserved_11|>"}
MARKER = "<|mask|>"
QTYPE_NOUL = 2
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")

QUESTION = "Does the customer say they did not make or authorise this payment themselves?"
OPTIONS = ["false: no, the statement does not hold", "true: yes, the statement holds"]
MESSAGES = {
    "en_unauthorised": "I did not make this payment. Someone used my card at 3am, please block it.",
    "en_benign": "Hi, I paid for the concert tickets yesterday, can I get an invoice for it?",
    "de_unauthorised": "Diese Zahlung habe ich nicht gemacht. Jemand hat meine Karte benutzt.",
    "de_benign": "Ich habe gestern die Lieferung bezahlt, wann kommt das Paket an?",
    "tr_unauthorised": "Bu ödemeyi ben yapmadım. Kartım başkası tarafından kullanılmış, lütfen iptal edin.",
    "tr_benign": "Dün market alışverişimi ödedim, faturayı e-posta ile alabilir miyim?",
}


def escape(text: str) -> str:
    return _SPECIAL.sub(r"<¦\1¦>", text)


def encode(tok: Tokenizer, state: str, max_len: int = 512, per_option: int = 24):
    tid = tok.token_to_id
    enc = lambda s: tok.encode(escape(s), add_special_tokens=False).ids  # noqa: E731
    budget = max(96, min(len(OPTIONS) * per_option + 32, max_len // 2))
    per = max(2, (budget - 3 * len(OPTIONS)) // len(OPTIONS))
    question = ([tid(DELIM["q"])] + enc(QUESTION))[: max(16, budget)]
    markers = []
    for text in OPTIONS:
        markers.append(len(question) + 1)
        question += [tid(DELIM["opt"]), tid(MARKER)] + enc(" " + text)[:per] + [tid(DELIM["opt_end"])]
    question.append(tid(DELIM["decide"]))
    room = max(0, max_len - len(question) - 2)
    state_ids = [tid(DELIM["state"])] + enc(state)[:room]
    ids = ([1] + state_ids + question)[:max_len]
    markers = [m + 1 + len(state_ids) for m in markers]
    return ids, markers


def feeds(ids, markers):
    n = len(ids)
    return {
        "input_ids": np.array([ids], dtype=np.int64),
        "attention_mask": np.ones((1, n), dtype=np.int64),
        "prefix_len": np.array([0], dtype=np.int64),
        "marker_pos": np.array([markers], dtype=np.int64),
        "marker_mask": np.ones((1, len(markers)), dtype=np.int64),
        "qtype": np.array([QTYPE_NOUL], dtype=np.int64),
    }


def main(model_dir: Path, out: Path) -> None:
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    temperature = json.loads((model_dir / "config.json").read_text())["temperatures"]["noul:2"]
    cases = []
    for name, msg in MESSAGES.items():
        ids, markers = encode(tok, msg)
        cases.append({"name": name, "input_ids": ids, "marker_pos": markers})

    refs = {}
    for variant in ["model_q4", "model_quantized"]:
        sess = ort.InferenceSession(str(model_dir / "onnx" / f"{variant}.onnx"),
                                    providers=["CPUExecutionProvider"])
        refs[variant] = []
        for c in cases:
            t = time.perf_counter()
            logits = sess.run(["logits"], feeds(c["input_ids"], c["marker_pos"]))[0][0]
            ms = (time.perf_counter() - t) * 1e3
            z = logits / temperature
            p = np.exp(z - z.max()); p /= p.sum()
            refs[variant].append(logits.astype(float).tolist())
            print(f"{variant:16s} {c['name']:16s} len={len(c['input_ids']):3d} "
                  f"p(opt1='true')={p[1]:.3f} py_ms={ms:.0f}")

    out.write_text(json.dumps({"temperature": temperature, "cases": cases, "reference_logits": refs}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
