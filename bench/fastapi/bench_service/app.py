"""FastAPI twin of `POST /v1/decisions`, for the speed comparison only.

Same work per request as the Rust service run without a decision log:
validate the request, compute features, score the payment plus the ten
"typical value" variants for reason codes in one ONNX call, apply the policy.
It is never deployed (plan, section 2).
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime

from .features import CATEGORIES, FeatureError, compute

MAX_HISTORY = 5_000
MAX_AMOUNT_CENTS = 1_000_000_000_000
MAX_REASONS = 3
MIN_DROP = np.float32(0.001)
CATEGORY_INDICES = tuple(range(13, 27))

Category = Literal[CATEGORIES]  # type: ignore[valid-type]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeoPoint(Strict):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Card(Strict):
    blocked: bool
    holder_birth_date: date
    home: GeoPoint
    city_population: int = Field(ge=0)


class PastTxn(Strict):
    occurred_at: NaiveDatetime
    amount_cents: int = Field(ge=0)


class DecisionRequest(Strict):
    transaction_id: str = Field(min_length=1, max_length=128)
    amount_cents: int = Field(ge=1, le=MAX_AMOUNT_CENTS)
    category: Category
    occurred_at: NaiveDatetime
    merchant: GeoPoint
    card: Card
    history: list[PastTxn] = Field(default_factory=list, max_length=MAX_HISTORY)


# (reason code, feature indices replaced by typical values, when the label holds)
# Mirrors GROUPS in crates/api/src/scorer.rs.
GROUPS = (
    ("AMOUNT_HIGH", (0,), ("higher", 0)),
    ("NIGHT_TIME", (1, 2), ("set", 2)),
    ("CUSTOMER_AGE", (4,), ("any",)),
    ("FAR_FROM_HOME", (6,), ("higher", 6)),
    ("HIGH_VELOCITY_1H", (7, 8), ("any_higher", (7, 8))),
    ("HIGH_VELOCITY_24H", (9,), ("higher", 9)),
    ("HIGH_SPEND_24H", (10,), ("higher", 10)),
    ("AMOUNT_ABOVE_CUSTOMER_NORM", (11,), ("higher", 11)),
    ("RAPID_REPEAT", (12,), ("lower", 12)),
    ("RISKY_CATEGORY", CATEGORY_INDICES, ("any",)),
)


def _holds(direction, f: np.ndarray, typical: np.ndarray) -> bool:
    kind = direction[0]
    if kind == "higher":
        return bool(f[direction[1]] > typical[direction[1]])
    if kind == "lower":
        return bool(f[direction[1]] < typical[direction[1]])
    if kind == "set":
        return bool(f[direction[1]] == 1.0)
    if kind == "any_higher":
        return any(f[i] > typical[i] for i in direction[1])
    return True


class Scorer:
    def __init__(self, model_dir: Path, version: str):
        meta = json.loads((model_dir / f"{version}.json").read_text())
        typical = json.loads((model_dir / f"{version}.typical.json").read_text())
        if meta["features"] != typical["features"]:
            raise ValueError("feature names differ between model and typical values")
        opts = ort.SessionOptions()
        # Same as the Rust service: one thread per call (ADR-0001).
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / f"{version}.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = meta["input_name"]
        self.version = version
        self.typical = np.asarray(typical["values"], dtype=np.float32)
        self._prob_output = self.session.get_outputs()[1].name

    def score_and_explain(self, f: np.ndarray) -> tuple[float, list[str]]:
        rows = np.repeat(f[None, :], len(GROUPS) + 1, axis=0)
        for r, (_, idx, _) in enumerate(GROUPS, start=1):
            rows[r, list(idx)] = self.typical[list(idx)]
        proba = self.session.run([self._prob_output], {self.input_name: rows})[0]
        scores = proba[:, 1].astype(np.float32)
        base = scores[0]
        drops = [
            (code, base - s)
            for (code, _, direction), s in zip(GROUPS, scores[1:])
            if _holds(direction, f, self.typical) and base - s >= MIN_DROP
        ]
        drops.sort(key=lambda d: -d[1])  # stable, like the Rust sort
        return float(base), [c for c, _ in drops]


def decide(blocked: bool, amount_cents: int, score: float, model_reasons: list[str], policy: dict) -> tuple[str, list[str]]:
    """Mirrors verdict_core::decision::decide for a usable score."""
    over_limit = amount_cents > policy["max_auto_approve_cents"]
    reasons = []
    if blocked:
        reasons.append("BLOCKED_CARD")
    if over_limit:
        reasons.append("AMOUNT_OVER_AUTO_LIMIT")
    s = np.float32(score)
    if blocked or s >= policy["decline_at"]:
        verdict = "DECLINE"
    elif s >= policy["review_at"] or over_limit:
        verdict = "REVIEW"
    else:
        verdict = "APPROVE"
    reasons.extend(model_reasons)
    return verdict, reasons[:MAX_REASONS]


def _error(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse({"error": error, "message": message}, status_code=status)


def create_app(model_dir: Path, version: str, policy_path: Path) -> FastAPI:
    scorer = Scorer(model_dir, version)
    raw = json.loads(policy_path.read_text())
    policy = {
        "version": raw["policy_version"],
        # The Rust policy holds thresholds as f32; compare the same way.
        "review_at": np.float32(raw["review_at"]),
        "decline_at": np.float32(raw["decline_at"]),
        "max_auto_approve_cents": int(raw["max_auto_approve_cents"]),
    }
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError):
        return _error(422, "invalid_request", str(e.errors()[0].get("msg", "invalid request")))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # A plain `def` handler: FastAPI runs it in a thread pool, the usual way to
    # serve a CPU-bound call such as an ONNX session from FastAPI.
    @app.post("/v1/decisions")
    def decisions(req: DecisionRequest, idempotency_key: str | None = Header(default=None)):
        if not idempotency_key:
            return _error(400, "missing_idempotency_key", "Idempotency-Key header is required")
        if len(idempotency_key) > 255:
            return _error(400, "invalid_idempotency_key", "Idempotency-Key must be 1 to 255 characters")
        started = time.perf_counter_ns()
        try:
            f = compute(req.model_dump(), req.card.model_dump(), [h.model_dump() for h in req.history])
        except FeatureError as e:
            return _error(422, str(e), str(e))
        score, model_reasons = scorer.score_and_explain(f)
        verdict, reasons = decide(req.card.blocked, req.amount_cents, score, model_reasons, policy)
        return {
            "decision_id": str(uuid.uuid4()),
            "transaction_id": req.transaction_id,
            "verdict": verdict,
            "score": score,
            "reasons": reasons,
            "model_version": scorer.version,
            "policy_version": policy["version"],
            "latency_us": (time.perf_counter_ns() - started) // 1000,
        }

    return app


def main() -> FastAPI:
    """Factory for `uvicorn --factory bench_service.app:main`."""
    import os

    root = Path(os.environ.get("MODEL_DIR", "models"))
    return create_app(root, os.environ.get("MODEL_VERSION", "lgbm-001"),
                      Path(os.environ.get("POLICY_PATH", root / "thresholds-001.json")))
