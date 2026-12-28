"""Local HTTP service used by MLSD_Architecture.ipynb."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import secrets
import sqlite3
from threading import Lock
from time import monotonic
from uuid import uuid4

from catboost import CatBoostClassifier
from fastapi import FastAPI, Header, HTTPException
import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
import uvicorn


FIELDS = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    shop TEXT, payment TEXT, payload TEXT, receipt TEXT, decision INTEGER, route TEXT,
    PRIMARY KEY (shop, payment)
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, shop TEXT, payment TEXT, path TEXT, calls INTEGER, reason TEXT
);
"""


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    payment_id: str
    TransactionAmt: float | None = None
    ProductCD: str | None = None
    card4: str | None = None
    card6: str | None = None
    P_emaildomain: str | None = None


def scorer(path):
    model = CatBoostClassifier().load_model(str(path / "model_b.cbm"))
    meta = json.loads((path / "model_b_meta.json").read_text(encoding="utf-8"))

    def score(frame):
        x = pd.DataFrame(index=frame.index)
        amount = pd.to_numeric(frame["TransactionAmt"], errors="coerce").astype(float)
        x["TransactionAmt"] = amount
        x[FIELDS[1:]] = frame[FIELDS[1:]].fillna("missing").astype(str)
        filled = amount.fillna(0.0)
        x["log_amt"] = np.log1p(np.clip(filled, 0.0, None))
        x["amt_cents"] = np.round((filled % 1.0) * 100.0)
        x["is_exact_int"] = (np.abs(filled - np.round(filled)) < 1e-6).astype(float)
        x["amt_decimal_digits"] = filled.map(lambda v: len(f"{v:.6f}".rstrip("0").partition(".")[2]))
        x["prod_card6"] = x["ProductCD"] + "__" + x["card6"]
        x["prod_email"] = x["ProductCD"] + "__" + x["P_emaildomain"]
        p = np.clip(model.predict_proba(x, thread_count=1)[:, 1], 1e-7, 1 - 1e-7)
        risk = 1 / (1 + np.exp(-(meta["platt_coef"] * np.log(p / (1 - p)) + meta["platt_intercept"])))
        return risk, risk >= meta["threshold"]

    return score


@contextmanager
def database(path):
    connection = sqlite3.connect(path, timeout=1)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def make_app(args, tokens):
    app = FastAPI()
    paths = {shop: args.db / (f"{shop}.sqlite3" if args.mode in {"split", "gateway"} else "shared.sqlite3")
             for shop in tokens}
    for path in set(paths.values()):
        with database(path) as connection:
            connection.executescript(SCHEMA)
    local = None if args.mode == "gateway" else scorer(args.models)
    remote = httpx.Client(timeout=0.05, trust_env=False)
    retry_at = 0.0
    remote_lock = Lock()

    def authenticate(header):
        for shop, token in tokens.items():
            if secrets.compare_digest(header, f"Bearer {token}"):
                return shop
        raise HTTPException(401)

    def score_local(data):
        risk, action = local(pd.DataFrame([data]))
        return int(action[0]), float(risk[0])

    def score_remote(data, header):
        nonlocal retry_at
        with remote_lock:
            if monotonic() < retry_at:
                return 0, "fallback", 0, "pause"
            probing = retry_at > 0
            try:
                response = remote.post(f"http://127.0.0.1:{args.worker}/score", json=data,
                                       headers={"Authorization": header})
                response.raise_for_status()
            except httpx.HTTPError as error:
                retry_at = monotonic() + 1
                return 0, "fallback", 1, type(error).__name__
            retry_at = 0
            return response.json()["decision"], "model", 1, "probe_ok" if probing else ""

    def stored(connection, key):
        return connection.execute("SELECT * FROM actions WHERE shop=? AND payment=?", key).fetchone()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/score")
    def score(req: Payment, authorization: str = Header(default="")):
        authenticate(authorization)
        if local is None:
            raise HTTPException(404)
        decision, risk = score_local(req.model_dump())
        return {"decision": decision, "risk": risk}

    @app.get("/decisions/{receipt}")
    def receipt(receipt: str, authorization: str = Header(default="")):
        shop = authenticate(authorization)
        with database(paths[shop]) as connection:
            row = connection.execute(
                "SELECT payment, receipt, decision, route FROM actions WHERE shop=? AND receipt=?", (shop, receipt),
            ).fetchone()
        if row is None:
            raise HTTPException(404)
        return dict(row)

    @app.post("/decisions")
    def decide(req: Payment, authorization: str = Header(default="")):
        shop = authenticate(authorization)
        key = (shop, req.payment_id)
        data = req.model_dump()
        payload = json.dumps(data, sort_keys=True)
        mode = args.mode
        with remote_lock_for_key(key) if mode == "gateway" else nullcontext():
            prediction = None
            if mode == "gateway":
                with database(paths[shop]) as connection:
                    prior = stored(connection, key)
                if prior is None:
                    prediction = score_remote(data, authorization)
            with database(paths[shop]) as connection:
                connection.execute("BEGIN IMMEDIATE")
                prior = stored(connection, key)
                conflict = prior is not None and prior["payload"] != payload
                if prior is None:
                    if prediction is None:
                        prediction = (score_local(data)[0], "model", 1, "")
                    action, route, calls, reason = prediction
                    result = {"payment": req.payment_id, "receipt": uuid4().hex,
                              "decision": action, "route": route}
                    connection.execute("INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?)",
                                       (*key, payload, result["receipt"], action, route))
                    path = route
                else:
                    result = {field: prior[field] for field in ("payment", "receipt", "decision", "route")}
                    path, calls, reason = ("conflict" if conflict else "replay"), 0, ""
                connection.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?)",
                                   (uuid4().hex, *key, path, calls, reason))
            if conflict:
                raise HTTPException(409)
            if prior is None and args.drop_ack == req.payment_id:
                os._exit(73)
        return result

    locks = [Lock() for _ in range(64)]

    def remote_lock_for_key(key):
        return locks[hash(key) % len(locks)]

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["shared", "split", "worker", "gateway"])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--drop-ack")
    args = parser.parse_args()
    args.db.mkdir(parents=True, exist_ok=True)
    tokens = json.loads(os.environ["ARCH_SHOP_TOKENS"])
    uvicorn.run(make_app(args, tokens), host="127.0.0.1", port=args.port, access_log=False, log_level="warning")
