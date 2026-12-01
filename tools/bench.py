#!/usr/bin/env python3
"""Reserve one benchmark replicate and keep its verified evidence in a host-local ledger."""

import argparse
import hashlib
import hmac
import json
import secrets
import sqlite3
import sys
from pathlib import Path

FIELDS = {
    "engine": ("binary", "build", "harness"),
    "model": ("weights", "tokenizer_template", "adapters", "context_rope"),
    "environment": ("machine", "runtime", "topology", "placement", "power_load"),
    "workload": ("corpus", "route", "arrival", "slots", "output_limit", "sampling"),
    "policy": ("quality", "thinking", "speculation", "cache", "tuner"),
    "trial": ("kind", "protocol", "seed", "replicate"),
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def manifest_key(manifest):
    if not isinstance(manifest, dict) or set(manifest) != {"schema", *FIELDS}:
        raise ValueError("expected the identity fields in examples/bench.json")
    if type(manifest["schema"]) is not int or manifest["schema"] != 1:
        raise ValueError("unsupported manifest schema")
    for group, fields in FIELDS.items():
        values = manifest[group]
        if not isinstance(values, dict) or set(values) != set(fields):
            raise ValueError(f"{group} requires {', '.join(fields)}")
        if any(value is None or value == "" for value in values.values()):
            raise ValueError(f"missing value in {group}")
    for group, field, minimum in (
        ("workload", "slots", 1), ("workload", "output_limit", 1),
        ("trial", "replicate", 1), ("trial", "seed", 0),
    ):
        value = manifest[group][field]
        if type(value) is not int or value < minimum:
            raise ValueError(f"invalid {group}.{field}")
    return hashlib.sha256(canonical(manifest).encode()).hexdigest()


def evidence_json(path, key):
    receipt = read_json(path)
    if not isinstance(receipt, dict) or receipt.get("key") != key:
        raise ValueError("evidence must match the manifest key")
    checks = receipt.get("checks")
    if not isinstance(checks, dict) or not checks or any(v is not True for v in checks.values()):
        raise ValueError("evidence requires named, passing validity checks")
    if not isinstance(receipt.get("measurements"), dict) or not receipt["measurements"]:
        raise ValueError("evidence requires measured observations")
    return canonical(receipt)


TABLE = """CREATE TABLE IF NOT EXISTS runs (
    key TEXT NOT NULL, attempt INTEGER NOT NULL, manifest TEXT NOT NULL,
    owner TEXT NOT NULL, token_hash TEXT NOT NULL,
    state TEXT NOT NULL, evidence TEXT, reason TEXT,
    started TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, ended TEXT,
    PRIMARY KEY (key, attempt)
)"""


def public(row):
    result = {name: row[name] for name in ("key", "attempt", "owner", "state", "reason", "started", "ended")}
    if row["evidence"]:
        result["evidence"] = json.loads(row["evidence"])
    return result


def update(db, args, manifest, key):
    # A single local SQLite writer decides both eligibility and the state transition.
    db.execute("BEGIN IMMEDIATE")
    db.execute(TABLE)
    row = db.execute("SELECT * FROM runs WHERE key=? ORDER BY attempt DESC LIMIT 1", (key,)).fetchone()
    if args.action == "status":
        return (public(row) if row else {"key": key, "state": "missing"}), 0

    if args.action == "reserve":
        if row and row["state"] != "aborted":
            return public(row), 10 if row["state"] == "complete" else 11
        attempt = row["attempt"] + 1 if row else 1
        token = secrets.token_hex(16)
        db.execute("""INSERT INTO runs(key,attempt,manifest,owner,token_hash,state)
                      VALUES (?,?,?,?,?,'running')""",
                   (key, attempt, canonical(manifest), args.owner, hashlib.sha256(token.encode()).hexdigest()))
        return {"key": key, "attempt": attempt, "state": "reserved", "token": token}, 0

    if row is None:
        raise ValueError("no reservation for this manifest")
    if args.action == "recover":
        if args.attempt != row["attempt"] or row["state"] != "running":
            raise ValueError("this attempt is no longer running")
    elif not hmac.compare_digest(row["token_hash"], hashlib.sha256(args.token.encode()).hexdigest()):
        raise ValueError("token does not own the current attempt")

    state = "complete" if args.action == "finish" else "aborted"
    evidence = evidence_json(args.evidence, key) if args.action == "finish" else None
    reason = None if args.action == "finish" else args.reason
    if row["state"] == state and row["evidence"] == evidence and row["reason"] == reason:
        return public(row), 0
    if row["state"] != "running":
        raise ValueError("attempt is already closed with another outcome")
    db.execute("""UPDATE runs SET state=?, evidence=?, reason=?, ended=CURRENT_TIMESTAMP
                  WHERE key=? AND attempt=?""", (state, evidence, reason, key, row["attempt"]))
    return {"key": key, "attempt": row["attempt"], "state": state}, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="one SQLite file on the authority host's local disk")
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("key", "status", "reserve", "finish", "abort", "recover"):
        sub = subs.add_parser(action)
        sub.add_argument("manifest")
        if action == "reserve":
            sub.add_argument("--owner", required=True)
        if action in {"finish", "abort"}:
            sub.add_argument("--token", required=True)
        if action == "finish":
            sub.add_argument("--evidence", required=True)
        if action == "recover":
            sub.add_argument("--attempt", type=int, required=True)
        if action in {"abort", "recover"}:
            sub.add_argument("--reason", required=True)
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    key = manifest_key(manifest)
    if args.action == "key":
        print(key)
        return 0
    if not args.db:
        parser.error("--db is required for ledger operations")
    db = sqlite3.connect(args.db, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            output, status = update(db, args, manifest, key)
        print(json.dumps(output, ensure_ascii=False))
        return status
    finally:
        db.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, sqlite3.Error) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
