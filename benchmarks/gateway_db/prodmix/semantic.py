"""Semantic oracle for persisted request timing and usage (read-only).

The load generator (``--spec-out``) writes, per scheduled request, the mock spec (stream flag, status,
upstream TTFT and total time, prompt/output tokens) and tags each request with ``User-Agent: pm-<seq>``.
After a cell, this module joins the gateway's ``request_log`` rows to that spec on ``user_agent`` and
reports, per request class, the distribution of persisted-minus-spec deltas for ``ttft_ms``, the
profile's ``stream_ttfb_ms`` / ``stream_duration_ms`` / ``ttfb_ms``, ``duration_ms``, the derived
generation rate (output_tokens / (stream_duration - ttft)), and token-column exactness, plus the
``profile`` key sets. Run it on the base tree first: its deltas are the tolerance a candidate is held
to. ``semantic_diff.py`` compares two row dumps (same seeded schedule) by ``seq``.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter

_COLS = (
    "user_agent, is_stream, status_code, duration_ms, ttft_ms, "
    "input_tokens, output_tokens, total_tokens, profile"
)


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 2)


def _dist(xs):
    return {
        "n": len(xs),
        "min": _pct(xs, 0.0),
        "p50": _pct(xs, 0.5),
        "p99": _pct(xs, 0.99),
        "max": _pct(xs, 1.0),
    }


def load_spec(path):
    spec = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            spec[r["seq"]] = r
    return spec


def collect(db_path, spec_path, since):
    """Return one dict per request_log row tagged ``pm-<seq>`` joined to its spec."""
    spec = load_spec(spec_path)
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows, unmatched = [], 0
    for r in db.execute(
        f"select {_COLS} from request_log where timestamp>=? and user_agent like 'pm-%'",
        (since,),
    ):
        ua, is_stream, status, dur, ttft, tin, tout, ttot, prof = r
        try:
            seq = int(ua[3:])
            sp = spec[seq]
        except (ValueError, KeyError):
            unmatched += 1
            continue
        try:
            p = json.loads(prof) if prof else {}
        except ValueError:
            p = {}
        if not isinstance(p, dict):
            p = {}
        rows.append(
            dict(
                seq=seq,
                is_stream=bool(is_stream),
                status=status,
                duration_ms=dur,
                ttft_ms=ttft,
                input_tokens=tin,
                output_tokens=tout,
                total_tokens=ttot,
                profile=p,
                spec=sp,
            )
        )
    db.close()
    return rows, unmatched


def _cls(r):
    if r["spec"]["err"]:
        return "err"
    return "stream_ok" if r["spec"]["stream"] else "nonstream_ok"


def summarize(rows, unmatched, tol_ms=250.0):
    out = {"rows": len(rows), "unmatched_rows": unmatched, "tol_ms": tol_ms}
    by = {}
    for r in rows:
        by.setdefault(_cls(r), []).append(r)
    for cls, rs in sorted(by.items()):
        d = {"n": len(rs)}
        ks = Counter(",".join(sorted(r["profile"])) for r in rs)
        d["profile_keysets"] = dict(ks.most_common(8))
        d["duration_ms_minus_spec_total"] = _dist(
            [
                r["duration_ms"] - r["spec"]["total"]
                for r in rs
                if r["duration_ms"] is not None
            ]
        )
        if cls == "err":
            d["ttft_ms_null"] = sum(1 for r in rs if r["ttft_ms"] is None)
            out[cls] = d
            continue
        d["tokens_in_mismatch"] = sum(
            1 for r in rs if r["input_tokens"] != r["spec"]["ptok"]
        )
        d["tokens_out_mismatch"] = sum(
            1 for r in rs if r["output_tokens"] != r["spec"]["otok"]
        )
        d["tokens_total_not_sum"] = sum(
            1
            for r in rs
            if r["total_tokens"] is None
            or r["total_tokens"] != (r["input_tokens"] or 0) + (r["output_tokens"] or 0)
        )
        if cls == "stream_ok":
            dt = [
                r["ttft_ms"] - r["spec"]["ttft"] for r in rs if r["ttft_ms"] is not None
            ]
            d["ttft_ms_null"] = len(rs) - len(dt)
            d["ttft_ms_minus_spec"] = _dist(dt)
            d["ttft_outside_tol"] = sum(1 for x in dt if abs(x) > tol_ms)
            for key in ("stream_ttfb_ms", "stream_duration_ms", "ttfb_ms"):
                vals = [(r, r["profile"].get(key)) for r in rs]
                d[f"profile.{key}_missing"] = sum(1 for _, v in vals if v is None)
            d["profile.stream_ttfb_ms_minus_ttft_ms"] = _dist(
                [
                    r["profile"]["stream_ttfb_ms"] - r["ttft_ms"]
                    for r in rs
                    if r["ttft_ms"] is not None
                    and isinstance(r["profile"].get("stream_ttfb_ms"), (int, float))
                ]
            )
            d["profile.stream_duration_ms_minus_spec_total"] = _dist(
                [
                    r["profile"]["stream_duration_ms"] - r["spec"]["total"]
                    for r in rs
                    if isinstance(r["profile"].get("stream_duration_ms"), (int, float))
                ]
            )
            d["profile.ttfb_ms_minus_ttft_ms"] = _dist(
                [
                    r["profile"]["ttfb_ms"] - r["ttft_ms"]
                    for r in rs
                    if r["ttft_ms"] is not None
                    and isinstance(r["profile"].get("ttfb_ms"), (int, float))
                ]
            )
            rate, ratio = [], []
            for r in rs:
                sd, tt = r["profile"].get("stream_duration_ms"), r["ttft_ms"]
                win = (
                    (sd - tt) if isinstance(sd, (int, float)) and tt is not None else 0
                )
                swin = r["spec"]["total"] - r["spec"]["ttft"]
                if win > 0 and swin > 0 and r["output_tokens"]:
                    got = r["output_tokens"] / (win / 1000)
                    rate.append(got)
                    ratio.append(got / (r["spec"]["otok"] / (swin / 1000)))
            d["tok_per_s_derived"] = _dist(rate)
            d["tok_per_s_ratio_to_spec"] = _dist(ratio)
        else:
            d["ttft_ms_null"] = sum(1 for r in rs if r["ttft_ms"] is None)
        out[cls] = d
    return out


def dump_rows(rows, path):
    with open(path, "w") as f:
        for r in sorted(rows, key=lambda r: r["seq"]):
            f.write(json.dumps({k: v for k, v in r.items() if k != "spec"}) + "\n")
