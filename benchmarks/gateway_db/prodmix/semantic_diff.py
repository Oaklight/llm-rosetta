"""Compare two semantic row dumps (``run.py --semantic-rows``) from the same seeded schedule, by ``seq``.

usage: semantic_diff.py BASE.jsonl CAND.jsonl [--tol-ms 250]
Rows present in only one dump (a timeout, a drop) are counted, not compared. Token columns must be
equal; timing fields are compared as cand-minus-base deltas against the tolerance the base run sets
against the spec; profile key sets must be equal.
"""

import argparse
import json


def load(p):
    return {r["seq"]: r for r in map(json.loads, open(p))}


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 2) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--tol-ms", type=float, default=250.0)
    a = ap.parse_args()
    b, c = load(a.base), load(a.cand)
    both = sorted(set(b) & set(c))
    out = {
        "only_base": len(set(b) - set(c)),
        "only_cand": len(set(c) - set(b)),
        "compared": len(both),
    }
    tok = ("input_tokens", "output_tokens", "total_tokens")
    out["token_diff_rows"] = sum(
        1 for s in both if any(b[s][k] != c[s][k] for k in tok)
    )
    out["status_diff_rows"] = sum(1 for s in both if b[s]["status"] != c[s]["status"])
    ks = lambda r: sorted(r["profile"])  # noqa: E731
    out["profile_keyset_diff_rows"] = sum(1 for s in both if ks(b[s]) != ks(c[s]))
    out["profile_keyset_diff_examples"] = [
        {"base": ks(b[s]), "cand": ks(c[s])} for s in both if ks(b[s]) != ks(c[s])
    ][:3]
    for name, get in (
        ("ttft_ms", lambda r: r["ttft_ms"]),
        ("duration_ms", lambda r: r["duration_ms"]),
        ("profile.stream_ttfb_ms", lambda r: r["profile"].get("stream_ttfb_ms")),
        (
            "profile.stream_duration_ms",
            lambda r: r["profile"].get("stream_duration_ms"),
        ),
        (
            "profile.ttfb_ms",
            lambda r: r["profile"].get("ttft_ms") or r["profile"].get("ttfb_ms"),
        ),
    ):
        d, null_diff = [], 0
        for s in both:
            x, y = get(b[s]), get(c[s])
            if (x is None) != (y is None):
                null_diff += 1
            elif x is not None:
                d.append(y - x)
        out[name] = {
            "cand_minus_base": {
                "n": len(d),
                "p01": pct(d, 0.01),
                "p50": pct(d, 0.5),
                "p99": pct(d, 0.99),
                "min": pct(d, 0.0),
                "max": pct(d, 1.0),
            },
            "outside_tol": sum(1 for x in d if abs(x) > a.tol_ms),
            "null_in_one_only": null_diff,
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
