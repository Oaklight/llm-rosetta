"""P2 probe: where write_request (and the upstream dumps) spend their time.

cProfile over warm requests of the synthetic workload: the top functions by
own time and by cumulative time inside ``llm_rosetta``, plus the number of
``json.dumps`` / ``json.loads`` / ``copy.deepcopy`` / ``sorted`` calls per
request, which is what a duplicate pass looks like.
"""

from __future__ import annotations

import cProfile
import json
import os
import pstats
import sys

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402

from llm_rosetta import ConversionPipeline  # noqa: E402

target = sys.argv[1] if len(sys.argv) > 1 else "chat_completions"
N = 30
conv = workload.Conversation(1)
bodies = [json.dumps(conv.request(k)).encode() for k in range(201, 201 + N + 5)]


def one(raw: bytes) -> None:
    body = json.loads(raw)
    pipe = ConversionPipeline(
        "messages", target, upstream_model="m", log_warnings=False, session_key="s"
    )
    ir = pipe.read_request(body)
    out = pipe.write_request(ir)
    json.dumps(out, ensure_ascii=False, allow_nan=False).encode()


for raw in bodies[:5]:
    one(raw)
prof = cProfile.Profile()
prof.enable()
for raw in bodies[5:]:
    one(raw)
prof.disable()
st = pstats.Stats(prof)
total = st.total_tt
print(f"total {total / N * 1e3:.1f} ms/request (profiled, inflated)")
rows = []
for (fn, line, name), (cc, nc, tt, ct, _) in st.stats.items():
    rows.append((fn, line, name, nc, tt, ct))
for title, key in (("own time", 4), ("cumulative", 5)):
    print(f"--- by {title}")
    top = sorted(rows, key=lambda r: -r[key])[:22]
    for fn, line, name, nc, tt, ct in top:
        short = (
            fn.split("llm_rosetta/")[-1]
            if "llm_rosetta" in fn
            else os.path.basename(fn)
        )
        print(
            f"{tt / N * 1e3:7.2f} own {ct / N * 1e3:7.2f} cum {nc / N:8.1f} calls  {short}:{line} {name}"
        )
print("--- calls per request")
for want in (
    "dumps",
    "loads",
    "deepcopy",
    "sorted",
    "_canonical_json_bytes",
    "sha256",
    "blake2b",
):
    n = sum(r[3] for r in rows if r[2] == want or want in r[2] and want.startswith("_"))
    print(f"{want:24s} {n / N:8.1f}")
print("--- callers of json.dumps (calls/request, cumulative ms/request)")
st.print_callers("encoder.py.*encode|__init__.py:.*dumps") if False else None
for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
    if name == "dumps" and fn.endswith("json/__init__.py"):
        for (cfn, cl, cname), (c_cc, c_nc, c_tt, c_ct) in sorted(
            callers.items(), key=lambda kv: -kv[1][3]
        ):
            short = (
                cfn.split("llm_rosetta/")[-1]
                if "llm_rosetta" in cfn
                else os.path.basename(cfn)
            )
            print(
                f"{c_nc / N:7.1f} calls {c_ct / N * 1e3:6.2f} ms  {short}:{cl} {cname}"
            )
print("--- direct callees of ConversionPipeline.write_request (ms/request, cumulative)")
for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
    for (cfn, cl, cname), v in callers.items():
        if cname == "write_request" and cfn.endswith("pipeline/chat/pipeline.py"):
            short = (
                fn.split("llm_rosetta/")[-1]
                if "llm_rosetta" in fn
                else os.path.basename(fn)
            )
            print(
                f"{v[3] / N * 1e3:7.2f} ms {v[1] / N:6.1f} calls  {short}:{line} {name}"
            )
for caller_name in ("request_to_provider", "_do_request_to_provider"):
    print(f"--- direct callees of {caller_name} (ms/request, cumulative)")
    out = []
    for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        for (cfn, cl, cname), v in callers.items():
            if cname == caller_name and "converter" in cfn:
                short = (
                    fn.split("llm_rosetta/")[-1]
                    if "llm_rosetta" in fn
                    else os.path.basename(fn)
                )
                out.append((v[3] / N * 1e3, v[1] / N, f"{short}:{line} {name}"))
    for ms, calls, label in sorted(out, reverse=True)[:12]:
        print(f"{ms:7.2f} ms {calls:6.1f} calls  {label}")
