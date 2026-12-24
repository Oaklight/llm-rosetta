"""What does handing one request to a worker cost?  (SYNTHETIC workload.)

Per request (k=300 messages, ~0.7 MB): the gateway-side CPU of each wire format
(dumps body, loads result), the worker-side CPU, the byte sizes, and the inline
CPU the gateway would have spent (read_request + write_request).  ``--json py``
hides ``_json`` first.
"""

import argparse
import copy
import os
import pickle
import statistics
import sys
import time

if "--json" in sys.argv and sys.argv[sys.argv.index("--json") + 1] == "py":
    sys.modules["_json"] = None
import json  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402
from llm_rosetta import ConversionPipeline  # noqa: E402
from llm_rosetta_gateway.proxy import conversion_pool as cp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json", default="c")
ap.add_argument("--k", type=int, default=300)
ap.add_argument("--reps", type=int, default=30)
args = ap.parse_args()

KW = dict(
    source_provider="messages",
    target_provider="chat_completions",
    upstream_model="claude-sonnet-5-5",
    log_warnings=False,
)


def cpu(fn, reps=args.reps):
    xs = []
    for _ in range(reps):
        t = time.process_time()
        out = fn()
        xs.append((time.process_time() - t) * 1e3)
    return statistics.median(xs), out


conv = workload.Conversation(1)
body = conv.request(args.k)
raw = json.dumps(body).encode()
res = {"json": args.json, "k": args.k, "body_json_kb": round(len(raw) / 1024)}


def _inline():
    pipeline = ConversionPipeline(**KW)
    return pipeline.convert_request(copy.deepcopy(body))


res["inline_read_write_ms"], _ = cpu(_inline)
job = {
    "kw": dict(KW),
    "body": body,
    "scope": ("p", "m"),
    "snapshot": {},
    "wire": "pickle",
}
res["worker_convert_job_ms"], out = cpu(lambda: cp.convert_job(job))
state, target = out["state"], out["target"]
res["target_json_kb"] = round(len(json.dumps(target)) / 1024)
for name, obj in (("body", body), ("target", target), ("state_with_ir", state)):
    blob = pickle.dumps(obj, protocol=5)
    res[f"{name}_pickle_kb"] = round(len(blob) / 1024)
    res[f"{name}_pickle_dumps_ms"], _ = cpu(lambda o=obj: pickle.dumps(o, protocol=5))
    res[f"{name}_pickle_loads_ms"], _ = cpu(lambda b=blob: pickle.loads(b))
    jb = json.dumps(obj).encode() if name != "state_with_ir" else None
    if jb is not None:
        res[f"{name}_json_dumps_ms"], _ = cpu(lambda o=obj: json.dumps(o).encode())
        res[f"{name}_json_loads_ms"], _ = cpu(lambda b=jb: json.loads(b))
# gateway-side IPC CPU for the three request wires
res["gateway_ipc_pickle_ms"] = round(
    res["body_pickle_dumps_ms"]
    + res["target_pickle_loads_ms"]
    + res["state_with_ir_pickle_loads_ms"],
    2,
)
res["gateway_ipc_json_in_ms"] = round(
    res["body_json_dumps_ms"]
    + res["target_pickle_loads_ms"]
    + res["state_with_ir_pickle_loads_ms"],
    2,
)
print(
    json.dumps(
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}
    )
)
