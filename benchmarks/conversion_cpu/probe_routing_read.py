"""P1 probe: cost of the routing-facts read, and whether its IR equals the pipeline's.

The gateway reads the body into IR twice for a capability-declaring model: once
for the routing facts (a converter with no context) and once inside
``ConversionPipeline.read_request`` (a context carrying the target's options).
Prints the mean CPU of each read and whether the two IRs are equal.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import workload  # noqa: E402

from llm_rosetta import ConversionPipeline  # noqa: E402
from llm_rosetta.api import get_converter_class  # noqa: E402

target = sys.argv[1] if len(sys.argv) > 1 else "chat_completions"
conv = workload.Conversation(1)
facts_ms, pipe_ms, equal = [], [], []
for k in range(201, 241):
    raw = json.dumps(conv.request(k)).encode()
    body = json.loads(raw)
    t0 = time.process_time()
    ir_a = get_converter_class("llm", "messages")().request_from_provider(body)
    t1 = time.process_time()
    pipe = ConversionPipeline(
        "messages", target, upstream_model="m", log_warnings=False
    )
    ir_b = pipe.read_request(json.loads(raw))
    t2 = time.process_time()
    facts_ms.append((t1 - t0) * 1e3)
    pipe_ms.append((t2 - t1) * 1e3)
    equal.append(ir_a == ir_b)
print(
    json.dumps(
        {
            "target": target,
            "facts_read_ms": round(statistics.mean(facts_ms[5:]), 2),
            "pipeline_read_ms": round(statistics.mean(pipe_ms[5:]), 2),
            "irs_equal": all(equal),
        }
    )
)
