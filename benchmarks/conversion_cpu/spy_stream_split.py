"""Split a py-spy raw file into the streaming cost centres (see STREAM_RESULTS.md).

usage: spy_stream_split.py file.raw
Each stack that passes through a streaming frame is charged to the first cost
centre found scanning from the leaf upward.
"""

import collections
import re
import sys

MARKERS = (
    "_forward_stream_chunks",
    "_stream_event_generator",
    "_aiter_chunked",
    "StreamingResponse._write",
    "_write_chunk_frame",
)
CENTRES = (
    "wait_for",
    "Timeout",
    "create_task",
    "process_chunk",
    "_format_sse_messages",
    "raw_decode",
    "loads",
    "AsyncEventSource",
    "aiter_lines",
    "_aiter_chunked_frames",
    "_aiter_chunked",
    "_write_chunk_frame",
    "StreamingResponse._write",
    "_detect_stream",
    "stream_chunks",
    "_forward_stream_chunks",
    "readuntil",
    "readline",
    "drain",
    "readexactly",
)

total = streaming = 0
centre_n: collections.Counter[str] = collections.Counter()
chains: collections.Counter[str] = collections.Counter()
for line in open(sys.argv[1]):
    stack, n_text = line.rsplit(" ", 1)
    n = int(n_text)
    total += n
    frames = [re.sub(r":\d+\)$", ")", f) for f in stack.split(";")]
    if not any(m in f for f in frames for m in MARKERS):
        continue
    streaming += n
    key = None
    for f in reversed(frames):
        key = next((c for c in CENTRES if c in f), None)
        if key:
            break
    centre_n[key or "other"] += n
    chains[" <- ".join(x.split(" (")[0] for x in reversed(frames[-3:]))] += n
print(f"stream-related {100 * streaming / total:.1f}% of {total} samples")
for name, n in centre_n.most_common(18):
    print(f"{100 * n / total:5.1f}% total  {name}")
print("--- top leaf chains within stream stacks")
for name, n in chains.most_common(14):
    print(f"{100 * n / total:5.1f}% {name[:140]}")
