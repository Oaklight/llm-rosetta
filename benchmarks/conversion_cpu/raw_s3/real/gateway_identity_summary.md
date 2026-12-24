Sequential replay through the gateway, `server.prefix_cache` off vs on, fake upstream keeping the sha1 of every body it receives (counts only; no content).

| replay | upstream bodies off / on | equal | differing | prefix cache counters (on): hit / miss / skip / error |
|---|---|---|---|---|
| recorded bodies, messages -> chat_completions, ts order | 118 / 118 | yes | 0 | 18 / 40 / 57 / 1 |
| recorded bodies + one edited variant each (tool renamed, old message edited, cache_control moved, compacted, system changed, option changed) after every long body | 458 / 458 | yes | 0 | 0 / 387 / 74 / 7 (each variant replaces the cursor; correctness run) |
| recorded bodies, then each session's last long body re-sent between its six variants (cursor primed) | 261 / 261 | yes | 0 | 39 / 158 / 61 / 1 |
| last 9 valid prefixes of each long recorded body as consecutive turns (derived), 11 sessions | 396 / 396 | yes | 0 | 362 / 34 / 0 / 0 |

"error" counts conversions that raised `ConversionError` (the one recorded body that cannot be converted, and its variants); they take the ordinary path and fail as they do with the setting off (HTTP 400 in both modes).
Gateway CPU per request, sequential, off -> on: recorded order 72.1 -> 70.9 ms; consecutive turns 105.6 -> 84.4 ms (-20%).
