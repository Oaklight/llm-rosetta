size quartile edges (bytes): [31215, 191666, 1618981]; reps: {'master': 5, 'pyjson': 5, 's3': 5}

| group | n | variant | CPU ms/req mean | p50 | p95 | net vs master (mean) | RSS end MB |
|---|---|---|---|---|---|---|---|
| all | 173 | master | 39.90 [38.71-41.97] | 7.99 [7.68-8.29] | 162.77 [158.80-184.85] |  | 245 [243-245] |
| all | 173 | pyjson | 139.71 [137.37-140.89] | 27.65 [27.51-29.21] | 493.92 [463.83-498.78] | +250.1% | 266 [242-266] |
| all | 173 | s3 | 38.52 [37.66-39.71] | 8.15 [7.73-8.27] | 164.54 [158.62-177.54] | -3.5% | 247 [243-266] |
| size Q1 | 43 | master | 0.86 [0.85-0.93] | 0.63 [0.57-0.67] | 1.65 [1.63-1.87] |  |  |
| size Q1 | 43 | pyjson | 1.50 [1.43-1.55] | 0.81 [0.79-0.85] | 5.38 [4.96-5.56] | +74.5% |  |
| size Q1 | 43 | s3 | 0.84 [0.78-0.86] | 0.63 [0.59-0.69] | 1.67 [1.58-1.98] | -1.7% |  |
| size Q2 | 33 | master | 4.03 [3.88-4.06] | 3.23 [3.11-3.60] | 7.99 [7.68-8.29] |  |  |
| size Q2 | 33 | pyjson | 15.51 [14.93-15.61] | 12.85 [12.10-13.65] | 25.87 [25.12-27.54] | +285.1% |  |
| size Q2 | 33 | s3 | 4.09 [4.00-4.12] | 3.14 [3.06-3.52] | 8.15 [7.73-8.27] | +1.5% |  |
| size Q3 | 53 | master | 35.72 [34.57-39.26] | 19.61 [19.14-20.71] | 122.49 [115.18-124.05] |  |  |
| size Q3 | 53 | pyjson | 110.46 [107.88-114.33] | 62.04 [59.97-66.63] | 318.18 [294.73-333.14] | +209.3% |  |
| size Q3 | 53 | s3 | 36.68 [36.32-37.61] | 21.05 [19.86-21.89] | 123.62 [119.04-127.15] | +2.7% |  |
| size Q4 | 44 | master | 109.13 [106.41-113.78] | 79.18 [76.31-83.76] | 223.34 [214.64-230.22] |  |  |
| size Q4 | 44 | pyjson | 401.23 [397.18-407.82] | 389.91 [366.95-402.46] | 610.37 [604.32-641.59] | +267.7% |  |
| size Q4 | 44 | s3 | 103.69 [100.11-106.97] | 73.24 [68.98-73.76] | 215.65 [210.55-223.24] | -5.0% |  |
| pair chat_completions->google_generate | 2 | master | 0.67 [0.62-0.97] | 0.48 [0.46-0.73] | 0.86 [0.77-1.20] |  |  |
| pair chat_completions->google_generate | 2 | pyjson | 0.68 [0.65-1.08] | 0.53 [0.50-0.84] | 0.84 [0.79-1.33] | +1.9% |  |
| pair chat_completions->google_generate | 2 | s3 | 0.69 [0.61-0.80] | 0.51 [0.45-0.57] | 0.81 [0.77-1.08] | +2.9% |  |
| pair chat_completions->messages | 12 | master | 0.54 [0.52-0.59] | 0.51 [0.46-0.52] | 0.74 [0.68-0.96] |  |  |
| pair chat_completions->messages | 12 | pyjson | 0.67 [0.64-0.69] | 0.61 [0.56-0.63] | 0.92 [0.87-0.94] | +23.5% |  |
| pair chat_completions->messages | 12 | s3 | 0.56 [0.54-0.74] | 0.55 [0.52-0.55] | 0.71 [0.66-0.76] | +3.8% |  |
| pair chat_completions->open_responses | 3 | master | 0.51 [0.46-0.52] | 0.44 [0.41-0.48] | 0.67 [0.63-0.72] |  |  |
| pair chat_completions->open_responses | 3 | pyjson | 0.58 [0.54-0.61] | 0.48 [0.46-0.52] | 0.81 [0.74-0.83] | +13.7% |  |
| pair chat_completions->open_responses | 3 | s3 | 0.51 [0.49-0.56] | 0.46 [0.41-0.53] | 0.69 [0.63-0.76] | +0.6% |  |
| pair google_generate->chat_completions | 12 | master | 1.54 [1.45-1.71] | 1.56 [1.51-1.72] | 2.62 [2.57-3.03] |  |  |
| pair google_generate->chat_completions | 12 | pyjson | 4.58 [4.18-4.78] | 5.70 [5.18-5.84] | 7.61 [7.00-8.00] | +197.4% |  |
| pair google_generate->chat_completions | 12 | s3 | 1.52 [1.48-1.84] | 1.65 [1.56-1.98] | 2.61 [2.52-3.54] | -1.4% |  |
| pair google_generate->messages | 3 | master | 2.19 [2.09-2.33] | 1.58 [1.47-1.67] | 4.31 [4.07-4.60] |  |  |
| pair google_generate->messages | 3 | pyjson | 5.28 [4.98-5.63] | 1.69 [1.60-1.85] | 13.48 [12.58-14.18] | +141.3% |  |
| pair google_generate->messages | 3 | s3 | 2.28 [2.15-2.35] | 1.67 [1.55-1.77] | 4.42 [4.23-4.64] | +4.5% |  |
| pair google_interactions->chat_completions | 1 | master | 0.68 [0.62-1.04] | 0.68 [0.62-1.04] | 0.68 [0.62-1.04] |  |  |
| pair google_interactions->chat_completions | 1 | pyjson | 0.74 [0.70-0.78] | 0.74 [0.70-0.78] | 0.74 [0.70-0.78] | +8.8% |  |
| pair google_interactions->chat_completions | 1 | s3 | 0.67 [0.63-0.72] | 0.67 [0.63-0.72] | 0.67 [0.63-0.72] | -0.7% |  |
| pair messages->chat_completions | 119 | master | 55.64 [54.01-58.68] | 32.13 [31.24-33.24] | 180.11 [174.83-189.23] |  |  |
| pair messages->chat_completions | 119 | pyjson | 195.44 [192.74-197.56] | 133.16 [127.53-137.28] | 526.22 [523.10-534.24] | +251.3% |  |
| pair messages->chat_completions | 119 | s3 | 53.67 [52.34-55.33] | 31.43 [30.98-33.33] | 184.65 [173.43-190.75] | -3.5% |  |
| pair messages->open_responses | 12 | master | 5.13 [4.92-5.13] | 4.71 [4.57-5.02] | 7.99 [7.68-8.29] |  |  |
| pair messages->open_responses | 12 | pyjson | 21.05 [19.71-22.92] | 17.87 [17.07-19.55] | 34.30 [32.19-36.84] | +310.3% |  |
| pair messages->open_responses | 12 | s3 | 5.14 [4.95-5.39] | 4.59 [4.47-5.05] | 8.15 [7.73-9.43] | +0.3% |  |
| pair open_responses->chat_completions | 9 | master | 19.82 [19.65-20.56] | 9.63 [8.99-10.16] | 117.93 [115.18-123.52] |  |  |
| pair open_responses->chat_completions | 9 | pyjson | 61.08 [56.52-62.48] | 44.91 [40.06-45.09] | 318.18 [294.73-333.14] | +208.1% |  |
| pair open_responses->chat_completions | 9 | s3 | 20.72 [19.96-20.82] | 9.65 [9.36-10.53] | 122.65 [119.04-126.27] | +4.5% |  |
| messages->chat_completions, msgs <128 | 62 | master | 13.50 [12.96-14.27] | 4.99 [4.93-5.19] | 50.34 [48.92-52.40] |  |  |
| messages->chat_completions, msgs <128 | 62 | pyjson | 46.16 [44.94-46.54] | 25.48 [23.57-27.23] | 139.02 [132.78-145.59] | +241.9% |  |
| messages->chat_completions, msgs <128 | 62 | s3 | 13.43 [13.11-13.55] | 5.10 [5.03-5.22] | 51.20 [47.02-53.20] | -0.5% |  |
| messages->chat_completions, msgs 128-399 | 15 | master | 63.93 [62.59-72.15] | 59.50 [57.57-61.10] | 109.66 [107.06-122.49] |  |  |
| messages->chat_completions, msgs 128-399 | 15 | pyjson | 212.79 [204.19-217.31] | 177.10 [167.88-181.03] | 354.26 [332.67-367.49] | +232.8% |  |
| messages->chat_completions, msgs 128-399 | 15 | s3 | 68.02 [67.35-69.43] | 64.13 [60.52-66.36] | 117.55 [112.04-118.76] | +6.4% |  |
| messages->chat_completions, msgs >=400 | 42 | master | 114.28 [111.05-119.42] | 79.47 [76.32-85.45] | 223.34 [214.64-230.22] |  |  |
| messages->chat_completions, msgs >=400 | 42 | pyjson | 409.99 [406.13-415.61] | 386.49 [365.74-401.22] | 610.37 [604.32-641.59] | +258.8% |  |
| messages->chat_completions, msgs >=400 | 42 | s3 | 108.12 [104.66-112.15] | 74.95 [72.92-79.33] | 215.65 [210.55-223.24] | -5.4% |  |

Output equivalence (per request digest vs master rep0):
  master: differing cells 0 of 865; by pair {}
  pyjson: differing cells 0 of 865; by pair {}
  s3: differing cells 0 of 865; by pair {}
  conversion errors under master: {'ConversionError': 1} (n=1)

S3 stats (rep0):
  eligible messages->chat 119; with >=128 msgs 57; hits 18
  reused fraction on hits: 0.99 [0.23-1.00]
  cache bytes 8399946 sessions 11 stats {'hit': 18, 'miss': 26, 'skip': 75, 'evict': 0, 'msgs_reused': 15414}
  RSS base/end MB 199/266
  hits: 18 requests, CPU -21.2% vs master
  >=128 msgs without reuse: 39 requests, CPU +0.0% vs master
