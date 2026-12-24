size quartile edges (bytes): [2317803, 2705295, 3000751]; reps: {'master': 5, 's3': 5}

| group | n | variant | CPU ms/req mean | p50 | p95 | net vs master (mean) | RSS end MB |
|---|---|---|---|---|---|---|---|
| all | 396 | master | 65.12 [60.23-66.90] | 62.51 [58.17-66.26] | 107.50 [96.43-111.95] |  | 1238 [1238-1238] |
| all | 396 | s3 | 50.11 [49.22-54.02] | 46.37 [45.53-49.86] | 86.43 [83.52-93.70] | -23.1% | 1241 [1241-1241] |
| size Q1 | 99 | master | 36.13 [33.96-36.67] | 27.83 [26.07-28.75] | 58.86 [57.77-66.54] |  |  |
| size Q1 | 99 | s3 | 33.68 [32.55-35.81] | 27.39 [26.95-29.68] | 59.54 [56.59-60.66] | -6.8% |  |
| size Q2 | 99 | master | 64.50 [58.57-66.11] | 60.39 [53.95-61.58] | 72.52 [67.35-92.16] |  |  |
| size Q2 | 99 | s3 | 46.36 [45.17-50.43] | 41.78 [39.94-44.38] | 60.88 [54.20-75.10] | -28.1% |  |
| size Q3 | 92 | master | 70.20 [66.05-73.72] | 69.07 [64.30-71.62] | 79.32 [73.29-87.45] |  |  |
| size Q3 | 92 | s3 | 52.07 [51.21-56.20] | 47.50 [46.43-51.28] | 65.13 [61.79-73.82] | -25.8% |  |
| size Q4 | 106 | master | 88.07 [81.26-91.32] | 78.87 [71.93-83.77] | 120.00 [105.04-138.41] |  |  |
| size Q4 | 106 | s3 | 68.18 [66.83-73.34] | 58.71 [56.70-66.08] | 124.26 [117.08-136.02] | -22.6% |  |
| pair messages->chat_completions | 396 | master | 65.12 [60.23-66.90] | 62.51 [58.17-66.26] | 107.50 [96.43-111.95] |  |  |
| pair messages->chat_completions | 396 | s3 | 50.11 [49.22-54.02] | 46.37 [45.53-49.86] | 86.43 [83.52-93.70] | -23.1% |  |
| messages->chat_completions, msgs 128-399 | 72 | master | 28.96 [28.01-29.70] | 26.89 [25.40-27.49] | 41.48 [35.53-47.75] |  |  |
| messages->chat_completions, msgs 128-399 | 72 | s3 | 28.10 [27.95-31.45] | 27.02 [26.26-29.20] | 40.86 [40.19-57.14] | -3.0% |  |
| messages->chat_completions, msgs >=400 | 324 | master | 73.19 [67.39-75.17] | 65.94 [60.02-68.00] | 109.66 [100.54-116.03] |  |  |
| messages->chat_completions, msgs >=400 | 324 | s3 | 55.03 [53.93-59.25] | 47.50 [46.34-51.10] | 89.66 [87.82-116.99] | -24.8% |  |

Output equivalence (per request digest vs master rep0):
  master: differing cells 0 of 1980; by pair {}
  s3: differing cells 0 of 1980; by pair {}
  conversion errors under master: {} (n=0)

S3 stats (rep0):
  eligible messages->chat 396; with >=128 msgs 396; hits 362
  reused fraction on hits: 0.99 [0.23-1.00]
  cache bytes 18837982 sessions 11 stats {'hit': 362, 'miss': 34, 'skip': 0, 'refused': 0, 'error': 0, 'evict': 0, 'msgs_reused': 302994}
  RSS base/end MB 1228/1241
  hits: 362 requests, CPU -20.2% vs master
  >=128 msgs without reuse: 34 requests, CPU +0.9% vs master
