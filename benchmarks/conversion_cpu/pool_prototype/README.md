# Conversion process-pool prototype (inert evidence, not merged)

`conversion-pool-prototype.patch` is the request-only conversion offload that `POOL_RESULTS.md`
measured: `ConversionPipeline.export_request_state()` / `adopt_request_state()`, the bounded pool in
`proxy/conversion_pool.py` (`LLM_ROSETTA_CONVERSION_POOL=inline|thread[:N]|process:N`, default off),
its hook in `proxy/prepare.py`, and 10 unit tests.  It is kept as a patch so no module ships it.

Reproduce: `git apply benchmarks/conversion_cpu/pool_prototype/conversion-pool-prototype.patch`
on the master that contains it (checked against `7ffb98a0`), then `run_pool.sh` / `matrix_pool.sh`.
The measured recommendation (reject for now, reasons and reopen conditions) is in `POOL_RESULTS.md`.
Later work may revisit it with a smaller continuation state and serialized bytes returned from the
worker; those variants are not measured here.
