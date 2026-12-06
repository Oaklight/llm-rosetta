# Resource bridge transport

Status: implemented transport slice (job execution is deployment-provided).
Task T74. Base: `origin/master` `66ab5f9f`.

This document describes `llm-rosetta-gateway resource-bridge`, the process
that turns a Mansio `resource.request` into a durable entry in the gateway job
manager and publishes the terminal `resource.result`. It is the transport half
of the resource bridge design owned by Mansio (`design/RESOURCE_BRIDGE.md` in
the Mansio repository); the envelope, not the job state, crosses the boundary.

## What the bridge owns

| Concern | Owner |
| --- | --- |
| Job status, attempts, lease, progress, result, cancel flag | `llm_rosetta_gateway.jobs` (`JobStore`, `JobManager`) |
| Message storage, channel/DM delivery, cursors | Mansio server and `mansio_client` |
| Envelope validation, the `(requester, job_id)` dedupe rule, result publication | This bridge |
| What a resource *does* (tool call, board call, HPC submission) | A handler registered with `--handler` |

The bridge does not keep a job table. The durable association is the job row
itself: `Job.payload` carries `requester`, `job_id`, `correlation`,
`reply_to`, `request_msg_id`, `params`/`params_ref`, and `dedupe_key` is
`resource:<requester>:<job_id>`. `JobStore.get_by_dedupe_key` resolves the
envelope key to the store id that `JobManager.cancel` needs.

## Flow

```
requester ── resource.request ──► channel or directed DM
                                      │
                              bridge reads with a durable cursor
                                      │
                              find_by_dedupe_key(key)
                                      │ miss
                              JobManager.enqueue("resource.<resource>", …)
                                      │
                              publish status=running (manager_job_id)
                                      │
                    handler runs ─────┴──► terminal row in JobStore
                                      │
                              bridge sweep sees the terminal
                                      │
requester ◄── resource.result ── reply_to directed DM
```

The `resource` field chooses the kind (`resource.tool`, `resource.board`,
`resource.hpc`) and the lane (`sqlite` for tool/board, `network` for hpc). The
lane mapping is configurable in code through `BridgeConfig.lane_by_resource`;
the CLI uses that default.

## Idempotency

`(requester, job_id)` is the logical identity. Before submitting, the bridge
calls `find_by_dedupe_key("resource:<requester>:<job_id>")`. A hit is reused,
active or terminal, so:

- a replayed message (crash between handling and cursor save) does not submit
  twice;
- a second bridge instance or a restart does not submit twice;
- a duplicate envelope with the same key is the same job.

If two processes race between the lookup and the insert, the store's partial
unique index keeps one active row; the loser catches the insert failure and
re-reads the key.

Result delivery is **at-least-once**. `ResourceManager.publish_terminal`
suppresses a duplicate attempt inside one bridge instance. After a restart, a
terminal inside `--republish-window` is republished once; the Mansio consumer's
documented rule (highest attempt, then the message-id tie-break) absorbs that
replay. A crash after publish but before the cursor save therefore duplicates a
result instead of losing it.

## Cancel

A `status=cancel` request carries the envelope key, never the store id. The
bridge resolves it with `get_by_dedupe_key`, checks
`Job.payload["requester"] == sender`, and calls `JobManager.cancel(job.id)`.

- A queued job becomes `cancelled` immediately and the bridge publishes the
  terminal in the same cycle.
- A running job records `cancel_requested`; the handler stops at its next
  checkpoint. The bridge publishes the terminal the store records, not a
  guessed one.
- An unknown key is logged and ignored. There is nothing to cancel, and a
  synthetic failure would name a manager job that never existed.

## Timeout

`params.deadline_at` (ISO 8601) is stored in the job payload. Without it the
bridge applies `--job-timeout` seconds from `Job.created_at`. A passed deadline
requests cancellation through the same path as an explicit cancel. A running
job that does not check its checkpoint still ends through the job manager's
lease recovery; the bridge publishes whatever terminal the store settles.

## Configuration

Environment (all optional except the first three):

| Variable | Meaning |
| --- | --- |
| `MANSIO_URL` / `--url` | Mansio base URL |
| `MANSIO_USER_ID` / `--user-id` | This bridge's user id (the hub) |
| `MANSIO_TOKEN` / `--token` | **Privileged** token; a result names the requester |
| `MANSIO_SESSION_ID` / `--session-id` | Session used for directed DMs |
| `MANSIO_RESOURCE_BRIDGE_STATE_DIR` | Durable read-position directory |
| `MANSIO_RESOURCE_BRIDGE_DATA_DIR` | Job-manager SQLite directory |

```bash
pip install llm-rosetta-gateway
pip install -e /path/to/mansio/packages/mansio-client   # not on PyPI yet
llm-rosetta-gateway resource-bridge \
  --channel resources \
  --start-from oldest          # replay pending requests; omit to start at newest
```

The token must be a supertoken: a `USER` token's `metadata.requester` is bound
to that user by the server, and the bridge answers other users.

`--channel` is repeatable. `--dm-with PEER` adds that peer's user-level DM and,
with `--session-id`, the directed DM addressed to this bridge's session.
`--handler MODULE:ATTR` registers a mapping of job kind to async handler; the
built-in handlers fail a job with a clear "no handler installed" error, which
becomes a `failed` result.

`--once` runs one read/sweep cycle and exits. The state file is
`<state-dir>/cursor-state.json`, mode `0600`; the state directory must be owned
by the running user and not writable by group or other.

## Cold start

`--start-from newest` (the default) records the newest message in each channel
without processing history. `--start-from oldest` replays history; the
dedupe lookup makes the replay safe. Use `oldest` after a bridge outage if
requests may have arrived while it was down.

## Known gaps

- **No transactional outbox.** Current `JobManager` has no `on_recover` hook,
  so the bridge polls the store for terminal rows. A crash between the
  terminal transition and the publish is covered by the restart republish
  window, not by a transactional intent. A future `on_recover`/outbox would
  make the crash window zero.
- **One bridge per store.** The job manager's instance lock already refuses a
  second process on the same database; the bridge has no additional leader
  election.
- **DM peers are configuration, not discovery.** The bridge reads the peers
  named by `--dm-with`; it does not enumerate DM channels.
- **Handlers are out of scope.** The transport is complete; a deployment must
  supply `resource.tool` / `resource.board` / `resource.hpc` handlers that
  know how to call the actual backend.
- **A cancel for an unknown key publishes nothing.** This is deliberate: an
  honest "no such job" is not a terminal state of a job that never existed.

## Tests

```bash
# pure modules
python -m pytest tests/gateway/resource_bridge/test_envelope.py \
  tests/gateway/resource_bridge/test_cursors.py -q

# live throwaway Mansio + fake JobManager
PYTHONPATH=<mansio core/server/client src> \
python -m pytest tests/gateway/resource_bridge/test_bridge.py -q

# the real JobManager adapter is covered by test_bridge.py too
python -m pytest tests/gateway/jobs/test_worker.py -q
```

The live tests start an in-process HTTP server with a `MemoryBackend` on an
ephemeral port. They never touch a production Mansio, a production job store,
or the development server on port 8742.
