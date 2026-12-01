# Contributing to LLM-Rosetta

Thanks for your interest in contributing! Full contributing documentation lives on ReadTheDocs:

- [Contributing Guide](https://llm-rosetta.readthedocs.io/en/latest/contributing/guide/) — getting started, branch naming, commit messages, PR workflow
- [Style Guide](https://llm-rosetta.readthedocs.io/en/latest/contributing/style-guide/) — code style, docstrings, naming conventions, tooling
- [Architecture Guide](https://llm-rosetta.readthedocs.io/en/latest/contributing/architecture/) — converter structure, ops modules, round-trip compatibility

## Design decisions

Standing choices that should not be reversed without a new decision record:

- **The gateway always converts through IR — including same-format routes.** Every request still converts through IR; no path skips it. `baseline` is the pipeline's diagnostic mode for surfacing translation problems **synchronously** (it shadows the IR path, and the fidelity checker diffs the two) — not a gateway or production path. `prefer_same_format` chooses only *which* upstream provider is used — it never bypasses IR. Rationale: [#577 (comment)](https://github.com/Oaklight/llm-rosetta/issues/577#issuecomment-5461182245).

## Quick Start

```bash
git clone https://github.com/Oaklight/llm-rosetta.git
cd llm-rosetta
pip install -e ".[all]"
pre-commit install
make test
make test-js   # admin UI: node --test over tests/js/ (skipped when node is absent)
make check-public-api  # public surface vs the latest stable tag
python scripts/dev/run_ty.py   # ty, same result as CI in any worktree (the pre-commit `ty` hook)
```

`ty` resolves imports through the active environment. An editable install that
points at another checkout (for example the main checkout, while you work in a
separate worktree) makes plain `ty check` type-check your tests against that
checkout's sources and report spurious diagnostics. `scripts/dev/run_ty.py`
puts this checkout's sources first, so the result matches CI. Do not commit
with `SKIP=ty`.

## Running the full suite on another machine

`make test` pins a core on your dev box for a couple of minutes. When you want
the full suite without that, `scripts/dev/rtest.sh` copies a worktree to a
remote host and runs pytest there:

```bash
RTEST_HOST=me@build-host scripts/dev/rtest.sh   # tests/, integration excluded
RTEST_HOST=me@build-host scripts/dev/rtest.sh tests/gateway -q --no-cov
```

| Variable | Meaning |
| --- | --- |
| `RTEST_HOST` | ssh destination. Required. |
| `RTEST_ROOT` | remote directory holding the trees (default `$HOME/.cache/rtest`) |
| `RTEST_PYTHON` | interpreter on that host (default `<RTEST_ROOT>/venv/bin/python`) |
| `RTEST_SSH_OPTS` | extra ssh options, passed through verbatim |

The file list comes from `git ls-files -co --exclude-standard`, so ignored
files stay home and a worktree's own ignore rules apply. Each tree syncs to
`<RTEST_ROOT>/<basename>-<path-hash>/`, so parallel sessions never share a
`--delete` target. The suite runs *inside that copy* — the `cd` in the command
below is what makes it exercise your working tree rather than whatever is
installed on the remote — and `--dry-run` shows exactly which tree that is:

```console
$ RTEST_HOST=me@build-host scripts/dev/rtest.sh --dry-run
host:    me@build-host
tree:    /src/llm-rosetta-myfeature
files:   1091
dest:    .cache/rtest/llm-rosetta-myfeature-1a2b3c4d
rsync:   git ls-files -z -co --exclude-standard | rsync -a --delete --from0 --files-from=- /src/llm-rosetta-myfeature/ me@build-host:.cache/rtest/llm-rosetta-myfeature-1a2b3c4d/
command: ssh me@build-host 'mkdir -p .cache/rtest/llm-rosetta-myfeature-1a2b3c4d && cd .cache/rtest/llm-rosetta-myfeature-1a2b3c4d && PYTHONPATH=packages/llm-rosetta-gateway/src:packages/llm-rosetta/src $HOME/.cache/rtest/venv/bin/python -m pytest tests/ --ignore=tests/integration -q'
```

Limits:

- The remote host needs the project's dependencies installed in
  `RTEST_PYTHON`; the script installs nothing.
- The docs worktrees are separate checkouts, so they only travel if they sit
  inside the synced tree.
- **Permissions are only as faithful as the remote account.** A host that runs
  the job as root (uid 0) ignores read-only directory modes, so a test that
  asserts a permission is refused can fail there and still pass locally —
  `tests/gateway/test_config_load_migrations.py::TestThePublicReader::test_a_read_only_directory_still_serves_the_migrated_document`
  is the known case. Treat a lone permission failure as environmental and
  re-check it on your own machine before chasing it.

## Public API changes

CI compares the public surface (`__all__` names and callable signatures) of the
latest stable `vX.Y.Z` tag with the working tree. Removing a name or parameter
fails the check.

Keep the old spelling as a deprecated alias until its removal window. If a
removal is intentional, record it with a reason in
`scripts/dev/public_api_allowlist.json`. Additions and optional parameters are
reported for information only.

## Retiring a provider, shim or model-type name

A renamed provider type, shim name or model type needs one row in
`packages/llm-rosetta/src/llm_rosetta/retired_names.py` (`RETIRED_NAMES`): the
old name, what it became, its kind, and the `shims.presets` key when a
standalone package now owns the shim. The table is an error table, not an
alias: the old name fails with a message that names the replacement instead of
"unknown type" or "no base_url configured".

Add the row in the same PR that renames. Never edit an existing row and never
give a retired name a new meaning. A replacement must not itself be retired.
`tests/test_retired_names.py` fails when a row forms a chain, and checks that
every row raises at the boundaries that read a name.  A retired name always
raises; there is no switch.

## Checking that a refactor is a pure move

A refactor that only moves code (splitting a module, relocating methods into
mixins) should change no definition. A reviewer cannot see a dropped
`@classmethod` in a large move, so compare the two sides by AST:

```bash
python scripts/dev/check_move.py origin/master          # head defaults to HEAD
python scripts/dev/check_move.py origin/master --markdown   # paste into the PR body
```

The tool compares every function, method, class and class-level assignment of
the changed files by qualified name (and by bare name when a method changes
class), including decorators, arguments, annotations, body and docstring.
Comments and formatting are ignored. It exits nonzero on a def that is
`missing` or `moved-with-diff`. It also fails on a changed census of
`@staticmethod`, `@classmethod` and `@property` decorators over the changed
files (only defs matched between base and head count, so a split that adds a
decorated helper passes, while a decorator dropped from a moved def fails), and
on `undefined-global`: a moved function that reads a module-level
name (a lost `logger` or constant) its new module does not define. Added
`if TYPE_CHECKING:` stubs, a module-level import of a name that used to be
imported inside the function, and `getLogger(__name__)` becoming
`getLogger("<old module name>")` are reported but do not fail.

Record an intended difference with a reason in a file of
`path::qualified.name  reason` lines and pass it with `--allow FILE`. The path
is the repo-relative file of the def; for a def that moved between files, the
head or the base path both work. Use `undefined-global:<head path>::<name>` and
`decorator-census:<decorator>` for those two checks, with the decorator name
as the report prints it in `(allow entry: ...)`, for example
`decorator-census:property` (`decorator-census:@property` is accepted too); the
census counts across all files, so that entry is not tied to a path. A bare `qualified.name` is
rejected, because it would excuse the name in every file. The `Pure move` workflow runs the same
check on pull requests labelled `pure-move` (not on `refactor(` titles: a refactor
is often not a pure move), including
when the label is added or removed after the PR was opened. The label is created
once with `gh label create pure-move --color 57606A --description "PR only moves code; runs the pure-move CI check"`. It reads
`.github/pure-move-allow.txt` from the **base branch**, so a PR cannot exempt
itself: land the allow-file entry first, in its own reviewed change.

## Pull requests

Every PR uses `.github/pull_request_template.md`. The rules below decide how
much review a PR needs and in what order PRs merge.

### Review tiers

Tick one risk tier in the template. When a PR spans tiers, it takes the
highest.

| Tier | Typical change | Review |
| --- | --- | --- |
| Pure move | Code moves with no logic edit | One reviewer checks only that the mechanical proof is credible. CI green plus the proof can merge. |
| Boundary or contract change | Imports, public API, config schema, wire format | One reviewer plus the maintainer. |
| Runtime-behaviour change | Logic that runs differently after the PR | One or two reviewers who read the logic. |
| Security-relevant | Auth, keys, credentials, sanitizing, network exposure | Always reviewed, ideally by someone other than the author's usual reviewer. |

For a pure move, state the mechanical proof in the template: the move-check
summary (`scripts/dev/check_move.py`) and a clean `ty` run
(`python scripts/dev/run_ty.py`; CI runs `ty` with zero diagnostics on `master`).
Give the equivalent evidence by hand only where a tool cannot run.

### Who reviews what

Reviewer assignment follows the path, not the author's choice. The repository
has no `CODEOWNERS` file, because the area-to-person split cannot be verified
from the repository. Until it can, ask the maintainer (`@Oaklight`) to assign
the reviewer for the area:

| Paths | Area |
| --- | --- |
| `packages/llm-rosetta/src/llm_rosetta/{converters,formats,ir,types,pipeline}/` | Conversion: converters, format catalog, IR |
| `packages/llm-rosetta/src/llm_rosetta/shims/` and `llm_rosetta_gateway/shims/` | Shims and external shim sources |
| `packages/llm-rosetta-gateway/src/llm_rosetta_gateway/{app,proxy,routing,pipelines,transport}/` | Gateway request path |
| `packages/llm-rosetta-gateway/src/llm_rosetta_gateway/{auth.py,keystore.py,middleware,quota}/` | Security-relevant: credentials, auth, rotation |
| `packages/llm-rosetta-gateway/src/llm_rosetta_gateway/{admin,observability,ops,jobs,maintenance,config}/` | Gateway operations, admin, telemetry, config |
| `.github/`, `scripts/`, `Makefile`, `docker/`, `pyproject.toml` | Build, CI, tooling |

### Series and overlap

Before you open a PR, run the overlap check:

```bash
python scripts/dev/pr_overlap.py            # current branch against origin/master
python scripts/dev/pr_overlap.py --local    # also other local branches
python scripts/dev/pr_overlap.py --fail-on-overlap   # gate: 1 overlap, 2 unverified
```

It lists every open PR that touches the same files, and leaves out the PR of
the branch itself (matched by branch name, by head commit, or by
`$GITHUB_HEAD_REF`), so `--head HEAD` or a SHA works in a detached checkout. It
needs the `gh` CLI and exits 0 unless you pass `--fail-on-overlap`. That gate
exits 1 on overlap and 2 when the check could not complete (`gh` missing or
failing, bad output, or 200 open PRs so the list may be truncated); a gate does
not pass on a check that did not finish.

If a PR overlaps, merge a series one PR at a time and rebase the rest after
each merge.

### One PR per piece of work

- One PR is one coherent piece of work: the whole change that makes one goal
  true. Do not slice it by item, format, step or file; a reviewer reads the
  change in one place. Separate the commits by concern inside the PR so the
  review can follow it.
- A change that only moves code stays apart from logic changes, because the
  mechanical check proves a move only when nothing else changes.
- Work that continues a PR that is not merged yet is commits on its branch, not
  a new PR. Follow-on mechanical edits (allowlist regeneration, doc touch-ups)
  go after the PR they depend on and are not independent PRs.
- Work with a different goal and no shared files is a separate PR.

### Requesting review

Request review only after CI is fully green. Do not skip the `ty` hook: it
passes on `master`, so a failure is a real diagnostic or a local environment
that does not match CI (use `python scripts/dev/run_ty.py`). If you skipped any
hook, name it and the reason in the template.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
