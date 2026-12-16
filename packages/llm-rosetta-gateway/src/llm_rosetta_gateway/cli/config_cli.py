"""Machine-readable ``gateway config`` subcommands.

Two verbs under ``llm-rosetta gateway config``:

* ``show`` — read the on-disk document (raw, with migrations applied but
  without env expansion) plus a derived ``references`` block and provider
  state paths.
* ``apply`` — merge a JSON patch into the document, validate, acquire the
  config lock and atomically write.  One writer; admin and ``configure``
  share the same lock, so ext and the panel cannot race.

``show --json`` returns one object:

* ``path`` — the resolved config path.
* ``schema_version`` — the gateway's current config schema version (the
  highest schema this release knows).  It is reported even when no config
  file exists, without creating one; ``document.config_version`` carries the
  document's own declaration, which may be newer when a future-version file
  is served unchanged.
* ``migration_pending`` — whether a load-time migration would rewrite the
  file on disk; the printed document is the migrated one either way.
* ``document`` — the raw document.
* ``providers`` / ``models`` — the top-level sections, filtered by ``--filter``.
* ``references`` — the model/provider graph from ``config.references``:
  ``model_to_providers`` and ``provider_to_models`` (provider names),
  ``model_lanes`` (each lane's ``provider`` and ``upstream_model``) and
  ``routing_rules`` (each ``routing.rules`` target as
  ``{"action": "use" | "pause", "provider": name}``).  With ``--filter`` a
  model stays when its name or a provider it references matches the prefix;
  its lanes and rules stay whole.
* ``provider_state`` — per configured provider, the resolved ``auth_state_dir``
  the gateway owns for it (``config.providers.managed_auth_state_dir``),
  computed from the document's ``server.data_dir`` (with ``${ENV}``
  placeholders expanded as the loader does) and the resolved config path.
  Flat ``providers`` entries and the runtime ids compiled from
  ``provider_groups`` are listed; every channel of a group shares the group's
  directory (the group id is its credential scope).  No credential values are
  included.  With ``--filter`` only matching providers are listed.

Neither verb migrates a file on the side.  A document a load-time step would
change is read with the migration write-back deferred, so reading never
rewrites the operator's file (and never drops its comments); ``show`` says the
document it printed is ahead of the file, and ``apply`` refuses and points at
``llm-rosetta gateway migrate``.
"""

from __future__ import annotations

import argparse
import copy
import json
import locale
import sys
from collections.abc import Sequence
from typing import Any

from ._audit import commit_draft
from ..config.audit import ConfigAuditError
from ..config.edit import ConfigConflict, ConfigDraft, ConfigEditError
from ..config.groups import parse_provider_groups
from ..config.io import _substitute_env_vars
from ..config.migrate.migrations import CURRENT_VERSION
from ..config.patch import apply_patch
from ..config.providers import managed_auth_state_dir
from ..config.references import document_references
from ..config.settings import resolve_data_dir


def _lang() -> str:
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass
    tag, _ = locale.getlocale(locale.LC_MESSAGES)
    import os

    for key in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        tag2 = os.environ.get(key)
        if tag2:
            return "zh" if tag2.split("_")[0].split(".")[0].lower() == "zh" else "en"
    return "zh" if tag and tag.split("_")[0].lower() == "zh" else "en"


def _t(zh: str, en: str) -> str:
    return zh if _lang() == "zh" else en


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-rosetta gateway config")
    sub = parser.add_subparsers(dest="op")
    show = sub.add_parser("show", help="Print config and derived references")
    show.add_argument("--config", "-c", default=None, dest="config")
    show.add_argument("--json", action="store_true")
    show.add_argument(
        "--filter", default=None, help="Only entries whose name has this prefix"
    )
    apply = sub.add_parser("apply", help="Merge a JSON patch into the config")
    apply.add_argument("--config", "-c", default=None, dest="config")
    apply.add_argument("--json", action="store_true")
    apply.add_argument("--dry-run", action="store_true")
    apply.add_argument(
        "--file", "-f", default=None, help="Patch JSON file (default: stdin)"
    )
    apply.add_argument(
        "--replace",
        action="store_true",
        help="Replace the file with the patch merged onto an empty document "
        "(providers, models and server start empty; any other top-level key "
        "the patch omits is dropped)",
    )
    return parser


def _filter_keys(mapping: dict[str, Any], prefix: str | None) -> dict[str, Any]:
    if not prefix:
        return mapping
    return {k: v for k, v in mapping.items() if k.startswith(prefix)}


def _provider_state(
    document: dict[str, Any], config_path: str, prefix: str | None
) -> dict[str, Any]:
    """Return each configured provider's resolved auth state directory.

    The location follows ``config.providers.managed_auth_state_dir``: the
    document's ``server.data_dir`` (expanded the way the loader expands it,
    anchored beside *config_path* when relative, or the gateway default data
    directory when unset), then ``shim-auth/<scope>``.  A flat provider is its
    own scope; the channels of a ``provider_groups`` entry share the group id
    as their credential scope and directory.  Only the path is exposed, never
    a credential.
    """
    providers = document.get("providers") or {}
    if not isinstance(providers, dict):
        providers = {}
    server = document.get("server") or {}
    if not isinstance(server, dict):
        server = {}
    configured = server.get("data_dir")
    if isinstance(configured, str) and configured:
        configured = _substitute_env_vars(configured)
    else:
        configured = None
    data_dir = resolve_data_dir(configured, config_path)
    scopes: dict[str, str] = {name: name for name in providers}
    try:
        compilation = parse_provider_groups(document.get("provider_groups"), providers)
    except ValueError:
        # An invalid group is reported by validation; show still lists every
        # flat provider it can resolve.
        compilation = None
    if compilation is not None:
        for runtime_id in compilation.runtime_entries():
            scopes.setdefault(
                runtime_id, compilation.scope_of.get(runtime_id, runtime_id)
            )
    state: dict[str, Any] = {}
    for name, scope in scopes.items():
        if prefix and not name.startswith(prefix):
            continue
        state[name] = {"auth_state_dir": managed_auth_state_dir(scope, data_dir)}
    return state


def _load(path: str | None, *, as_json: bool = False) -> ConfigDraft | None:
    """Load a draft, or report the gateway's own complaint and return None.

    The load-time migration write-back is deferred: these verbs never rewrite
    a file they were only asked to read or to patch.  A draft whose document a
    step would change reports it through ``migration_pending``.
    """
    try:
        return ConfigDraft.load(path, defer_migration_write=True)
    except (ConfigEditError, ValueError, OSError) as exc:
        message = _t(f"无法读取配置: {exc}", f"cannot read the config: {exc}")
        if as_json:
            # A machine caller gets the same shape as every other refusal.
            print(
                json.dumps(
                    {
                        "ok": False,
                        "path": path,
                        "code": "unreadable",
                        "errors": [message],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
        else:
            print(f"error: {message}", file=sys.stderr)
        return None


def _migration_hint(path: str) -> str:
    """What to tell an operator whose file a load-time step would rewrite."""
    return _t(
        f"{path} 落后于当前配置结构: gateway 的 load-time 迁移会改写该文件（注释不保留）。"
        "本命令不会写盘。请先运行 `llm-rosetta gateway migrate --check` 查看待处理项，"
        "启动一次 gateway 让它完成这些迁移，然后重试。",
        f"{path} is behind the current config structure: the gateway's load-time "
        "migration would rewrite it (comments are not kept). This command does "
        "not write. Run `llm-rosetta gateway migrate --check` to see what is "
        "pending, start the gateway once so it applies those steps, then retry.",
    )


def _fresh_draft(path: str | None) -> ConfigDraft:
    """An empty draft for *path*, keeping the file's bytes for the conflict check."""
    import os

    from ..config.edit import default_config_path
    from ..config.loader import discover_config

    resolved = discover_config(path) or path or default_config_path()
    resolved = os.path.abspath(os.path.expanduser(resolved))
    text: str | None = None
    try:
        with open(resolved, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        text = None
    # Two independent skeletons: ``ConfigDraft.changed`` compares the
    # document with its original, and a shallow copy would share the section
    # dicts between them, so every in-place merge would look like no change
    # and ``commit`` would report success without writing.
    skeleton: dict[str, Any] = {"providers": {}, "models": {}, "server": {}}
    return ConfigDraft(
        path=resolved,
        data=copy.deepcopy(skeleton),
        original=copy.deepcopy(skeleton),
        _initial_text=text,
        _existed=os.path.isfile(resolved),
    )


def _do_show(args: argparse.Namespace) -> int:
    draft = _load(args.config, as_json=args.json)
    if draft is None:
        return 2
    doc = draft.data
    refs = document_references(doc, args.filter)
    provider_state = _provider_state(doc, draft.path, args.filter)
    pending = draft.migration_pending
    if pending:
        # The document printed is the migrated one; the file is not touched.
        print(f"note: {_migration_hint(draft.path)}", file=sys.stderr)
    if args.json:
        provs = doc.get("providers") or {}
        models = doc.get("models") or {}
        if args.filter:
            provs = _filter_keys(provs, args.filter)
            models = _filter_keys(models, args.filter)
        print(
            json.dumps(
                {
                    "path": draft.path,
                    "schema_version": CURRENT_VERSION,
                    "migration_pending": pending,
                    "document": doc,
                    "providers": provs,
                    "models": models,
                    "references": refs,
                    "provider_state": provider_state,
                },
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    print(draft.path)
    print(f"providers: {list((doc.get('providers') or {}).keys())}")
    print(f"models: {list((doc.get('models') or {}).keys())}")
    return 0


def _refuse_pending_migration(draft: ConfigDraft, *, as_json: bool) -> int | None:
    """Exit 2 when the file a load-time step would rewrite was asked to change.

    Writing now would carry the migration out as a side effect of an unrelated
    patch, and the rewrite drops the operator's comments.  Migrating is the
    operator's decision, not this verb's.

    Returns:
        The exit code to return, or ``None`` when the draft may be patched.
    """
    if not draft.migration_pending:
        return None
    message = _migration_hint(draft.path)
    if as_json:
        print(
            json.dumps(
                {
                    "ok": False,
                    "path": draft.path,
                    "code": "needs-migration",
                    "errors": [message],
                },
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
    else:
        print(f"error: {message}", file=sys.stderr)
    return 2


def _commit_failure(path: str, exc: ConfigEditError, *, as_json: bool) -> int:
    """Tell callers whether the file was already saved."""
    if as_json:
        saved = isinstance(exc, ConfigAuditError)
        payload = {
            "ok": False,
            "path": path,
            "saved": saved,
            "code": "audit-failed" if saved else "edit-failed",
            "error": str(exc),
        }
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
    else:
        print(f"error: {exc}", file=sys.stderr)
    return 1


def _do_apply(args: argparse.Namespace) -> int:
    # read patch
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    if not text.strip():
        print(
            f"error: {_t('空补丁: 请在 stdin 或 --file 给出 JSON 对象', 'empty patch; expected JSON object on stdin or --file')}",
            file=sys.stderr,
        )
        return 2
    try:
        patch = json.loads(text)
    except Exception as exc:
        print(
            f"error: {_t(f'补丁不是合法 JSON: {exc}', f'patch is not valid JSON: {exc}')}",
            file=sys.stderr,
        )
        return 2
    if not isinstance(patch, dict):
        print(
            f"error: {_t('补丁必须是 JSON 对象', 'patch must be a JSON object')}",
            file=sys.stderr,
        )
        return 2

    replace = bool(getattr(args, "replace", False))
    draft = None if replace else _load(args.config, as_json=args.json)
    if replace:
        # The patch is the whole document, so the file need not be readable:
        # the operator asked for the new document to win.
        draft = _fresh_draft(args.config)
    if draft is None:
        return 2
    refusal = _refuse_pending_migration(draft, as_json=args.json)
    if refusal is not None:
        return refusal

    changed_keys = apply_patch(draft.data, patch)

    validation = draft.validate()
    if validation.errors:
        payload = {
            "ok": False,
            "path": draft.path,
            "errors": validation.errors,
            "warnings": validation.warnings,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        else:
            for e in validation.errors:
                print(f"error: {e}", file=sys.stderr)
        return 1

    if not draft.changed:
        payload = {
            "ok": True,
            "path": draft.path,
            "changed": False,
            "warnings": validation.warnings,
            "changed_keys": {},
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run:
        diff = draft.diff()
        payload = {
            "ok": True,
            "path": draft.path,
            "changed": True,
            "dry_run": True,
            "warnings": validation.warnings,
            "changed_keys": changed_keys,
            "diff": diff,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    # ``commit()`` resets the draft's original to the written document, so the
    # diff has to be taken before it.
    diff = draft.diff()
    try:
        result = commit_draft(draft)
    except ConfigConflict as exc:
        payload = {
            "ok": False,
            "path": draft.path,
            "error": str(exc),
            "code": "conflict",
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    except ConfigEditError as exc:
        return _commit_failure(draft.path, exc, as_json=args.json)

    payload = {
        "ok": True,
        "path": result.path,
        "changed": result.changed,
        "warnings": list(result.warnings),
        "previous_kept": result.previous_kept,
        "changed_keys": changed_keys,
        "diff": diff if result.changed else "",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(None if argv is None else list(argv))
    if args.op == "show":
        return _do_show(args)
    if args.op == "apply":
        return _do_apply(args)
    _parser().print_help()
    return 2
