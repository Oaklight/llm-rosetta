"""Machine-readable ``gateway config`` subcommands.

Two verbs under ``llm-rosetta gateway config``:

* ``show`` — read the on-disk document (raw, with migrations applied but
  without env expansion) plus a derived ``references`` block.
* ``apply`` — merge a JSON patch into the document, validate, acquire the
  config lock and atomically write.  One writer; admin and ``configure``
  share the same lock, so ext and the panel cannot race.
"""

from __future__ import annotations

import argparse
import copy
import json
import locale
import sys
from collections.abc import Sequence
from typing import Any

from ..config.edit import ConfigConflict, ConfigDraft, ConfigEditError
from ..config.patch import apply_patch
from ..config.references import model_provider_names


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


def _references(document: dict[str, Any], prefix: str | None) -> dict[str, Any]:
    models = document.get("models") or {}
    if not isinstance(models, dict):
        models = {}
    providers = document.get("providers") or {}
    if not isinstance(providers, dict):
        providers = {}
    # include legacy typed models as well
    all_models: dict[str, Any] = {}
    for k, v in document.items():
        if k.endswith("_models") and isinstance(v, dict):
            all_models.update(v)
    all_models.update(models)

    model_to_providers: dict[str, list[str]] = {}
    provider_to_models: dict[str, list[str]] = {}
    for m, val in all_models.items():
        if (
            prefix
            and not m.startswith(prefix)
            and not any(p.startswith(prefix) for p in model_provider_names(val))
        ):
            # keep filtering cheap; full filter is applied on output side
            pass
        provs = model_provider_names(val)
        if not provs and isinstance(val, str) and val:
            provs = [val]
        model_to_providers[m] = provs
        for p in provs:
            provider_to_models.setdefault(p, []).append(m)

    if prefix:
        model_to_providers = {
            k: v
            for k, v in model_to_providers.items()
            if k.startswith(prefix) or any(p.startswith(prefix) for p in v)
        }
        provider_to_models = {
            k: v for k, v in provider_to_models.items() if k.startswith(prefix)
        }

    return {
        "model_to_providers": model_to_providers,
        "provider_to_models": provider_to_models,
    }


def _load(path: str | None, *, as_json: bool = False) -> ConfigDraft | None:
    """Load a draft, or report the gateway's own complaint and return None."""
    try:
        return ConfigDraft.load(path)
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
    refs = _references(doc, args.filter)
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
                    "document": doc,
                    "providers": provs,
                    "models": models,
                    "references": refs,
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
        result = draft.commit()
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
        print(f"error: {exc}", file=sys.stderr)
        return 1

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
