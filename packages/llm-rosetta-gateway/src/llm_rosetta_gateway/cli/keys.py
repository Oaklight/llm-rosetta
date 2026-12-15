"""``llm-rosetta gateway key``: manage gateway API keys offline.

The admin panel's ``/keys`` routes are the server-side way to issue keys; this
verb drives the same SQLite keystore when there is no browser to use, such as
on a remote host reached over SSH.  Raw key values are shown once, on stdout,
and only their SHA-256 hashes are persisted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from typing import Any

from .._vendor.ratelimit import parse_quota
from ..config import discover_config, load_config
from ..config.settings import resolve_data_dir
from ..keystore import KeyStore

#: Model-name shape accepted by the admin key routes.
_MODEL_NAME = re.compile(r"^[A-Za-z0-9._:\-/@+]+$")


class _CliError(Exception):
    """A user-facing failure that maps to exit code 1."""


def _add_common_options(
    parser: argparse.ArgumentParser, *, suppress_default: bool = False
) -> None:
    """Add the config and data-dir options to a parser.

    The options are accepted before or after the subcommand.  On a subparser
    the defaults are suppressed so an omitted option does not overwrite the one
    already parsed at the top level.
    """
    default = argparse.SUPPRESS if suppress_default else None
    parser.add_argument(
        "--config",
        "-c",
        default=default,
        help="Path to config file (auto-discovered if omitted)",
    )
    parser.add_argument(
        "--data-dir",
        default=default,
        help="Directory for keys.db (overrides config)",
    )


def _parse_models(raw: str | None) -> list[str] | None:
    """Validate a comma-separated model allowlist, matching the admin route."""
    if raw is None:
        return None
    models: list[str] = []
    for part in re.split(r"[,\s]+", raw):
        name = part.strip()
        if not name or name in models:
            continue
        if name == "*":
            return ["*"]
        if not _MODEL_NAME.match(name):
            raise _CliError(f"Invalid model name '{name}'")
        models.append(name)
    return models


def _parse_rate_limit(raw: str | None) -> str:
    """Validate and normalize a per-key quota spec, matching the admin route."""
    if raw is None:
        return ""
    text = raw.strip()
    if not text:
        return ""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    for part in parts:
        try:
            parsed = parse_quota(part)
        except ValueError as exc:
            raise _CliError(
                f"Invalid rate limit '{part}': use N/unit, e.g. 60/m or 30/m, 500/h"
            ) from exc
        if parsed["limit"] < 1:
            raise _CliError(
                f"Rate limit '{part}' must allow at least one request; "
                "leave the field blank for no limit"
            )
    return ", ".join(parts)


def _resolve_keys_db_path(args: argparse.Namespace) -> str:
    """Resolve keys.db the same way the server's auth setup does.

    The precedence matches ``app/factory.py:_setup_auth``: an explicit
    ``server.api_keys_db`` wins, then ``<data_dir>/keys.db`` with a fallback to
    a legacy ``keys.db`` beside the config file.  The data directory defaults
    to the ROOT's ``data`` directory when no config or override names one.
    """
    explicit = getattr(args, "config", None)
    config_path = discover_config(explicit)
    if explicit is not None and (
        config_path is None or not os.path.isfile(config_path)
    ):
        raise _CliError(f"Config file not found: {explicit}")

    raw: dict[str, Any] = {}
    if config_path:
        try:
            raw = load_config(config_path)
        except Exception as exc:  # noqa: BLE001 - surface the config error
            raise _CliError(f"Failed to read config {config_path}: {exc}") from exc

    server = raw.get("server")
    if not isinstance(server, dict):
        server = {}

    configured_data_dir = getattr(args, "data_dir", None) or server.get("data_dir")
    data_dir = resolve_data_dir(configured_data_dir, config_path)

    api_keys_db = server.get("api_keys_db")
    if api_keys_db:
        return str(api_keys_db)

    new_path = os.path.join(data_dir, "keys.db")
    old_path = (
        os.path.join(os.path.dirname(os.path.abspath(config_path)), "keys.db")
        if config_path
        else None
    )
    if os.path.exists(new_path):
        return new_path
    if old_path and os.path.exists(old_path):
        return old_path
    return new_path


def _run_with_store(keys_db_path: str, operation: Any) -> Any:
    """Open the keystore, run an async operation, and always close the store."""

    async def _run() -> Any:
        store = await KeyStore.create(keys_db_path)
        try:
            return await operation(store)
        finally:
            await store.close()

    return asyncio.run(_run())


def _print_key_created(
    *,
    key_id: str,
    raw_key: str,
    label: str,
    allowed_models: list[str] | None,
    rate_limit: str,
    as_json: bool,
) -> None:
    """Print a newly minted key once; never write it to a file or log."""
    payload = {
        "id": key_id,
        "label": label,
        "key": raw_key,
        "allowed_models": ["*"] if allowed_models is None else allowed_models,
        "rate_limit": rate_limit,
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"id: {key_id}")
        if label:
            print(f"label: {label}")
        print(f"key: {raw_key}")
    print(
        "Save this key now — it will not be shown again. "
        "Restart a running gateway to load new keys.",
        file=sys.stderr,
    )


def _cmd_create(args: argparse.Namespace) -> int:
    label = args.label or ""
    allowed_models = _parse_models(args.allow_models)
    rate_limit = _parse_rate_limit(args.rate_limit)
    keys_db_path = _resolve_keys_db_path(args)

    try:
        key_id, raw_key = _run_with_store(
            keys_db_path,
            lambda store: store.create_key(
                label=label,
                allowed_models=allowed_models,
                rate_limit=rate_limit,
                manual_key=args.manual_key,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - report operational failure
        raise _CliError(f"Failed to create key: {exc}") from exc

    _print_key_created(
        key_id=key_id,
        raw_key=raw_key,
        label=label,
        allowed_models=allowed_models,
        rate_limit=rate_limit,
        as_json=args.json,
    )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    keys_db_path = _resolve_keys_db_path(args)
    entries = _run_with_store(keys_db_path, lambda store: store.list_keys())
    if args.json:
        print(json.dumps({"keys": entries}, ensure_ascii=False))
        return 0
    if not entries:
        print("No API keys.")
        return 0
    for entry in entries:
        models = ", ".join(entry["allowed_models"]) or "-"
        rate_limit = entry["rate_limit"] or "-"
        label = entry["label"] or "-"
        print(
            f"{entry['id']}  {label}  models={models}  "
            f"rate_limit={rate_limit}  created={entry['created']}"
        )
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    keys_db_path = _resolve_keys_db_path(args)
    key_id = args.key_id

    async def _delete(store: KeyStore) -> tuple[dict[str, Any] | None, bool]:
        entries = await store.list_keys()
        entry = next((item for item in entries if item["id"] == key_id), None)
        deleted = await store.delete(key_id)
        return entry, deleted

    entry, deleted = _run_with_store(keys_db_path, _delete)
    if not deleted:
        raise _CliError(f"Key '{key_id}' not found")
    label = entry["label"] if entry else ""
    print(f"Deleted key {key_id}" + (f" ({label})" if label else ""))
    print(
        "Restart a running gateway so the deleted key is no longer accepted.",
        file=sys.stderr,
    )
    return 0


def _cmd_rotate(args: argparse.Namespace) -> int:
    keys_db_path = _resolve_keys_db_path(args)
    key_id = args.key_id

    async def _rotate(store: KeyStore) -> tuple[dict[str, Any] | None, str | None]:
        entries = await store.list_keys()
        entry = next((item for item in entries if item["id"] == key_id), None)
        new_key = await store.rotate(key_id)
        return entry, new_key

    entry, new_key = _run_with_store(keys_db_path, _rotate)
    if new_key is None:
        raise _CliError(f"Key '{key_id}' not found")
    label = entry["label"] if entry else ""
    if args.json:
        print(
            json.dumps(
                {"id": key_id, "label": label, "key": new_key},
                ensure_ascii=False,
            )
        )
    else:
        print(f"id: {key_id}")
        if label:
            print(f"label: {label}")
        print(f"key: {new_key}")
    print(
        "The previous key value is no longer valid after a gateway restart. "
        "Save this key now — it will not be shown again.",
        file=sys.stderr,
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-rosetta gateway key",
        description="Manage gateway API keys stored in keys.db.",
        epilog="Keys are stored hashed in keys.db. Restart a running gateway "
        "to apply key changes.",
    )
    _add_common_options(parser)
    sub = parser.add_subparsers(dest="key_command")

    create = sub.add_parser("create", help="Create a new gateway API key")
    _add_common_options(create, suppress_default=True)
    create.add_argument("--label", default="", help="Display label for the key")
    create.add_argument(
        "--allow-models",
        "--allow",
        dest="allow_models",
        default=None,
        help="Comma-separated model allowlist; '*' means every model (default: every model)",
    )
    create.add_argument(
        "--rate-limit",
        default="",
        help='Per-key rate limit, e.g. "60/m" or "30/m, 500/h"',
    )
    create.add_argument(
        "--manual-key",
        "--key",
        dest="manual_key",
        default=None,
        help="Use this key value instead of generating one",
    )
    create.add_argument(
        "--json", action="store_true", help="Print the created key as JSON"
    )

    listing = sub.add_parser("list", help="List gateway API keys (no secrets)")
    _add_common_options(listing, suppress_default=True)
    listing.add_argument("--json", action="store_true", help="Print keys as JSON")

    delete = sub.add_parser("delete", help="Delete a gateway API key by id")
    _add_common_options(delete, suppress_default=True)
    delete.add_argument("key_id", help="Key id shown by 'list'")

    rotate = sub.add_parser("rotate", help="Replace a gateway API key value")
    _add_common_options(rotate, suppress_default=True)
    rotate.add_argument("key_id", help="Key id shown by 'list'")
    rotate.add_argument(
        "--json", action="store_true", help="Print the rotated key as JSON"
    )
    return parser


def key_main(argv: Sequence[str] | None = None) -> int:
    """Manage gateway API keys (create, list, delete, rotate)."""
    parser = _parser()
    args = parser.parse_args(None if argv is None else list(argv))
    command = args.key_command
    if command is None:
        parser.print_help()
        return 2
    try:
        if command == "create":
            return _cmd_create(args)
        if command == "list":
            return _cmd_list(args)
        if command == "delete":
            return _cmd_delete(args)
        if command == "rotate":
            return _cmd_rotate(args)
    except _CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2
