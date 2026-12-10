"""Shell completion: the candidate tree and the scripts that consume it."""

from __future__ import annotations

import sys

import pytest

from llm_rosetta import cli
from llm_rosetta.cli import completions
from llm_rosetta.contracts import command
from llm_rosetta.contracts.command import CommandSpec, register_command
from llm_rosetta.extensions import _discovery, configure_extensions_dir


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    saved = dict(command._REGISTRY)
    command._REGISTRY.clear()
    monkeypatch.setattr(command, "_entry_points", lambda: [])
    monkeypatch.setattr(_discovery, "_entry_points", lambda group: [])
    monkeypatch.setattr(completions, "_areas", lambda: ({}, []))
    monkeypatch.delenv("LLM_ROSETTA_EXTENSIONS_DIR", raising=False)
    configure_extensions_dir(None)
    yield
    command._REGISTRY.clear()
    command._REGISTRY.update(saved)
    configure_extensions_dir(None)


def test_the_top_level_lists_the_core_commands():
    found = completions.candidates([])
    assert "ext" in found
    assert "help" in found
    assert "completions" in found


def test_the_last_word_is_the_partial_and_the_rest_is_the_context():
    # ``llm-rosetta ext ins<TAB>``: the context is ``ext``, so every action is
    # offered and the shell filters by the prefix.
    assert "install" in completions.candidates(["ext", "ins"])


def test_a_registered_command_is_completed():
    register_command(CommandSpec("acme", "s", "acme.cli:main"), owner="acme")
    assert "acme" in completions.candidates([])


def test_a_command_hook_supplies_the_words_after_it():
    seen = []

    def complete(words):
        seen.append(list(words))
        return ["run", "status"]

    register_command(
        CommandSpec("acme", "s", "acme.cli:main", complete=complete), owner="acme"
    )
    assert completions.candidates(["acme", ""]) == ["run", "status"]
    assert completions.candidates(["acme", "r"]) == ["run", "status"]
    assert completions.candidates(["acme", "run", ""]) == ["run", "status"]
    assert seen[-1] == ["run"]


def test_a_command_without_a_hook_offers_its_help_flags():
    register_command(CommandSpec("acme", "s", "acme.cli:main"), owner="acme")
    assert completions.candidates(["acme", ""]) == ["-h", "--help"]
    assert completions.candidates(["acme", "run", ""]) == []


def test_a_failing_hook_suggests_nothing():
    def complete(words):
        raise RuntimeError("broken")

    register_command(
        CommandSpec("acme", "s", "acme.cli:main", complete=complete), owner="acme"
    )
    assert completions.candidates(["acme", ""]) == []


def test_help_is_transparent():
    register_command(
        CommandSpec("acme", "s", "acme.cli:main", complete=lambda w: ["run"]),
        owner="acme",
    )
    assert completions.candidates(["help", ""]) == completions.candidates([])
    assert completions.candidates(["help", "acme", ""]) == ["run"]


def test_the_ext_actions_come_from_the_parser():
    found = completions.candidates(["ext", ""])
    for action in ("list", "show", "search", "install", "remove", "update", "doctor"):
        assert action in found
    # The dev verbs are added by the core CLI, not written twice.
    assert "new" in found and "check" in found and "migrate" in found


def test_an_ext_action_offers_its_options():
    found = completions.candidates(["ext", "install", ""])
    assert "--index" in found and "--dry-run" in found


def test_the_completions_command_completes_its_own_shells():
    assert completions.candidates(["completions", ""]) == [
        "bash",
        "zsh",
        "fish",
        "install",
    ]
    assert completions.candidates(["completions", "install", ""]) == [
        "bash",
        "zsh",
        "fish",
    ]


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_each_shell_script_calls_the_hidden_command(shell):
    script = completions._SCRIPTS[shell]
    assert "__complete" in script
    assert "llm-rosetta" in script


def test_the_hidden_command_prints_one_candidate_per_line(capsys):
    assert cli.main(["__complete", "ext", ""]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "install" in lines
    assert all(line == line.strip() for line in lines)


def test_the_script_is_printed_to_stdout(capsys):
    assert cli.main(["completions", "bash"]) == 0
    out = capsys.readouterr().out
    assert "complete -F" in out
    assert "__complete" in out


def test_install_writes_the_script(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.main(["completions", "install", "bash"]) == 0
    path = tmp_path / "bash-completion/completions/llm-rosetta"
    assert path.read_text(encoding="utf-8") == completions._SCRIPTS["bash"]
    assert str(path) in capsys.readouterr().out


def test_an_unknown_shell_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.setenv("SHELL", "/bin/tcsh")
    assert cli.main(["completions"]) == 2
    assert "name one of" in capsys.readouterr().err


def test_the_shell_defaults_to_this_users_shell(monkeypatch, capsys):
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")
    assert cli.main(["completions"]) == 0
    assert "#compdef" in capsys.readouterr().out


def test_completing_never_imports_an_extension(monkeypatch):
    # A completion process must not pay for (or fail on) extension code.  The
    # area is faked, so only the dispatcher's own path is exercised.
    class Area:
        verbs = ("run",)

    monkeypatch.setattr(completions, "_areas", lambda: ({"acme": Area()}, []))
    assert completions.candidates(["acme", ""]) == ["run"]
    assert completions.candidates(["acme", "run", ""]) == ["-h", "--help"]
    assert not [name for name in sys.modules if name.startswith("llm_rosetta_ext.")]


def test_a_declared_completion_entry_point_is_used(monkeypatch):
    from importlib import metadata

    class Entry:
        name = "acme"

        def load(self):
            return lambda words: ["run"]

    def entry_points(*, group):
        return [Entry()] if group == "llm_rosetta.completions" else []

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    register_command(CommandSpec("acme", "s", "acme.cli:main"), owner="acme")
    assert completions.candidates(["acme", ""]) == ["run"]


def test_a_broken_completion_entry_point_suggests_nothing(monkeypatch):
    from importlib import metadata

    class Entry:
        name = "acme"

        def load(self):
            raise ImportError("gone")

    monkeypatch.setattr(metadata, "entry_points", lambda *, group: [Entry()])
    register_command(CommandSpec("acme", "s", "acme.cli:main"), owner="acme")
    assert completions.candidates(["acme", ""]) == ["-h", "--help"]
