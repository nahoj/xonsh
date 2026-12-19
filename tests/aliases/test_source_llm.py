"""LLM-generated tests for ``source`` (its script cache) and the
``source-foreign`` family (issue #4977).

Covers the user-facing error path of :func:`xonsh.aliases.source_foreign_fn`
when the foreign shell subprocess fails. The legacy message was

    xonsh: error: Source failed: 'source /path\\n'
    xonsh: error: Possible reasons: File not found or syntax error

— both lines were misleading: the literal ``\\n`` came from ``repr()`` of
the assembled ``prevcmd``, and the "file not found or syntax error"
diagnosis was wrong for the most common real-world cause (a sourced
``.zshrc``/``.bashrc`` that early-exits with ``return 1``).
"""

import functools
import os
import os.path

import pytest

from xonsh.aliases import make_default_aliases, source_alias_fn, source_foreign_fn


def test_source_foreign_failure_message_is_helpful(monkeypatch, xession):
    """The error printed when sourcing fails must name the file
    (without a literal ``\\n`` from ``repr()``) and mention non-zero
    exit as a plausible cause — the legacy "File not found or syntax
    error" was wrong whenever a real ``.zshrc`` returned non-zero from
    an early-exit guard.
    """

    def fake_foreign_shell_data(*args, **kwargs):
        return None, None

    fake_foreign_shell_data.cache_clear = lambda: None
    monkeypatch.setattr(
        "xonsh.aliases.foreign_shell_data", fake_foreign_shell_data, raising=False
    )
    monkeypatch.setattr(os.path, "isfile", lambda _: True)

    out, err, rc = source_foreign_fn("bash", ["/etc/profile"], sourcer="source")

    assert rc == 1
    assert out is None
    # The file path appears verbatim — no repr() escaping.
    assert "/etc/profile" in err
    assert "\\n" not in err
    # New wording mentions non-zero exit as a plausible cause and points
    # at ``--show-output`` for richer diagnostics.
    assert "returned non-zero" in err
    assert "--show-output" in err
    # Legacy misleading wording is gone.
    assert "File not found or syntax error" not in err


def test_source_sh_alias_registered(xession):
    """Issue #5894: ``source-sh`` is registered alongside ``source-bash``
    and ``source-zsh``, with a POSIX-safe ``.`` sourcer default (since
    ``/bin/sh`` on Debian/Ubuntu/Alpine is dash, which rejects
    ``source``)."""
    aliases = make_default_aliases()
    assert "source-sh" in aliases

    # Unwrap the ``functools.partial`` to confirm the defaults bound at
    # registration time. The shape mirrors the bash/zsh entries.
    bound = aliases["source-sh"].kwargs["func"]
    assert isinstance(bound, functools.partial)
    assert bound.args == ("sh",)
    assert bound.keywords == {"sourcer": "."}


# ---------------------------------------------------------------------------
# Issue #5895: ``source-foreign <shell> <file>`` used to require
# ``--sourcer`` even when the shell was one of the well-known ones
# (bash/zsh/sh/cmd) that already have a default in DEFAULT_SOURCERS.
# The fix falls back to that default; only truly unknown shells still
# error out, and with a clearer message that mentions ``--sourcer``.
# ---------------------------------------------------------------------------


def _spy_prevcmd(monkeypatch):
    """Replace ``foreign_shell_data`` with a recorder that captures the
    ``prevcmd`` and ``sourcer`` kwargs without running a real subprocess.
    """
    calls = {}

    def fake_foreign_shell_data(*args, **kwargs):
        calls["kwargs"] = kwargs
        return {}, {}

    fake_foreign_shell_data.cache_clear = lambda: None
    monkeypatch.setattr(
        "xonsh.aliases.foreign_shell_data", fake_foreign_shell_data, raising=False
    )
    return calls


@pytest.mark.parametrize(
    "shell, expected_sourcer",
    [
        ("bash", "source"),
        ("/bin/bash", "source"),
        ("zsh", "source"),
        ("/bin/zsh", "source"),
        ("sh", "."),
        ("/bin/sh", "."),
    ],
)
def test_source_foreign_resolves_default_sourcer(
    monkeypatch, xession, shell, expected_sourcer
):
    """Without ``--sourcer``, source-foreign falls back to the known
    default for the shell (``source`` for bash/zsh, POSIX ``.`` for sh).
    """
    calls = _spy_prevcmd(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda _: True)

    # On success ``source_foreign_fn`` falls through with no return value
    # — what matters is that we *got* to foreign_shell_data (no early
    # ``--sourcer`` bail-out) and that ``prevcmd`` was built with the
    # right per-shell default.
    result = source_foreign_fn(shell, ["/etc/profile"])
    assert result is None
    prevcmd = calls["kwargs"]["prevcmd"]
    assert prevcmd == f"{expected_sourcer} /etc/profile"


def test_source_foreign_unknown_shell_without_sourcer_errors_clearly(
    monkeypatch, xession
):
    """A shell that isn't in CANON_SHELL_NAMES and no ``--sourcer`` →
    we cannot guess how to source the file, so error out with a
    message naming the shell and pointing at the ``--sourcer`` flag."""
    monkeypatch.setattr(os.path, "isfile", lambda _: True)

    out, err, rc = source_foreign_fn("/opt/fish/bin/fish", ["/etc/profile"])

    assert rc == 1
    assert out is None
    assert "/opt/fish/bin/fish" in err
    assert "--sourcer" in err
    # Legacy unhelpful wording is gone.
    assert "is not mentioned" not in err


def test_source_foreign_explicit_sourcer_still_wins(monkeypatch, xession):
    """A user-supplied ``--sourcer`` overrides the default even when the
    shell would have provided one — needed for things like ``--sourcer .``
    on bash to force POSIX-style sourcing."""
    calls = _spy_prevcmd(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda _: True)

    source_foreign_fn("bash", ["/etc/profile"], sourcer=".")

    assert calls["kwargs"]["prevcmd"] == ". /etc/profile"


@pytest.fixture
def real_execx(xession, monkeypatch):
    """``source`` runs the code: the mocked session has no ``execx``."""
    monkeypatch.setattr(xession.builtins, "execx", xession.execer.exec)


@pytest.mark.usefixtures("real_execx")
@pytest.mark.parametrize("cache", [True, False])
def test_source_runs_a_word_named_like_its_own_variables(
    xession, tmp_path, monkeypatch, cache
):
    """``env`` is a variable of ``source`` itself, not a name the file or the
    session defines: the line runs the command (it raised ``NameError``)."""
    xession.env["XONSH_CACHE_SCRIPTS"] = cache
    ran = []
    monkeypatch.setattr(
        xession, "subproc_captured_hiddenobject", lambda *cmds, **kw: ran.append(cmds)
    )
    script = tmp_path / "a.xsh"
    script.write_text("env\n")
    source_alias_fn([str(script)])
    assert len(ran) == 1


@pytest.fixture
def compile_calls(xession, real_execx, monkeypatch):
    """The files ``xession.execer.compile`` is asked to compile."""
    calls = []
    compile_ = xession.execer.compile

    def counting_compile(*args, **kwargs):
        calls.append(kwargs.get("filename"))
        return compile_(*args, **kwargs)

    monkeypatch.setattr(xession.execer, "compile", counting_compile)
    return calls


def test_source_compiles_a_file_once(xession, tmp_path, compile_calls):
    script = tmp_path / "a.xsh"
    script.write_text("x = 1 + 1\n")
    source_alias_fn([str(script)])
    xession.ctx["x"] = None
    source_alias_fn([str(script)])
    assert xession.ctx["x"] == 2
    assert compile_calls == [str(script)]


def test_source_recompiles_a_changed_file(xession, tmp_path, compile_calls):
    script = tmp_path / "a.xsh"
    script.write_text("x = 1\n")
    source_alias_fn([str(script)])
    script.write_text("x = 2\n")
    later = os.stat(script).st_mtime + 10
    os.utime(script, (later, later))
    source_alias_fn([str(script)])
    assert xession.ctx["x"] == 2
    assert compile_calls == [str(script), str(script)]


@pytest.mark.usefixtures("real_execx")
def test_source_without_the_cache_writes_none(xession, tmp_path):
    xession.env["XONSH_CACHE_SCRIPTS"] = False
    script = tmp_path / "a.xsh"
    script.write_text("x = 3\n")
    source_alias_fn([str(script)])
    assert xession.ctx["x"] == 3
    cache = os.path.join(xession.env["XONSH_DATA_DIR"], "xonsh_script_cache")
    assert not os.path.exists(cache)


@pytest.mark.usefixtures("real_execx")
def test_source_parses_a_cached_py_file_as_xonsh(xession, tmp_path):
    xession.env["SOURCE_LLM_VAR"] = "value"
    script = tmp_path / "b.py"
    script.write_text("y = $SOURCE_LLM_VAR\n")
    for _ in range(2):  # compiled, then from the cache
        xession.ctx["y"] = None
        source_alias_fn([str(script)])
        assert xession.ctx["y"] == "value"


@pytest.mark.usefixtures("real_execx")
def test_source_raises_what_a_cached_file_raises(xession, tmp_path):
    script = tmp_path / "d.xsh"
    script.write_text("raise ValueError('boom')\n")
    for _ in range(2):  # compiled, then from the cache
        with pytest.raises(ValueError, match="boom"):
            source_alias_fn([str(script)])
