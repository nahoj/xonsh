"""LLM-generated tests for ``xonsh.procs.specs``."""

import subprocess
import sys

import pytest

from xonsh.procs.specs import cmds_to_specs
from xonsh.pytest.tools import skip_if_on_windows

READ_ALL = "import sys; sys.stdout.write(sys.stdin.read())"


@skip_if_on_windows
def test_pipe_reaches_eof_without_anyone_polling(xonsh_session):
    """The shell closes its copy of the pipe once the writing program has
    started: the reader ends with no help from a ``CommandPipeline``.
    """
    xonsh_session.env["THREAD_SUBPROCS"] = False
    specs = cmds_to_specs(
        [[sys.executable, "-c", "print('hi')"], "|", [sys.executable, "-c", READ_ALL]],
        captured="object",
    )
    procs = []
    try:
        procs.append(specs[0].run())
        assert specs[0].pipe_channels[0].write_fd is None
        procs.append(specs[1].run())
        assert procs[1].wait(timeout=30) == 0
        # The capture pipe of the last command is the pipeline's to close.
        for channel in specs[1].pipe_channels:
            channel.close_writer()
        assert specs[1].captured_stdout.read().split() == [b"hi"]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        for spec in specs:
            spec.close()


@skip_if_on_windows
@pytest.mark.parametrize(
    "pipeline",
    ["late | @(py) -c @(cat)", "@(py) -c @(echo) | late | @(py) -c @(cat)"]
    + ["@(py) -c @(echo) | late"],
    ids=["first", "middle", "last"],
)
def test_alias_in_a_pipeline_keeps_its_output(pipeline, tmp_path):
    """An alias in a thread writes to the shell's descriptor, which stays open
    after its start.
    """
    script = tmp_path / "pipeline.xsh"
    script.write_text(
        f"""
import sys, time
py = sys.executable
cat = {READ_ALL!r}
echo = "print('in')"

def _late(args, stdin=None, stdout=None):
    time.sleep(0.3)
    if stdin is not None:
        stdout.write(stdin.read())
    print("late", file=stdout)

aliases["late"] = _late
{pipeline}
"""
    )
    proc = subprocess.run(
        [sys.executable, "-m", "xonsh", "--no-rc", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    expected = ["late"] if pipeline.startswith("late") else ["in", "late"]
    assert proc.stdout.split() == expected
