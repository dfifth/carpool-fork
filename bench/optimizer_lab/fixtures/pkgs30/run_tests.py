"""Run one named test file of a package in a project directory, fail-fast, and report like `pytest -x -q`. (Round 30: the project's
test command of the `pkgs30` fixture, round 25's runner plus `EINOPS_TEST_BACKENDS=numpy`, which the einops test files need to be collected;
copied into a workspace as `run_tests.py`.)

    python run_tests.py PROJECT

PROJECT holds a whole package (its directory tree) and a one-line file `TESTFILE` with the path of the test file relative to PROJECT.
The run imports the package from PROJECT (the current directory comes first on the path), writes no bytecode, and prints no
timings or object addresses, so the output of identical states is identical. Exit 0 only if the file's tests all pass (at least one is collected).
"""
import os
import re
import subprocess
import sys

project = os.path.abspath(sys.argv[1])
with open(os.path.join(project, "TESTFILE"), encoding="utf-8") as fh:
    testfile = fh.read().strip()
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
env.pop("PYTHONPATH", None)
env["EINOPS_TEST_BACKENDS"] = "numpy"
cmd = [sys.executable, "-m", "pytest", "-x", "-q", "--no-header", "-p", "no:cacheprovider", "-p", "no:warnings", testfile]
done = subprocess.run(cmd, cwd=project, env=env, capture_output=True, text=True)
out = re.sub(r" in \d+(\.\d+)?s( \(\d+:\d+:\d+\))?", "", done.stdout)
out = re.sub(r"0x[0-9a-f]{6,16}", "0x0", out)   # object addresses differ between runs
sys.stdout.write(out)
if done.returncode != 0 and done.stderr.strip():
    sys.stdout.write(done.stderr[-2000:])
sys.exit(0 if done.returncode == 0 else 1)
