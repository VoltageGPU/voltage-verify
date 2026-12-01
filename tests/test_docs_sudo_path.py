# SPDX-License-Identifier: MIT
"""The attest command of the docs works from a venv under sudo.

sudo resets ``PATH`` to its ``secure_path`` on Ubuntu, even with ``-E``: ``sudo -E python``
then starts ``/usr/bin/python``, which has no voltage_verify. The docs pass the full path of
the Python that has the tool instead (checked in WSL Ubuntu 24.04 on 2 December 2026).
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BARE_PYTHON = re.compile(r"sudo -E python3? -m voltage_verify")
ATTEST = 'sudo -E "$(command -v python)" -m voltage_verify attest --manifest manifest.json -o bundle.json'


def test_no_doc_runs_the_tool_with_a_bare_python_under_sudo():
    for doc in DOCS:
        for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            assert not BARE_PYTHON.search(line), f"{doc.name}:{number}: {line.strip()}"


def test_the_readme_attest_command_names_the_python_that_has_the_tool():
    lines = [line.strip() for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()]
    assert lines.count(ATTEST) == 2, "Use and Putting the report under the attestation"
