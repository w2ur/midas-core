"""Each Streamlit page must import when opened directly, in a fresh process."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

_ROOT = Path(__file__).resolve().parents[1]
_PAGES = sorted((_ROOT / "app" / "pages").glob("*.py"))

_SCRIPT = """
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=60).run()
bad = [e.value for e in at.exception if "No module named" in str(e.value)]
print("IMPORT_ERRORS=" + repr(bad))
"""


@pytest.mark.parametrize("page", _PAGES, ids=lambda p: p.name)
def test_page_imports_in_a_fresh_process(page, tmp_path):
    # Regression: 6d51e604a — 02_strategy.py
    # imported app.formatting with no repo-root sys.path guard; pytest's own
    # sys.path hid it. `-I` plus a foreign cwd removes that help.
    out = subprocess.run(
        [sys.executable, "-I", "-c", _SCRIPT, str(page)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "IMPORT_ERRORS=[]" in out.stdout, out.stdout + out.stderr
