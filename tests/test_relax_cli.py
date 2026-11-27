import sys

import pytest

from pyRSPthon.cli import rspt_relax
from test_ase_calculator import setup  # noqa: F401  (fixture)


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["rspt_relax", *argv])
    with pytest.raises(SystemExit) as exc:
        rspt_relax.main()
    return exc.value.code


def test_info(setup, monkeypatch, capsys):
    assert run_cli(monkeypatch, "info") == 0
    out = capsys.readouterr().out
    assert "[1, 1]" in out and "Forces: ok" in out


def test_run_internal(setup, monkeypatch, capsys):
    code = run_cli(monkeypatch, "run", "--forces", "on", "--fmax", "1e-5", "./fake.py", "--no-check-rspt")
    assert code == 0
    assert "converged" in capsys.readouterr().out
