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


def test_info_with_constraints(setup, monkeypatch, capsys):
    assert run_cli(monkeypatch, "info", "--fix", "type:1", "--fix-cell", "volume") == 0
    out = capsys.readouterr().out
    assert "Free internal degrees of freedom: 1 of 2" in out
    assert "Rigid-translation zero modes: 0" in out.split("With constraints:")[1]
    assert "Free cell parameters: 1 of 2" in out
    assert "site 1 (type 1): fixed" in out
