import json
import os
import stat
import textwrap

import numpy as np
import pytest

from pyRSPthon.relax.engine import RSPtEngine
from pyRSPthon.relax.harmonics import DisplacementBasis

# Analytic surface E = (x - 0.3)^2 + 5 (written to `convergence`); the force
# flag (character 17 of line 2 of data) makes it also write `forces`.
FAKE = textwrap.dedent(
    """\
    #!/bin/bash
    export LC_ALL=C
    x=$(sed -n 4p deltatau | tr -d ' ')
    e=$(python3 -c "print(($x-0.3)**2+5)")
    f=$(python3 -c "print(-2*($x-0.3)/float(open('scale').read()))")
    flag=$(sed -n 2p data | cut -c17)
    if [ "$flag" = "t" ]; then
        printf ' (i6)\\n     1\\n (f18.0)\\n %s\\n' "$f" > forces
    fi
    printf 'starting\\nTIME: setene 0.1\\n' > out
    echo "pot" > pot; echo "eparm" > eparm
    printf ' %15.7e %6d %s 100.0 0.5\\n' 1e-12 1 "$e" > convergence
    """
)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").write_text("hdr\n" + "f" * 72 + "\n R transpose\n a\n b\n c\nrest\n")
    (tmp_path / "pot").write_text("pot")
    (tmp_path / "eparm").write_text("eparm")
    script = tmp_path / "fake.sh"
    script.write_text(FAKE)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    B = np.array([[1.0, 0, 0], [-1.0, 0, 0]]).reshape(6, 1)
    basis = DisplacementBasis(B, [1], [0, 0])
    (tmp_path / "scale").write_text(repr(float(basis.force_scale()[0])))
    return RSPtEngine(tmp_path, basis, rspt_binary=["./fake.sh"], check_rspt=False)


def test_energy_only(engine):
    ev = engine.evaluate([0.1])
    assert ev.ok and ev.forces_h is None
    assert ev.energy == pytest.approx(5.04)
    assert os.path.exists(os.path.join(ev.directory, "deltatau"))


def test_forces_give_gradient_and_restore_flag(engine):
    ev = engine.evaluate([0.1], need_forces=True)
    grad = engine.basis.gradient(ev.forces_h)
    assert grad[0] == pytest.approx(2 * (0.1 - 0.3))
    with open(os.path.join(engine.directory, "data")) as f:
        assert f.read().split("\n")[1][16] == "f"
    assert open(os.path.join(engine.directory, "pot")).read().strip() == "pot"


def test_cache_replays_without_running(engine):
    engine.evaluate([0.1])
    runs_before = engine.nruns
    ev = engine.evaluate([0.1])
    assert ev.cached and engine.nruns == runs_before
    fresh = RSPtEngine(
        engine.directory, engine.basis, rspt_binary=["./fake.sh"], check_rspt=False
    )
    assert fresh.evaluate([0.1]).cached
    assert not fresh.evaluate([0.1], need_forces=True).cached
    assert json.load(open(fresh.cache_file))


def test_forces_supported(engine):
    assert engine.forces_supported()[0] == "ok"
    open(os.path.join(engine.directory, "green.inp"), "w").close()
    assert engine.forces_supported()[0] == "no"


def test_failed_scf_is_not_data(engine):
    script = os.path.join(engine.directory, "fake.sh")
    open(script, "w").write(
        "#!/bin/bash\nprintf 'x\\nTIME: setene 0.1\\n' > out\n"
        "echo p > pot; echo e > eparm\n"
        "printf ' %15.7e %6d -1.0 100.0 0.5\\n' 9.9e9 1 > convergence\n"
    )
    ev = engine.evaluate([0.2])
    assert not ev.ok and ev.energy is None


def test_cell_change_regenerates_data(engine, tmp_path):
    from pyRSPthon.relax.strain import CellParameters

    stick = tmp_path / "stick"
    stick.write_text("#!/bin/bash\ncat dataForm\n")
    stick.chmod(stick.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "dataForm").write_text("hdr\n" + "f" * 72 + "\n R transpose\n a\n b\n c\nrest\n")
    engine.stick = str(stick)
    engine.cell = CellParameters(10.0, [np.eye(3)])
    ev = engine.evaluate([0.1], v=0.3, a=np.zeros(engine.cell.nshape))
    assert ev.ok
    text = (tmp_path / "length_scale").read_text()
    assert f"{10.0 * np.exp(0.1):.3f}"[:5] in text
    flags = (tmp_path / "data").read_text().split("\n")[1]
    assert flags[18] == "t" and flags[16] == "f"
    assert (tmp_path / "strain_matrix").exists()


def test_interrupted_scf_aborts_and_is_not_cached(engine, monkeypatch):
    from pyRSPthon.relax import engine as eng

    monkeypatch.setattr(eng, "runs", lambda *a, **k: {"status": "interrupted"})
    with pytest.raises(eng.RunInterrupted):
        engine.evaluate([0.2])
    assert engine._cache == {}


def test_transient_failure_is_not_cached(engine, monkeypatch):
    from pyRSPthon.relax import engine as eng

    def boom(*a, **k):
        raise RuntimeError("mpirun crashed")

    monkeypatch.setattr(eng, "runs", boom)
    ev = engine.evaluate([0.2])
    assert ev.status == "failed" and engine._cache == {}


def test_spin_polarised_forces_refused(engine, monkeypatch):
    from types import SimpleNamespace

    from pyRSPthon.relax import engine as eng

    monkeypatch.setattr(eng, "read_data", lambda *_: SimpleNamespace(fullrel=False, spinpol=True))
    assert engine.forces_supported()[0] == "no"
