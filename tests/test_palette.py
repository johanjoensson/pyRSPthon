import itertools
import pytest
import warnings
import numpy as np
from pyRSPthon.plot import palette


# Machado et al. 2009 severity 1.0 matrices for deutan, protan, tritan simulation in linear RGB
MACHADO = {
    "deut": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "prot": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "trit": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def lin_rgb(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def rgb2lab(lin: np.ndarray) -> np.ndarray:
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ np.clip(lin, 0, 1) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def ciede2000(l1: np.ndarray, l2: np.ndarray) -> float:
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb**7 / (Cb**7 + 25**7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) > 180:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    else:
        hbp = (h1p + h2p) / 2
    T = (
        1
        - 0.17 * np.cos(np.radians(hbp - 30))
        + 0.24 * np.cos(np.radians(2 * hbp))
        + 0.32 * np.cos(np.radians(3 * hbp + 6))
        - 0.20 * np.cos(np.radians(4 * hbp - 63))
    )
    SL = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    SC, SH = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    RT = -2 * np.sqrt(Cbp**7 / (Cbp**7 + 25**7)) * np.sin(np.radians(60 * np.exp(-(((hbp - 275) / 25) ** 2))))
    return float(np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)))


def min_cvd_de2000(colors: tuple[str, ...]) -> float:
    scores = []
    for cvd_key, mat in MACHADO.items():
        lins = [mat @ lin_rgb(hex2rgb(c)) for c in colors]
        labs = [rgb2lab(lin) for lin in lins]
        min_de = min(ciede2000(l1, l2) for l1, l2 in itertools.combinations(labs, 2))
        scores.append(min_de)
    return min(scores)


def test_palette_registry_and_use():
    palette.use("tol-medium")
    assert palette.active().name == "tol-medium"
    assert len(palette.active().colors) == 6
    assert len(set(palette.active().colors)) == 6

    palette.use("okabe-ito")
    assert palette.active().name == "okabe-ito"
    assert len(palette.active().colors) == 6
    assert len(set(palette.active().colors)) == 6

    with pytest.raises(ValueError, match="Unknown palette 'invalid'"):
        palette.use("invalid")

    palette.use("tol-medium")


def test_cvd_separation_regression_guard():
    for name, pal in palette.PALETTES.items():
        min_de = min_cvd_de2000(pal.colors)
        assert min_de >= 10.0, f"Palette {name} failed CVD separation guard: {min_de:.2f} < 10.0"


def test_contrast_and_outline_classification():
    tol = palette.TOL_MEDIUM
    # Tol medium outlined: light yellow and light red
    assert tol.outlined == frozenset({"#EE99AA", "#EECC66"})
    # Light blue #6699CC must NOT be outlined (contrast ~3.003 >= 3.0)
    assert "#6699CC" not in tol.outlined
    assert palette.contrast_on_white("#6699CC") >= 3.0

    okabe = palette.OKABE_ITO
    # Okabe-Ito outlined: orange only (#E69F00, contrast 2.25)
    assert okabe.outlined == frozenset({"#E69F00"})


def test_flat_style_cycle_uniqueness_and_transitions():
    palette.use("tol-medium")
    nc = len(palette.active().colors)
    ns = len(palette.DASHES)
    cycle = palette._diagonal_cycle(nc, ns)

    assert len(cycle) == 24
    assert len(set(cycle)) == 24

    # Check consecutive elements differ in BOTH colour and dash style
    for i in range(len(cycle) - 1):
        c1, s1 = cycle[i]
        c2, s2 = cycle[i + 1]
        assert c1 != c2, f"Consecutive entries {i} and {i+1} share colour index {c1}"
        assert s1 != s2, f"Consecutive entries {i} and {i+1} share dash index {s1}"


def test_line_style_outlines():
    palette.use("tol-medium")
    # line_style(0) is dark blue -> no outline
    st0 = palette.line_style(0)
    assert "path_effects" not in st0

    # cycle index for light red (#EE99AA) or light yellow (#EECC66) has path_effects
    # In Tol medium: index 4 is light red, index 5 is light yellow
    st4 = palette.line_style(4)
    assert "path_effects" in st4
    assert len(st4["path_effects"]) == 2


def test_grouped_styles_modes():
    palette.use("tol-medium")

    # 1. Single cluster, 10 orbitals -> flat mode, all unique (color, dash)
    gs_single = palette.grouped_styles([[f"orb_{i}" for i in range(10)]])
    assert gs_single.mode == "flat"
    assert len(gs_single.styles[0]) == 10
    keys = [(s["color"], s["linestyle"]) for s in gs_single.styles[0]]
    assert len(set(keys)) == 10

    # 2. 2 clusters, spin up & down -> member mode (colour=spin, dash=cluster)
    gs_spin = palette.grouped_styles([[r"$\uparrow$", r"$\downarrow$"], [r"$\uparrow$", r"$\downarrow$"]])
    assert gs_spin.mode == "member"
    assert gs_spin.member_labels == [r"$\uparrow$", r"$\downarrow$"]
    # Up has same colour across clusters
    assert gs_spin.styles[0][0]["color"] == gs_spin.styles[1][0]["color"]
    # Down has same colour across clusters
    assert gs_spin.styles[0][1]["color"] == gs_spin.styles[1][1]["color"]
    # Fe is solid, Co is dashed
    assert gs_spin.styles[0][0]["linestyle"] != gs_spin.styles[1][0]["linestyle"]

    # 3. 2 clusters with shared orbital labels -> member mode
    d_labels = ["d_xy", "d_yz", "d_z2", "d_xz", "d_x2-y2"]
    gs_d = palette.grouped_styles([d_labels, d_labels])
    assert gs_d.mode == "member"
    assert len(gs_d.member_labels) == 5
    for j in range(5):
        assert gs_d.styles[0][j]["color"] == gs_d.styles[1][j]["color"]
        assert gs_d.styles[0][j]["linestyle"] != gs_d.styles[1][j]["linestyle"]

    # 4. Fe-d (5) and O-p (3) -> 8 distinct labels > 6 -> fallback to flat
    p_labels = ["p_x", "p_y", "p_z"]
    gs_mismatch = palette.grouped_styles([d_labels, p_labels])
    assert gs_mismatch.mode == "flat"

    # 5. 5 clusters -> fallback to flat (> 4 clusters)
    gs_many_clusters = palette.grouped_styles([["a", "b"]] * 5)
    assert gs_many_clusters.mode == "flat"

    # 6. Duplicate label inside a single cluster -> fallback to flat
    gs_dup = palette.grouped_styles([["a", "a"], ["a", "b"]])
    assert gs_dup.mode == "flat"


def test_grouped_styles_overflow_warning():
    palette.use("tol-medium")
    with pytest.warns(UserWarning, match="styles repeat after 24 lines"):
        palette.grouped_styles([[f"orb_{i}" for i in range(25)]])


def test_scatter_style_outlines():
    palette.use("tol-medium")
    # Index 0: dark blue -> no edge
    sc0 = palette.scatter_style(0)
    assert sc0["edgecolors"] == "none"

    # Index 4: light red -> outlined
    sc4 = palette.scatter_style(4)
    assert sc4["edgecolors"] == palette.OUTLINE_COLOR
