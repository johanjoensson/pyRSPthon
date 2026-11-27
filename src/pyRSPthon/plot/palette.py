"""
Shared plot colours and line styles.

Lines carry two redundant channels (colour + dash pattern), so plots stay
readable under colour-vision deficiency and in grayscale. Use
`grouped_styles` / `line_style` rather than indexing the lists directly.
"""
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, NamedTuple, Sequence
import warnings
import matplotlib.patheffects as pe
from cycler import cycler
import numpy as np


def contrast_on_white(hex_color: str) -> float:
    """
    Compute WCAG 2.x relative contrast ratio of an sRGB hex colour against pure white.
    Formula: (L_white + 0.05) / (L_color + 0.05)
    """
    h = hex_color.lstrip("#")
    rgb = np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])
    # Linearize sRGB
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # Relative luminance
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return float(1.05 / (y + 0.05))


@dataclass(frozen=True)
class Palette:
    name: str
    colors: tuple[str, ...]

    @cached_property
    def outlined(self) -> frozenset[str]:
        """Colours with WCAG contrast < 3:1 against white that receive an outline."""
        return frozenset(c for c in self.colors if contrast_on_white(c) < 3.0)


# Tol medium-contrast reordered according to decision log:
# dark blue, dark yellow, light blue, dark red, light red, light yellow
TOL_MEDIUM = Palette(
    name="tol-medium",
    colors=(
        "#004488",  # dark blue
        "#997700",  # dark yellow
        "#6699CC",  # light blue
        "#994455",  # dark red
        "#EE99AA",  # light red
        "#EECC66",  # light yellow
    ),
)

# Okabe-Ito without yellow (6 colours)
OKABE_ITO = Palette(
    name="okabe-ito",
    colors=(
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # bluish green
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#000000",  # black
    ),
)

PALETTES: dict[str, Palette] = {
    "tol-medium": TOL_MEDIUM,
    "okabe-ito": OKABE_ITO,
}

DEFAULT = "tol-medium"
_active: Palette = TOL_MEDIUM

# 4 dash styles: solid, dashed, dotted (widened gap 2.5), dash-dot
DASHES: tuple = ("-", (0, (5, 2)), (0, (1, 2.5)), (0, (5, 2, 1, 2)))
# 7 markers: coprime with 6 colours -> 42 unique combinations
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X")

# Alpha composites mix the tints; Tol's medium-contrast tints keep the
# mixtures distinguishable under CVD for four layers. Kept independent of
# active palette so that composite mixture characteristics remain stable.
COMPOSITE: tuple[str, ...] = ("#004488", "#994455", "#EECC66", "#6699CC")

SPECTRAL_CMAP = "YlGnBu"

OUTLINE_COLOR = "#555555"
OUTLINE_EXTRA_PT = 1.0  # +0.5 pt on each side
DEFAULT_LINEWIDTH = 1.2


def use(name: str) -> None:
    """Set the active palette by name."""
    global _active
    if name not in PALETTES:
        valid = ", ".join(f"'{k}'" for k in PALETTES)
        raise ValueError(f"Unknown palette '{name}'. Available palettes: {valid}")
    _active = PALETTES[name]


def active() -> Palette:
    """Return the currently active Palette instance."""
    return _active


class GroupedStyles(NamedTuple):
    styles: list[list[dict]]
    mode: Literal["flat", "member"]
    member_labels: list[str]
    n_groups: int


def _diagonal_cycle(nc: int, ns: int) -> tuple[tuple[int, int], ...]:
    """Generate the 2D diagonal walk cycle: all nc * ns pairs."""
    return tuple((k % nc, (k + k // nc) % ns) for k in range(nc * ns))


def line_style(i: int, linewidth: float | None = None) -> dict:
    """
    Return a style dict with 'color', 'linestyle', and optional 'path_effects'
    for the i-th line in the flat cycle.
    """
    pal = active()
    nc = len(pal.colors)
    ns = len(DASHES)
    cycle = _diagonal_cycle(nc, ns)
    ci, si = cycle[i % len(cycle)]
    col = pal.colors[ci]
    ls = DASHES[si]

    style: dict = {"color": col, "linestyle": ls}
    if col in pal.outlined:
        lw = linewidth if linewidth is not None else DEFAULT_LINEWIDTH
        style["path_effects"] = [
            pe.Stroke(linewidth=lw + OUTLINE_EXTRA_PT, foreground=OUTLINE_COLOR),
            pe.Normal(),
        ]
    return style


def grouped_styles(groups: Sequence[Sequence[str]]) -> GroupedStyles:
    """
    Determine styling for hierarchical groups (e.g. clusters with member labels).

    Rules:
    - If n_groups > 1 and n_groups <= 4 and all groups have the same length <= 6
      and distinct labels <= 6 and no group has duplicate labels,
      use 'member' mode: colour = member index, dash = group/cluster index.
    - Otherwise fallback to 'flat' mode: lines cycle sequentially through STYLE_CYCLE.
    - If total lines in flat mode exceed 24, emit a single UserWarning.
    """
    n_groups = len(groups)
    pal = active()

    # Flattened check for warnings and fallback
    total_lines = sum(len(g) for g in groups)

    use_member_mode = False
    distinct_labels: list[str] = []

    if 1 < n_groups <= 4:
        # Check for no duplicate labels within any group
        no_duplicates_within_group = all(len(g) == len(set(g)) for g in groups)
        if no_duplicates_within_group:
            # First-seen order of distinct labels
            for g in groups:
                for lab in g:
                    if lab not in distinct_labels:
                        distinct_labels.append(lab)
            if len(distinct_labels) <= 6 and max(len(g) for g in groups) > 1:
                use_member_mode = True

    if use_member_mode:
        styles: list[list[dict]] = []
        for g_idx, g in enumerate(groups):
            group_styles = []
            for lab in g:
                c_idx = distinct_labels.index(lab)
                col = pal.colors[c_idx % len(pal.colors)]
                ls = DASHES[g_idx % len(DASHES)]
                st: dict = {"color": col, "linestyle": ls}
                if col in pal.outlined:
                    st["path_effects"] = [
                        pe.Stroke(linewidth=DEFAULT_LINEWIDTH + OUTLINE_EXTRA_PT, foreground=OUTLINE_COLOR),
                        pe.Normal(),
                    ]
                group_styles.append(st)
            styles.append(group_styles)
        return GroupedStyles(styles=styles, mode="member", member_labels=distinct_labels, n_groups=n_groups)

    # Flat mode
    if total_lines > 24:
        warnings.warn(
            f"Plot has {total_lines} lines; styles repeat after 24 lines. "
            "Consider using --orbitals to group or select fewer orbitals.",
            UserWarning,
            stacklevel=2,
        )

    styles = []
    line_idx = 0
    for g in groups:
        group_styles = []
        for _ in g:
            group_styles.append(line_style(line_idx))
            line_idx += 1
        styles.append(group_styles)
    return GroupedStyles(styles=styles, mode="flat", member_labels=[], n_groups=n_groups)


def scatter_style(i: int) -> dict:
    """Return style dict for scatter/fatband markers: color, marker, edgecolors."""
    pal = active()
    col = pal.colors[i % len(pal.colors)]
    m = MARKERS[i % len(MARKERS)]
    st: dict = {"color": col, "marker": m}
    if col in pal.outlined:
        st["edgecolors"] = OUTLINE_COLOR
        st["linewidths"] = 0.8
    else:
        st["edgecolors"] = "none"
    return st


def prop_cycler():
    """Return a matplotlib cycler over the 24-entry (colour, dash) cycle."""
    pal = active()
    nc = len(pal.colors)
    ns = len(DASHES)
    cycle = _diagonal_cycle(nc, ns)
    colors = [pal.colors[ci] for ci, si in cycle]
    linestyles = [DASHES[si] for ci, si in cycle]
    return cycler(color=colors, linestyle=linestyles)


def add_legends(
    ax,
    gs: GroupedStyles,
    cluster_names: Sequence[str],
    member_title: str,
    extra_handles: Sequence = (),
) -> None:
    """
    Add legend(s) outside the plot on the right.
    In 'flat' mode: single legend.
    In 'member' mode: stacked legends:
      - Top: member_title (extra_handles first, then solid colour samples per member)
      - Bottom: 'Cluster' (black dashed samples per cluster)
    """
    import matplotlib.lines as mlines

    if gs.mode == "flat":
        # Standard legend (filter out extra_handles already attached to ax to avoid duplicates)
        extra_ids = {id(h) for h in extra_handles}
        handles, labels = ax.get_legend_handles_labels()
        filtered = [(h, l) for h, l in zip(handles, labels) if id(h) not in extra_ids]
        all_handles = list(extra_handles) + [h for h, _ in filtered]
        all_labels = [h.get_label() for h in extra_handles] + [l for _, l in filtered]
        ax.legend(all_handles, all_labels, bbox_to_anchor=(1.05, 1), loc="upper left")
        return

    # Member mode: construct two stacked legends
    pal = active()
    top_handles = list(extra_handles)
    top_labels = [h.get_label() for h in extra_handles]

    for lab in gs.member_labels:
        c_idx = gs.member_labels.index(lab)
        col = pal.colors[c_idx % len(pal.colors)]
        pe_list = (
            [pe.Stroke(linewidth=DEFAULT_LINEWIDTH + OUTLINE_EXTRA_PT, foreground=OUTLINE_COLOR), pe.Normal()]
            if col in pal.outlined
            else None
        )
        handle = mlines.Line2D([], [], color=col, linestyle="-", linewidth=DEFAULT_LINEWIDTH, path_effects=pe_list)
        top_handles.append(handle)
        top_labels.append(lab)

    leg_top = ax.legend(
        top_handles,
        top_labels,
        title=member_title,
        bbox_to_anchor=(1.05, 1.0),
        loc="upper left",
    )
    ax.add_artist(leg_top)

    cluster_handles = []
    cluster_labels = []
    for g_idx, c_name in enumerate(cluster_names):
        ls = DASHES[g_idx % len(DASHES)]
        handle = mlines.Line2D([], [], color="black", linestyle=ls, linewidth=DEFAULT_LINEWIDTH)
        cluster_handles.append(handle)
        cluster_labels.append(c_name)

    # To position the second legend below the first, calculate offset or anchor appropriately
    # In matplotlib, bbox_to_anchor=(1.05, 0.4) or similar works well for stacking
    ax.legend(
        cluster_handles,
        cluster_labels,
        title="Cluster",
        bbox_to_anchor=(1.05, 0.4),
        loc="upper left",
    )


# Backward-compatibility wrappers and aliases:
def color(i: int) -> str:
    pal = active()
    return pal.colors[i % len(pal.colors)]


def linestyle(i: int):
    return DASHES[i % len(DASHES)]


def marker(i: int) -> str:
    return MARKERS[i % len(MARKERS)]


class _CategoricalProxy:
    """Proxy object so palette.CATEGORICAL tracks active().colors."""
    def __getitem__(self, idx):
        return active().colors[idx]

    def __iter__(self):
        return iter(active().colors)

    def __len__(self):
        return len(active().colors)


CATEGORICAL = _CategoricalProxy()
LINESTYLES = DASHES
