"""Figures that show the topology features of one note, for the individual and the group report.

    python Alexander-Silberman-Individual-Project/Code/topology_example.py     # from the repo root

Fits TopoFeatures on the window clouds of all 1,885 training notes, as TopoAutoencoder.py does (about 10 s),
then draws one note:
  topology_rips.{svg,png}     the Vietoris-Rips complex of its window cloud at three distances
  topology_vectors.{svg,png}  its persistence diagram and the three vectorizations the models use:
                              Betti curves, persistence landscapes and the persistence image
Reads  Code/Data/train.csv (written by the group's DataPrep.py)
Writes Alexander-Silberman-Individual-Project/Individual-Final-Project-Report/figures/
"""
from __future__ import annotations

import sys
from pathlib import Path

from report_figures import GRID, OUT, REF, REPO, TEXT, TEXT_2, save, style_axis  # sets the Agg backend

import gudhi  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.sparse.csgraph import shortest_path  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from sklearn.manifold import MDS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "Autoencoder"))
from TopoFeatures import TopoFeatures  # noqa: E402

# The note with 25-45 windows whose longest loop most outlasts its next one (persistence 0.55 against 0.10;
# the longest loop of any training note is 0.57).
NOTE = "GI Consultation - 1"

# Reference palette (dataviz skill). H1 is blue everywhere, so its landscapes and image use the blue ramp.
H0_C, H1_C = "#f47230", "#257de0"                      # categorical slots 2 and 1
LANDSCAPE_C = ["#0f4a96", "#2370cd", "#84b9f3"]          # ordinal blue steps 650 / 500 / 250 for lambda 1-3
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                    "#2370cd", "#1757ac", "#0e3d7e"])
EDGE, FILL, LOOP_FILL = "#c2c2c2", "#ececec", "#b6d5f8"


def note_features():
    """Fit TopoFeatures on all training notes; return the fitted object, the note's cloud, diagrams and title."""
    train = pd.read_csv(REPO / "Code" / "Data" / "train.csv").drop_duplicates(subset="transcription")
    texts = train["transcription"].astype(str).tolist()
    topo = TopoFeatures(cloud="windows", n_jobs=2)
    topo.fit(texts)
    row = np.flatnonzero(train["sample_name"].str.strip() == NOTE)
    if len(row) != 1:
        raise SystemExit(f"expected one training note named {NOTE!r}, found {len(row)}")
    i = row[0]
    cloud = topo.point_clouds([texts[i]])[0]
    h0, h1 = topo.diagrams([cloud])
    title = (f"{NOTE} ({train['medical_specialty'].iloc[i]}): {len(texts[i].split())} words, "
             f"{len(cloud)} windows of 30 words")
    return topo, cloud, h0[0], h1[0], title


def longest_loop(cloud: np.ndarray):
    """Birth, death, a cycle of window indices that carries the longest-lived loop, and the triangle that kills it."""
    st = gudhi.RipsComplex(points=cloud).create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    pairs = [(b, d) for b, d in st.persistence_pairs() if len(b) == 2 and len(d) == 3]
    edge, triangle = max(pairs, key=lambda p: st.filtration(p[1]) - st.filtration(p[0]))
    birth, death = st.filtration(edge), st.filtration(triangle)
    # The loop is born when `edge` joins two windows that were already connected: that edge plus the shortest
    # path between its ends through the shorter edges is a cycle carrying the new loop.
    dist = squareform(pdist(cloud))
    graph = (dist < birth - 1e-12).astype(float)
    np.fill_diagonal(graph, 0)
    u, v = edge
    _, pred = shortest_path(graph, unweighted=True, indices=u, return_predecessors=True)
    path = [v]
    while path[-1] != u:
        path.append(pred[path[-1]])
    return birth, death, path + [v], triangle


def betti(h0: np.ndarray, h1: np.ndarray, r: float) -> tuple[int, int]:
    """Pieces (one more than the finite H0 bars alive) and loops alive at distance r."""
    pieces = 1 + int((h0[:, 1] > r).sum())
    loops = int(((h1[:, 0] <= r) & (h1[:, 1] > r)).sum())
    return pieces, loops


def rips_figure(cloud, h0, h1, title, path: Path) -> None:
    """The Rips complex at three distances: before the loop is born, while it lives, and when it dies."""
    birth, death, cycle, triangle = longest_loop(cloud)
    dist = squareform(pdist(cloud))
    xy = MDS(n_components=2, metric="precomputed", n_init=8, init="random", random_state=0).fit_transform(dist)
    n = len(cloud)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    triples = [(a, b, c) for a in range(n) for b in range(a + 1, n) for c in range(b + 1, n)]
    radii = [0.9 * birth, (birth + death) / 2, death]
    # the cycle's edge between windows furthest apart in the note: where the note returns to an earlier topic
    _, jump = max((abs(int(a) - int(b)), (int(a), int(b))) for a, b in zip(cycle[:-1], cycle[1:]))
    centre = xy[cycle].mean(axis=0)
    titles = ["before the loop", "the loop is alive", "the loop is filled in"]

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9))
    for ax, r, name in zip(axes, radii, titles):
        tri = [xy[list(t)] for t in triples if max(dist[t[0], t[1]], dist[t[0], t[2]], dist[t[1], t[2]]) <= r]
        ax.add_collection(PolyCollection(tri, facecolors=FILL, edgecolors="none", zorder=1))
        segs = [xy[[a, b]] for a, b in pairs if dist[a, b] <= r]
        ax.add_collection(LineCollection(segs, colors=EDGE, linewidths=0.6, zorder=2))
        if r >= death:
            ax.add_collection(PolyCollection([xy[list(triangle)]], facecolors=LOOP_FILL, edgecolors=H1_C,
                                             linewidths=1.0, zorder=3))
        if birth <= r:
            ax.plot(*xy[cycle].T, color=H1_C, lw=2, solid_capstyle="round", zorder=4)
        ax.scatter(*xy.T, s=16, color=TEXT, edgecolors="white", linewidths=0.8, zorder=5)
        for k, label in ((0, "start"), (n - 1, "end")):
            ax.annotate(label, xy[k], xytext=(4, 3), textcoords="offset points", fontsize=7, color=TEXT_2, zorder=6)
        if birth <= r < death:
            for k in jump:                                   # label outward, away from the loop's centre
                out = (xy[k] - centre) / np.linalg.norm(xy[k] - centre)
                ax.annotate(f"window {k + 1}", xy[k], xytext=tuple(9 * out), textcoords="offset points",
                            ha="left" if out[0] > 0 else "right", va="bottom" if out[1] > 0 else "top",
                            fontsize=7, color=TEXT, zorder=6)
        pieces, loops = betti(h0, h1, r)
        ax.set_title(f"$r$ = {r:.2f}: {name}\n{pieces} piece{'s' * (pieces != 1)}, "
                     f"{loops} loop{'s' * (loops != 1)}", fontsize=8.5, color=TEXT)
        ax.set_aspect("equal")
        ax.margins(0.08)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.06, top=0.8, bottom=0.06)
    fig.suptitle(title, fontsize=8.5, color=TEXT_2, y=0.99)
    fig.text(0.5, 0.0, "Points: 30-word windows. Layout: 2-D MDS of the 100-dimensional distances; edges and "
             "triangles use the true distances. Blue: the longest-lived loop.", ha="center", fontsize=7, color=TEXT_2)
    save(fig, path)


def vectors_figure(topo, h0, h1, title, path: Path) -> None:
    """Persistence diagram and the three vectorizations, computed with the vectorizers fitted on all notes."""
    fig = plt.figure(figsize=(6.5, 5.4))
    outer = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.35, top=0.87, bottom=0.08)

    # (a) persistence diagram
    ax = fig.add_subplot(outer[0, 0])
    top = 1.05 * max(h0[:, 1].max(), h1[:, 1].max())
    ax.plot([0, top], [0, top], color=REF, lw=0.8, ls="--")
    ax.scatter(h0[:, 0], h0[:, 1], s=22, marker="o", color=H0_C, edgecolors="white", linewidths=0.6, zorder=3)
    ax.scatter(h1[:, 0], h1[:, 1], s=26, marker="s", color=H1_C, edgecolors="white", linewidths=0.6, zorder=3)
    ax.annotate("H0: pieces merge\n(all born at 0)", (0, h0[:, 1].max()), xytext=(8, 6),
                textcoords="offset points", va="bottom", fontsize=7.5, color=TEXT)
    k = np.argmax(h1[:, 1] - h1[:, 0])
    ax.annotate("H1: longest loop", h1[k], xytext=(-8, 0), textcoords="offset points", ha="right",
                va="center", fontsize=7.5, color=TEXT)
    ax.text(0.98 * top, 0.45 * top, "death = birth", fontsize=7, color=TEXT_2, ha="right", va="top")
    ax.set(xlim=(-0.03, top), ylim=(0, top))
    ax.set_xlabel("birth $r$", fontsize=8, color=TEXT_2)
    ax.set_ylabel("death $r$", fontsize=8, color=TEXT_2)
    ax.set_title("(a) Persistence diagram\nH0 and H1 bars of the note", fontsize=8.5, color=TEXT, loc="left")
    ax.grid(color=GRID, lw=0.6)
    style_axis(ax)

    # (b) Betti curves, one small panel per dimension (different scales, so no shared y-axis)
    inner = outer[0, 1].subgridspec(2, 1, hspace=0.25)
    for j, (vec, diag, colour, name) in enumerate(((topo.h0_betti_, h0, H0_C, "H0"),
                                                   (topo.h1_betti_, h1, H1_C, "H1"))):
        ax = fig.add_subplot(inner[j])
        values = vec.transform([diag])[0]
        ax.step(vec.grid_, values, where="mid", color=colour, lw=2)
        ax.text(0.98 if j == 0 else 0.02, 0.9, f"{name} bars alive", transform=ax.transAxes,
                ha="right" if j == 0 else "left", va="top", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, top)
        ax.grid(color=GRID, lw=0.6)
        style_axis(ax)
        if j == 0:
            ax.set_title("(b) Betti curves\nH0 and H1, 32 values each", fontsize=8.5, color=TEXT, loc="left")
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("$r$", fontsize=8, color=TEXT_2)
            ax.set_yticks(range(int(values.max()) + 1))

    # (c) persistence landscapes of H1
    ax = fig.add_subplot(outer[1, 0])
    land = topo.h1_landscape_.transform([h1])[0].reshape(topo.h1_landscape_.num_landscapes, -1)
    grid = topo.h1_landscape_.grid_
    for k, (values, colour) in enumerate(zip(land, LANDSCAPE_C)):
        ax.plot(grid, values, color=colour, lw=2)
        if values.max() > 0.01:
            peak = int(np.argmax(values))
            ax.annotate(f"λ{k + 1}", (grid[peak], values[peak]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=TEXT)
        else:                                                # e.g. no third loop worth the name
            ax.annotate(f"λ{k + 1} ≈ 0", (grid[0], 0), xytext=(2, 4), textcoords="offset points", fontsize=7.5,
                        color=TEXT)
    ax.set_xlim(0, top)
    ax.set_ylim(0, None)
    ax.set_xlabel("$r$", fontsize=8, color=TEXT_2)
    ax.set_ylabel("landscape value", fontsize=8, color=TEXT_2)
    ax.set_title("(c) Persistence landscapes\nH1, 3 × 32 values", fontsize=8.5, color=TEXT, loc="left")
    ax.grid(color=GRID, lw=0.6)
    style_axis(ax)

    # (d) persistence image of H1: rows are persistence, columns birth (GUDHI's order)
    ax = fig.add_subplot(outer[1, 1])
    img = topo.h1_image_
    nx, ny = img.resolution
    image = img.transform([h1])[0].reshape(ny, nx)
    x0, x1, y0, y1 = img.im_range_fixed_
    dx, dy = (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)
    shown = ax.imshow(image, origin="lower", cmap=BLUES, aspect="auto", interpolation="nearest",
                      extent=(x0 - dx / 2, x1 + dx / 2, y0 - dy / 2, y1 + dy / 2))
    ax.scatter(h1[:, 0], h1[:, 1] - h1[:, 0], s=22, marker="s", facecolors="none", edgecolors=TEXT,
               linewidths=0.8, zorder=3)
    bar = fig.colorbar(shown, ax=ax, fraction=0.05, pad=0.03)
    bar.ax.tick_params(labelsize=7, colors=TEXT_2, length=0)
    bar.outline.set_visible(False)
    bar.set_label("pixel value", fontsize=7, color=TEXT_2)
    ax.set_xlabel("birth $r$", fontsize=8, color=TEXT_2)
    ax.set_ylabel("persistence (death − birth)", fontsize=8, color=TEXT_2)
    ax.set_title("(d) Persistence image\nH1, 10 × 10 values", fontsize=8.5, color=TEXT, loc="left")
    style_axis(ax)
    ax.spines["bottom"].set_visible(False)

    fig.suptitle(title, fontsize=8.5, color=TEXT_2, y=0.97)
    save(fig, path)


def main() -> int:
    topo, cloud, h0, h1, title = note_features()
    rips_figure(cloud, h0, h1, title, OUT / "topology_rips.svg")
    vectors_figure(topo, h0, h1, title, OUT / "topology_vectors.svg")
    print(f"wrote topology_{{rips,vectors}}.{{svg,png}} in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
