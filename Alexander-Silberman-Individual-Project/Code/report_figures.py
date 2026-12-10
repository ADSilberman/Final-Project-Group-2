"""Figures for the individual report, made from the result tables of the autoencoder experiment.

The experiment failed, so it is not merged into the group's Code/ on main (the professor's wish); it is on the
`autoencoder` branch, and this folder holds a copy of its scripts and results.

    python Alexander-Silberman-Individual-Project/Code/report_figures.py          # from the repo root
    python Alexander-Silberman-Individual-Project/Code/report_figures.py <ref>    # read Code/ on a branch or commit

Reads  Autoencoder/Results/topo_baselines_cv.csv            (written by TopoBaselines.py)
       Autoencoder/Results/autoencoder_{main,capacity,encoder}_test.csv   (TopoAutoencoder.py)
       Results/results.csv                                  (the TF-IDF + LinearSVC test row)
       from this folder, or from <ref>:Code/ with `git show` (e.g. origin/autoencoder)
Writes Alexander-Silberman-Individual-Project/Individual-Final-Project-Report/figures/{alpha_sweep,autoencoder_scores}.{svg,png}
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
OUT = REPO / "Alexander-Silberman-Individual-Project" / "Individual-Final-Project-Report" / "figures"

# Reference categorical palette (dataviz skill), the pair used in the DATS 6303 report: slot 1 and slot 2.
# Text-only models are the comparison, so they stay grey; each input also has its own marker.
STYLE = {  # input -> (colour, marker, legend label)
    "text": ("#8a8a8a", "o", "text only"),
    "windows": ("#257de0", "s", "text + window topology"),
    "words": ("#f47230", "^", "text + word topology"),
}
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#4d4d4d"

FAMILIES = [  # (family label, [(model name in the results files, input)]); top to bottom
    ("Unsupervised AE\ntopology loss × 1", [
        ("AE (text) + LogReg", "text"),
        ("AE (text + topology windows) + LogReg", "windows"),
        ("AE (text + topology words) + LogReg", "words")]),
    ("Unsupervised AE\ntopology loss × 0.1", [
        ("AE (text + topology windows, topology loss x0.1) + LogReg", "windows"),
        ("AE (text + topology words, topology loss x0.1) + LogReg", "words")]),
    ("Unsupervised AE\ntopology not rebuilt", [
        ("AE (text + topology windows, topology not reconstructed) + LogReg", "windows"),
        ("AE (text + topology words, topology not reconstructed) + LogReg", "words")]),
    ("Joint AE\nrebuild + classify", [
        ("Joint AE (text)", "text"),
        ("Joint AE (text + topology windows)", "windows"),
        ("Joint AE (text + topology words)", "words")]),
    ("Encoder only\nclassify, no decoders", [
        ("Encoder (text)", "text"),
        ("Encoder (text + topology windows)", "windows"),
        ("Encoder (text + topology words)", "words")]),
]


def style_axis(ax) -> None:
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def save(fig, path: Path) -> None:
    '''Write the figure as SVG (for the Typst report) and as a 200-dpi PNG (for the group report's Google Doc).'''
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def alpha_sweep(cv: pd.DataFrame, path: Path) -> None:
    '''Cross-validated macro-F1 of TF-IDF + alpha * topology, per point cloud, against TF-IDF alone.'''
    b0 = cv.loc[cv["model"].str.startswith("B0"), "f1_macro"].item()
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    alphas = None
    for cloud in ("windows", "words"):
        rows = cv[cv["model"].str.startswith(f"B2 TF-IDF + Topology ({cloud})")].copy()
        rows["alpha"] = rows["model"].map(lambda m: float(re.search(r"alpha=([\d.]+)", m).group(1)))
        rows = pd.concat([pd.DataFrame({"alpha": [0.0], "f1_macro": [b0]}), rows[["alpha", "f1_macro"]]])
        rows = rows.sort_values("alpha")
        alphas = rows["alpha"].tolist()
        x = list(range(len(rows)))
        color, marker, _ = STYLE[cloud]
        ax.plot(x, rows["f1_macro"], color=color, lw=2, zorder=2)
        ax.scatter(x, rows["f1_macro"], s=42, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=3,
                   label=f"{cloud.rstrip('s')} cloud")
        last = rows["f1_macro"].iloc[-1]
        ax.annotate(f"{last:.3f}", (x[-1], last), xytext=(8, 4 if cloud == "windows" else -9),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.axhline(b0, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"TF-IDF alone (B0) {b0:.3f}", (0.15, b0), xytext=(0, 5), textcoords="offset points",
                fontsize=8, color=TEXT_2)
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"α = {a:g}" for a in alphas])
    ax.set_xlim(-0.3, len(alphas) - 0.4)
    ax.set_ylim(0.70, 0.785)
    ax.set_ylabel("Cross-validated macro-F1", fontsize=8.5, color=TEXT_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    style_axis(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    save(fig, path)


def autoencoder_scores(test: pd.DataFrame, b0: float, path: Path) -> None:
    '''Test macro-F1 (mean and std over seeds) of every autoencoder, grouped by family, against B0.'''
    stats = test.groupby("model")["f1_macro"].agg(["mean", "std"])
    slot = {"text": 0, "windows": 1, "words": 2}
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    centers, bottom_unsup = [], None
    unsup_text = stats.loc["AE (text) + LogReg", "mean"]
    for i, (_, models) in enumerate(FAMILIES):
        y0 = -4 * i                                   # 3 rows per family + a gap
        centers.append(y0 - 1)
        if i > 0:
            ax.axhline(y0 + 1, color=GRID, lw=0.8)
        for name, inp in models:
            m, s = stats.loc[name, "mean"], stats.loc[name, "std"]
            y = y0 - slot[inp]
            color, marker, _ = STYLE[inp]
            ax.plot([m - s, m + s], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(m, y, s=42, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=3)
            if name in ("AE (text + topology windows) + LogReg", "Joint AE (text)"):
                ax.annotate(f"{m:.3f}", (m - s, y), xytext=(-5, -3), textcoords="offset points",
                            ha="right", fontsize=8, color=TEXT)
        if i == 2:
            bottom_unsup = y0 - 2.6
    # the unsupervised text-only score, carried down to the two capacity-test families
    ax.plot([unsup_text, unsup_text], [-0.3, bottom_unsup], color=REF, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.annotate(f"text only {unsup_text:.3f}", (unsup_text, -4), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT_2)
    ax.axvline(b0, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"TF-IDF + LinearSVC {b0:.3f}", (b0, 1.0), xytext=(-4, 0), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color=TEXT)
    ax.set_yticks(centers)
    ax.set_yticklabels([label for label, _ in FAMILIES], fontsize=8.5, color=TEXT)
    ax.set_ylim(-4 * len(FAMILIES) + 1.4, 2.2)
    ax.set_xlim(0.40, 0.80)
    ax.set_xlabel("Test macro-F1, mean ± std over 5 seeds", fontsize=8.5, color=TEXT_2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    style_axis(ax)
    handles = [plt.Line2D([], [], color=c, marker=mk, lw=0, markersize=6, label=lab) for c, mk, lab in STYLE.values()]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.99, 1.04))
    save(fig, path)


def read_csv(path: str, ref: str | None) -> pd.DataFrame:
    '''A CSV file under Code/: this folder's copy, or as committed on branch or commit `ref`.'''
    if ref is None:
        return pd.read_csv(CODE / path)
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:Code/{path}"], capture_output=True, text=True,
                         check=True)
    return pd.read_csv(io.StringIO(out.stdout))


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else None
    results = "Autoencoder/Results"
    cv = read_csv(f"{results}/topo_baselines_cv.csv", ref)
    test = pd.concat([read_csv(f"{results}/autoencoder_{g}_test.csv", ref) for g in ("main", "capacity", "encoder")])
    shared = read_csv("Results/results.csv", ref)
    b0 = shared.loc[shared["model"] == "TF-IDF + LinearSVC (current split)", "f1_macro"].item()
    alpha_sweep(cv, OUT / "alpha_sweep.svg")
    autoencoder_scores(test, b0, OUT / "autoencoder_scores.svg")
    print(f"wrote {{alpha_sweep,autoencoder_scores}}.{{svg,png}} in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
