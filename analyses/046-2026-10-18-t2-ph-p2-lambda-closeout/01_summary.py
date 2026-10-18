"""Close the measured 14M lambda cohort using retained, count-pooled results."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAMBDAS = (1, 1.5, 2, 5, 10, 20, 50)
RECIPES = (("T2/Ph", "orthogonal_l1"), ("T2/Ph", "l1_naive"),
           ("T2/P2", "orthogonal_l1"), ("T2/P2", "l1_naive"))
RUNS = (
    "073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda",
    "074-2026-10-13-pythia14m-t2-ph-p2-lambda10",
    "075-2026-10-14-pythia14m-t2-ph-p2-lambda20",
    "076-2026-10-15-pythia14m-t2-ph-p2-lambda50",
)
METHODS = {"orthogonal_l1": "OL1", "l1_naive": "L1N", "none": "none"}


def record(path: Path) -> dict:
    return {"path": path.relative_to(REPO).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load() -> tuple[list[dict], list[dict], int]:
    unique, sources = {}, []
    checked = 0
    for run in RUNS:
        directory = REPO / "runs" / run / "results"
        metrics, layers = directory / "checkpoint-metrics.csv", directory / "per-layer-metrics.csv"
        sources.extend(record(p) for p in (metrics, layers, directory / "table-provenance.json"))
        layer_rows = read_csv(layers)
        for row in read_csv(metrics):
            assert row["model_size"] == "14M"
            is_base = row["recipe"] == "Base"
            assert is_base or float(row["kappa"]) == 0
            selected = [r for r in layer_rows if
                        (r["timing_group"], r["checkpoint"]) ==
                        (row["timing_group"], row["checkpoint"])]
            assert {int(r["layer"]) for r in selected} == set(range(6)) and len(selected) == 6
            point = {"model_size": "14M", "recipe": row["recipe"],
                     "method": METHODS[row["pressure_method"]],
                     "lambda": "" if is_base else float(row["lambda_value"]),
                     "kappa_h": "" if is_base else 0, "kappa_z": "" if is_base else 0,
                     "fp16_validation_loss": float(row["fp16_loss"]),
                     "k050_qualified": row["k050_qualified"] == "True"}
            for site, width in (("h", 512), ("z", 128)):
                assert all(int(r[f"{site}_elements"]) == 338 * 2048 * width for r in selected)
                for field in ("elements", "exact_zero_count", "mma_issued", "mma_bypassed"):
                    point[f"{site}_{field}"] = sum(int(r[f"{site}_{field}"]) for r in selected)
                sparsity = point[f"{site}_exact_zero_count"] / point[f"{site}_elements"]
                bypass = point[f"{site}_mma_bypassed"] / (
                    point[f"{site}_mma_issued"] + point[f"{site}_mma_bypassed"])
                assert 0 <= sparsity <= 1 and 0 <= bypass <= 1
                assert math.isclose(sparsity, float(row[f"{site}_exact_zero_fraction"]), abs_tol=1e-14)
                assert math.isclose(bypass, float(row[f"{site}_mma_bypass_fraction"]), abs_tol=1e-14)
                point[f"{site}_sparsity_pct"] = 100 * sparsity
                point[f"{site}_mma_bypass_pct"] = 100 * bypass
            key = (point["recipe"], point["method"], point["lambda"])
            if key in unique:
                assert unique[key] == point, f"Repeated checkpoint differs: {key}"
            unique[key] = point
            checked += 1
    expected = {(recipe, METHODS[method], float(lam))
                for recipe, method in RECIPES for lam in LAMBDAS} | {("Base", "none", "")}
    assert set(unique) == expected, "The requested cohort is incomplete or contains extra conditions"
    points = [unique[(recipe, METHODS[method], float(lam))]
              for recipe, method in RECIPES for lam in LAMBDAS]
    points.append(unique[("Base", "none", "")])
    return points, sources, checked


def cell(point: dict) -> str:
    text = (f"[{point['fp16_validation_loss']:.6f}, "
            f"{point['h_sparsity_pct']:.2f}/{point['z_sparsity_pct']:.2f}, "
            f"{point['h_mma_bypass_pct']:.2f}/{point['z_mma_bypass_pct']:.2f}]")
    return text + ("*" if not point["k050_qualified"] else "")


def tables(points: list[dict]) -> list[Path]:
    csv_path = HERE / "results/metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    lines = ["# 14M lambda sweep: loss, exact zeros and MMA bypass", "",
             "Each cell: **[FP16 validation loss, BF16 h/z sparsity (%), BF16 h/z MMA bypass (%)]**.", "",
             "All gated recipes use kappa_h=kappa_z=0, 712 updates and seed1234. "
             "Full validation covers all500 MiniPile documents, 338 complete2048-token blocks; "
             "1444 tail tokens are excluded. Rates pool integer counts across six layers before division.", "",
             "| Recipe | " + " | ".join(f"lambda={lam:g}" for lam in LAMBDAS) + " |",
             "|---|" + "---|" * len(LAMBDAS)]
    for recipe, method in RECIPES:
        selected = [p for p in points if (p["recipe"], p["method"]) == (recipe, METHODS[method])]
        lines.append(f"| {recipe} / {METHODS[method]} | " + " | ".join(cell(p) for p in selected) + " |")
    lines += ["", f"**Native Base:** {cell(points[-1])}. Base has no lambda or gate threshold.", "",
              "Base's nonzero exact-zero fractions round to0.00%. Other displayed0.00% rates "
              "may also be positive below rounding precision. Loss is lower-is-better. "
              "MMA bypass is bypassed/(issued+bypassed) K050 atoms, including padding and "
              "SIMT substitution; it is arithmetic accounting, not measured speedup.", "",
              "* T2/P2 L1N lambda50 failed K050 elementwise-logit qualification at validation "
              "input324 in all three processes. Its retained MMA counters are diagnostic only. "
              "The native FP16 validation loss is valid independently of this kernel failure.", "",
              "[Unrounded values and integer counts](metrics.csv), "
              "[source hashes](../data/provenance.json), "
              "[figure and interpretation](../observations/001-lambda-closeout.md).", ""]
    md_path = HERE / "results/SUMMARY.md"
    md_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return [csv_path, md_path]


def figure(points: list[dict]) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(13.8, 7.1))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.1, 1, 1),
                           left=.065, right=.985, bottom=.15, top=.80,
                           wspace=.30, hspace=.42)
    axes = [fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[1, 1]),
            fig.add_subplot(grid[1, 2])]
    metrics = [("fp16_validation_loss", "(a) Validation loss", "Cross-entropy (FP16; lower is better)"),
               ("h_sparsity_pct", "(b) h sparsity", "Exact zeros (%)"),
               ("z_sparsity_pct", "(c) z sparsity", "Exact zeros (%)"),
               ("h_mma_bypass_pct", "(d) h MMA bypass", "Bypassed MMA atoms (%)"),
               ("z_mma_bypass_pct", "(e) z MMA bypass", "Bypassed MMA atoms (%)")]
    legend = []
    for recipe, method in RECIPES:
        name = METHODS[method]
        selected = [p for p in points if (p["recipe"], p["method"]) == (recipe, name)]
        color = "#0072B2" if recipe == "T2/Ph" else "#D55E00"
        marker, style = ("o", "-") if name == "OL1" else ("s", "--")
        legend.append(Line2D([], [], color=color, marker=marker, linestyle=style,
                             label=f"{recipe} / {name}"))
        for ax, (field, _, _) in zip(axes, metrics):
            values = [p[field] for p in selected]
            # Lines guide the eye between measured lambda values only.
            ax.plot(LAMBDAS, values, color=color, linestyle=style, linewidth=1.65)
            for lam, value, point in zip(LAMBDAS, values, selected):
                diagnostic = "mma_bypass" in field and not point["k050_qualified"]
                ax.plot(lam, value, color=color, marker=marker, markersize=5.5,
                        markerfacecolor="white" if diagnostic else color,
                        markeredgewidth=1.3, linestyle="none", clip_on=False)
    baseline = points[-1]
    for ax, (field, title, ylabel) in zip(axes, metrics):
        ax.axhline(baseline[field], color=".40", linestyle=":", linewidth=1.2, zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(.88, 57)
        ax.set_xticks(LAMBDAS, [f"{lam:g}" for lam in LAMBDAS])
        ax.minorticks_off()
        ax.set_xlabel(r"Pressure weight $\lambda$ (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", color=".91", linewidth=.7)
        ax.set_axisbelow(True)
        if field != "fp16_validation_loss":
            ax.set_ylim(-2, 103)
            ax.set_yticks((0, 25, 50, 75, 100))
        else:
            ax.set_ylim(5.05, 5.96)
    legend.append(Line2D([], [], color=".40", linestyle=":", label="Native Base"))
    fig.suptitle("14M pressure sweep: OL1 and ordinary L1", fontsize=17, y=.97)
    fig.text(.5, .91, r"$\kappa_h=\kappa_z=0$  |  712 updates  |  one seed (1234)",
             ha="center", color=".30", fontsize=10.5)
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .875),
               ncol=5, frameon=False, handlelength=2.5, columnspacing=1.8)
    fig.text(.065, .063, "All 500 MiniPile validation documents: 338 complete blocks; "
             "1,444 tail tokens excluded. Sparsity and bypass: BF16 benchmark diagnostics.",
             fontsize=9, color=".30")
    fig.text(.065, .030, "Open square at lambda=50: T2/P2 L1N K050 failed numerical qualification; "
             "bypass is diagnostic only. MMA bypass does not measure latency.",
             fontsize=9, color=".30")
    output = HERE / "figures/01-14m-lambda-loss-sparsity-mma.pdf"
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", metadata={"Title": "14M lambda sweep: loss, sparsity and MMA bypass",
                                              "CreationDate": None, "ModDate": None})
    # An open Windows PDF viewer can lock the file; identical output needs no write.
    if not output.exists() or output.read_bytes() != buffer.getvalue():
        output.write_bytes(buffer.getvalue())
    plt.close(fig)
    return output


def main() -> None:
    for name in ("results", "data", "figures"):
        (HERE / name).mkdir(exist_ok=True)
    points, sources, checked = load()
    outputs = tables(points) + [figure(points)]
    provenance = {"analysis": HERE.name, "source_script": record(Path(__file__)),
                  "inputs": sources, "outputs": [record(p) for p in outputs],
                  "source_rows_checked": checked, "unique_recipe_lambda_points": len(points) - 1,
                  "baseline_points": 1, "layers_per_site": 6,
                  "validation": {"documents": 500, "complete_blocks": 338,
                                 "sequence_length": 2048, "input_tokens": 692224,
                                 "prediction_tokens": 691886, "excluded_tail_tokens": 1444},
                  "reduction": "Sum integer counts, then divide; repeated checkpoints must agree exactly",
                  "loss_precision": "FP16", "sparsity_and_mma_precision": "BF16",
                  "unqualified_k050_points": [{"recipe": p["recipe"], "method": p["method"],
                                                "lambda": p["lambda"]}
                                               for p in points if not p["k050_qualified"]]}
    (HERE / "data/provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified {checked} source rows: 28 recipe/lambda points + Base; count pooling and repeated references agree.")


if __name__ == "__main__":
    main()
