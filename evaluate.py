"""Evaluate the scanner against independently annotated document corners."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scanner import BLUR_DEFAULT, HIGH_DEFAULT, LOW_DEFAULT, scan_document


# Each trial changes either the Canny thresholds together or the blur size.
# The baseline is the default interactive scanner configuration.
SETTINGS = {
    "default": (BLUR_DEFAULT, LOW_DEFAULT, HIGH_DEFAULT),
    "canny_5_15": (5, 5, 15),
    "canny_15_45": (5, 15, 45),
    "canny_30_90": (5, 30, 90),
    "canny_80_180": (5, 80, 180),
    "canny_120_240": (5, 120, 240),
    "blur_1": (1, 50, 150),
    "blur_3": (3, 50, 150),
    "blur_9": (9, 50, 150),
    "blur_15": (15, 50, 150),
}
# These two settings test an interaction seen in a follow-up exploration.
# Keep them separate from the original ten-setting comparison.
CROSSOVER = {
    "crossover_blur_1": (1, 100, 220),
    "crossover_blur_11": (11, 100, 220),
}
CORNER_COLUMNS = [
    f"{corner}_{axis}" for corner in ("tl", "tr", "br", "bl") for axis in ("x", "y")
]
TOLERANCE = 0.03


def read_reference(row, width, height):
    fields = [row[key].strip() for key in CORNER_COLUMNS]
    if not any(fields):
        return None
    if not all(fields):
        raise ValueError(f"Incomplete reference corners: {row['filename']}")
    points = np.array(fields, dtype=np.float32).reshape(4, 2)
    if (not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height)
            or not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) <= 0):
        raise ValueError(f"Expected a clockwise, convex reference in bounds: {row['filename']}")
    return points


def mean_diagonal(points):
    return (np.linalg.norm(points[0] - points[2]) + np.linalg.norm(points[1] - points[3])) / 2


def border_contrast(gray, ref):
    """Median absolute gray-level difference just inside/outside the paper edges."""
    if ref is None:
        return ""
    height, width = gray.shape
    offset = max(2, round(0.006 * mean_diagonal(ref)))
    differences = []
    for a, b in zip(ref, np.roll(ref, -1, axis=0)):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        samples = a + np.linspace(0.15, 0.85, 31)[:, None] * edge
        inside = np.rint(samples + offset * normal).astype(int)
        outside = np.rint(samples - offset * normal).astype(int)
        valid = np.all((inside >= 0) & (inside < [width, height])
                       & (outside >= 0) & (outside < [width, height]), axis=1)
        i, o = inside[valid], outside[valid]
        differences.extend(abs(gray[i[:, 1], i[:, 0]].astype(int) - gray[o[:, 1], o[:, 0]]))
    return round(float(np.median(differences)), 2) if differences else ""


def score(result, reference):
    valid_scan = result.scanned is not None and result.scanned.size > 0
    if reference is None:
        return "unverifiable", ""
    if result.corners is None:
        return "no_quad", ""
    predicted = np.asarray(result.corners).reshape(4, 2)
    # Ignore which vertex starts a clockwise cycle, but preserve the winding:
    # a mirrored or crossed result should not pass.
    max_distance = min(
        np.max(np.linalg.norm(predicted - np.roll(reference, shift, axis=0), axis=1))
        for shift in range(4)
    )
    error = max_distance / mean_diagonal(reference)
    if not valid_scan:
        status = "no_scan"
    elif error <= TOLERANCE:
        status = "success"
    else:
        status = "wrong_corners"
    return status, round(100 * float(error), 4)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def thumbnail(image, width=295, height=225, reference=None, prediction=None):
    canvas = np.full((height, width, 3), 244, dtype=np.uint8)
    if image is None:
        cv2.putText(canvas, "No scan", (83, 117), cv2.FONT_HERSHEY_SIMPLEX, .65, (75, 75, 75), 1, cv2.LINE_AA)
        return canvas
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    # Public audit images retain geometry without reproducing document text.
    # Average to at most 32 cells along the longer side before showing the result.
    cell_scale = min(1, 32 / max(w, h))
    coarse = cv2.resize(image, (max(1, round(w * cell_scale)), max(1, round(h * cell_scale))),
                        interpolation=cv2.INTER_AREA)
    small = cv2.resize(coarse, (dw, dh), interpolation=cv2.INTER_NEAREST)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    ratio = np.array([dw / w, dh / h])
    for points, color, thickness in [(reference, (160, 190, 5), 4), (prediction, (0, 65, 255), 2)]:
        if points is not None:
            cv2.polylines(small, [np.rint(points * ratio).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
    x, y = (width - dw) // 2, (height - dh) // 2
    canvas[y:y + dh, x:x + dw] = small
    return canvas


def audit_row(image, reference, result, sample_id, outcome):
    overlay = thumbnail(image, reference=reference, prediction=result.corners)
    # Brighten the binned edge density so sparse outlines remain visible.
    edges = np.sqrt(thumbnail(result.edges) / 255.0) * 255
    panels = np.hstack([overlay, edges.astype(np.uint8), thumbnail(result.scanned)])
    title = np.full((32, panels.shape[1], 3), 255, dtype=np.uint8)
    for x, caption in [(8, sample_id + "   ref / detected"), (303, "Canny density"), (598, "Scan  |  " + outcome)]:
        cv2.putText(title, caption, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([title, panels])


def failure_panel(image, reference, result, title):
    scene = thumbnail(image, width=385, height=185, reference=reference, prediction=result.corners)
    label = np.full((31, scene.shape[1], 3), 248, dtype=np.uint8)
    cv2.putText(label, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .51,
                (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([label, scene])


def plot_histograms(output, histograms, rows):
    names = list(dict.fromkeys(row["condition"] for row in rows))
    colors = plt.get_cmap("tab10")
    palette = {name: colors(i % 10) for i, name in enumerate(names)}
    fig, axes = plt.subplots((len(rows) + 3) // 4, 4, figsize=(13, 2.1 * ((len(rows) + 3) // 4)),
                             sharex=True, squeeze=False, constrained_layout=True)
    # Aggregate four adjacent intensities to make curves legible at thumbnail size.
    gray = np.arange(64) * 4 + 1.5
    percentages = 100 * histograms.reshape(len(rows), 64, 4).sum(axis=2) / histograms.sum(axis=1)[:, None]
    for axis, row, values in zip(axes.flat, rows, percentages):
        condition = row["condition"]
        axis.fill_between(gray, values, color=palette[condition], alpha=.35)
        axis.plot(gray, values, lw=1, color=palette[condition])
        axis.set_title(f"{row['sample_id']}  |  {condition}", loc="left", fontsize=10)
        axis.set_xlim(0, 255)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.18)
    for axis in list(axes.flat)[len(rows):]:
        axis.set_visible(False)
    fig.suptitle("Grayscale distribution of each image  |  % of pixels per 4-level bin")
    fig.savefig(output / "histograms.png", dpi=135)
    plt.close(fig)

    fig, (axis, difficulty) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for condition in names:
        indices = [i for i, row in enumerate(rows) if row["condition"] == condition]
        axis.plot(gray, percentages[indices].mean(axis=0), color=palette[condition],
                  label=f"{condition} (n={len(indices)})", linewidth=1.8)
    for label, conditions in [("Easy", {"easy"}), ("Difficult", {"shadow", "tilt", "complex"})]:
        indices = [i for i, row in enumerate(rows) if row["condition"] in conditions]
        if indices:
            difficulty.plot(gray, percentages[indices].mean(axis=0), label=f"{label} (n={len(indices)})", lw=2)
    axis.set_title("Observed conditions")
    difficulty.set_title("Easy and difficult single-document scenes")
    for ax in (axis, difficulty):
        ax.set(xlabel="Grayscale intensity", ylabel="Mean share of pixels per 4-level bin (%)", xlim=(0, 255))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.22)
        ax.legend()
    fig.savefig(output / "condition_histograms.png", dpi=150)
    plt.close(fig)


def summaries(rows):
    groups = list(dict.fromkeys(row["condition"] for row in rows)) + ["ALL"]
    summary = []
    for name in groups:
        group = rows if name == "ALL" else [r for r in rows if r["condition"] == name]
        successes = sum(r["outcome"] == "success" for r in group)
        unverified = sum(r["outcome"] == "unverifiable" for r in group)
        eligible = len(group) - unverified
        summary.append(dict(condition=name, total=len(group), success=successes, failure=eligible - successes,
                            unverifiable=unverified, eligible=eligible,
                            confirmed_pct_of_all=round(100 * successes / len(group), 2),
                            success_pct_of_eligible=round(100 * successes / eligible, 2) if eligible else ""))
    return summary


def evaluate(images_dir, annotation_file, output):
    with annotation_file.open(encoding="utf-8-sig", newline="") as src:
        annotations = list(csv.DictReader(src))
    if not annotations or len({row["filename"] for row in annotations}) != len(annotations):
        raise ValueError("Annotations must have one row per unique image.")
    output.mkdir(parents=True, exist_ok=True)
    baseline, trials, histograms, panels, rule_comparison, crossover = [], [], [], [], [], []
    # The report compares one attempted adjustment on each of its three failure cases.
    adjustments = {"08": "canny_5_15", "15": "blur_15", "19": "canny_15_45"}
    comparisons = []
    for index, row in enumerate(annotations, start=1):
        filename = row["filename"]
        image = cv2.imread(str(images_dir / filename), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not open image: {filename}")
        height, width = image.shape[:2]
        reference = read_reference(row, width, height)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        histograms.append(np.bincount(gray.ravel(), minlength=256))
        p10, p90 = np.percentile(gray, [10, 90])
        sample_id = row.get("sample_id") or f"{index:02d}"
        identity = dict(sample_id=sample_id, filename=filename, condition=row["condition"])
        simple_result = scan_document(image, edge_only=True)
        simple_outcome, simple_error = score(simple_result, reference)
        for setting, (blur, low, high) in {**SETTINGS, **CROSSOVER}.items():
            result = scan_document(image, blur=blur, low=low, high=high)
            outcome, error = score(result, reference)
            trial = dict(**identity, setting=setting, blur=blur, low=low, high=high, outcome=outcome,
                         detected=int(result.corners is not None), max_corner_error_pct=error,
                         edge_density_pct=round(100 * np.count_nonzero(result.edges) / result.edges.size, 3))
            if sample_id in adjustments and setting in ("default", adjustments[sample_id]):
                caption = f"{sample_id}   blur {blur}   Canny {low}/{high}   {outcome}"
                panel = failure_panel(image, reference, result, caption)
                if setting == "default":
                    before = panel
                else:
                    comparisons.append(np.hstack([before, panel]))
            if setting in CROSSOVER:
                crossover.append(trial)
                continue
            trials.append(trial)
            if setting == "default":
                rule_comparison.append(dict(**identity, edge_only=simple_outcome, full_rules=outcome,
                                            edge_only_error_pct=simple_error, full_rules_error_pct=error))
                scan_shape = result.scanned.shape[:2] if result.scanned is not None else (0, 0)
                predictions = np.rint(result.corners).astype(int).ravel() if result.corners is not None else [""] * 8
                baseline.append(dict(**trial, width=width, height=height, mean_gray=round(float(gray.mean()), 2),
                                     p10_gray=p10, p90_gray=p90, border_contrast=border_contrast(gray, reference),
                                     scan_width=scan_shape[1], scan_height=scan_shape[0],
                                     **dict(zip(("pred_" + key for key in CORNER_COLUMNS), predictions))))
                panels.append(audit_row(image, reference, result, sample_id, outcome))
        if len(panels) == 5 or index == len(annotations):
            path = output / f"audit_{(index - 1) // 5 + 1:02d}.jpg"
            if not cv2.imwrite(str(path), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 91]):
                raise OSError(f"Could not write {path}")
            panels.clear()
    write_csv(output / "images.csv", baseline)
    write_csv(output / "parameter_trials.csv", trials)
    write_csv(output / "parameter_crossover.csv", crossover)
    write_csv(output / "rule_comparison.csv", rule_comparison)
    summary = summaries(baseline)
    write_csv(output / "summary.csv", summary)
    setting_summary = []
    for setting in SETTINGS:
        subset = [row for row in trials if row["setting"] == setting]
        setting_summary.append(dict(setting=setting, **summaries(subset)[-1]))
    write_csv(output / "parameter_summary.csv", setting_summary)
    plot_histograms(output, np.asarray(histograms), baseline)
    if comparisons and not cv2.imwrite(str(output / "failures.jpg"), np.vstack(comparisons)):
        raise OSError("Could not write the failure comparison figure.")
    print(f"{len(baseline)} images, {len(trials)} trials. Results: {output}")
    print(summary[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.images, args.annotations, args.output)


if __name__ == "__main__":
    main()
