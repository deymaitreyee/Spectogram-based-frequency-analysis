"""Compare maximum, majority and duration-aware frequency-window labels.

Run on one day first (DAY_INDEX=12), then set DAY_INDEX=None for all days.
Original, unbalanced windows are retained for this sensitivity analysis.
"""

import os
import glob
import numpy as np
import pandas as pd

# ========================= USER SETTINGS =========================
ROOT_PATH = os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data")
DAY_INDEX = None               # None = ALL day folders; 12 = test one day
FREQ_COL = "frequency_l1e_c37"
DATE_COL = "Date"
FS = 100                       # samples/second
WINDOW_SECONDS = 10
STEP_SECONDS = 5               # 50% overlap
DURATION_THRESHOLDS_MS = (50, 100, 500)
MAX_TIMESTAMP_GAP_SECONDS = 0.05  # Reject windows spanning gaps >50 ms
ENFORCE_TIMESTAMP_GAPS = False  # Preliminary sample-index analysis; see warning
# False allows sample-index windows while still reporting timestamp irregularities.

WINDOW_SIZE = FS * WINDOW_SECONDS
STEP_SIZE = FS * STEP_SECONDS
OUTPUT_DIR = os.path.join(ROOT_PATH, "label_strategy_comparison")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def label_frequency(freq):
    """Label finite frequency samples; -1 denotes missing/non-finite data.

    Class 0: 49.8 <= f <= 50.2
    Class 1: 49.5 <= f < 49.8 or 50.2 < f <= 50.5
    Class 2: f < 49.5 or f > 50.5
    """
    labels = np.full(len(freq), -1, dtype=np.int8)
    valid = np.isfinite(freq)
    labels[valid] = 0
    labels[valid & ((freq < 49.8) | (freq > 50.2))] = 1
    labels[valid & ((freq < 49.5) | (freq > 50.5))] = 2
    return labels


def longest_run(labels, target):
    """Return longest consecutive run of a given class INSIDE the window."""
    mask = (labels == target).astype(np.int8)
    changes = np.diff(np.r_[0, mask, 0])
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


def compare_labels(window_labels, minimum_duration_samples):
    """All 3 strategies on the same window of sample-level labels."""
    counts = np.bincount(window_labels, minlength=3)
    maximum = int(np.max(window_labels))
    majority = int(np.argmax(counts))  # Lowest-numbered class wins exact ties
    longest_1 = longest_run(window_labels, 1)
    longest_2 = longest_run(window_labels, 2)
    duration = 2 if longest_2 >= minimum_duration_samples else (
        1 if longest_1 >= minimum_duration_samples else 0
    )
    return maximum, majority, duration, counts, longest_1, longest_2


def prepare_day(day_path):
    # Exclude generated merged files so re-running cannot duplicate the dataset.
    source_files = sorted(
        p for p in glob.glob(os.path.join(day_path, "*.parquet"))
        if not os.path.basename(p).lower().endswith("_merged_labelled.parquet")
    )
    if not source_files:
        print("No raw parquet files found:", day_path)
        return None

    pieces = []
    for path in source_files:
        part = pd.read_parquet(path, columns=[DATE_COL, FREQ_COL])
        pieces.append(part)
    data = pd.concat(pieces, ignore_index=True)
    del pieces

    data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce")
    data[FREQ_COL] = pd.to_numeric(data[FREQ_COL], errors="coerce")
    # Important: no backward/forward fill; we will reject incomplete windows.
    # IMPORTANT: Preserve acquisition sequence. The source's fractional-second
    # convention differs from pandas' normal .mmm interpretation, so sorting
    # on parsed Date values could reorder measurements incorrectly.
    data = data.reset_index(drop=True)
    freq = data[FREQ_COL].to_numpy(dtype=np.float64)
    data["class"] = label_frequency(freq)
    return data


def analyze_day(day_path):
    day_name = os.path.basename(day_path)
    print(f"\nProcessing {day_name}")
    data = prepare_day(day_path)
    if data is None:
        return None

    # Save sample-wise labels for transparency and future analysis.
    labelled_file = os.path.join(day_path, f"{day_name}_merged_labelled.parquet")
    data.to_parquet(labelled_file, index=False)

    labels = data["class"].to_numpy(dtype=np.int8)
    dates = data[DATE_COL]
    n = len(data)

    # Print timestamp diagnostics before making window eligibility decisions.
    # Duplicated/rounded timestamps, missing intervals or unsorted records can
    # explain why every candidate was previously rejected.
    dt = dates.diff().dt.total_seconds()
    print("\n  Timestamp diagnostics:")
    print("  First 10 timestamps:")
    print(dates.head(10).to_string(index=False))
    print("  Most common intervals in seconds:")
    print(dt.value_counts(dropna=False).head(10).to_string())
    print(f"  Zero intervals: {int((dt == 0).sum()):,}")
    print(f"  Negative intervals: {int((dt < 0).sum()):,}")
    print(f"  Intervals > {MAX_TIMESTAMP_GAP_SECONDS:g}s: "
          f"{int((dt > MAX_TIMESTAMP_GAP_SECONDS).sum()):,}")
    print(f"  Missing/invalid intervals: {int(dt.isna().sum()):,}")
    print(f"  Expected interval: {1 / FS:.3f}s")
    print(f"  Gap enforcement: {ENFORCE_TIMESTAMP_GAPS}")
    print("  Note: timestamps are interpreted by pandas convention for diagnostics ONLY.")
    if not ENFORCE_TIMESTAMP_GAPS:
        print("  WARNING: Diagnostic sample-index windowing only; verify "
              "timestamps/continuity before citing results in manuscript.")

    # Prefix arrays allow quick rejection of windows with missing samples or
    # a large/non-positive timestamp jump (e.g. discontinuous recordings).
    bad_sample = (labels < 0) | dates.isna().to_numpy()
    missing_prefix = np.r_[0, np.cumsum(bad_sample, dtype=np.int64)]
    dt_seconds = dates.diff().dt.total_seconds().to_numpy()
    bad_gap = (~np.isfinite(dt_seconds[1:])) | (dt_seconds[1:] <= 0) | (
        dt_seconds[1:] > MAX_TIMESTAMP_GAP_SECONDS
    )
    gap_prefix = np.r_[0, np.cumsum(bad_gap, dtype=np.int64)]

    rows = []
    candidate_count = max(0, (n - WINDOW_SIZE) // STEP_SIZE + 1)
    skipped_missing = 0
    skipped_gaps = 0

    for start in range(0, n - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        if missing_prefix[end] - missing_prefix[start] > 0:
            skipped_missing += 1
            continue
        # Differences internal to the window correspond to indices start..end-2
        # of bad_gap, not the gap immediately before the window.
        if ENFORCE_TIMESTAMP_GAPS and (gap_prefix[end - 1] - gap_prefix[start] > 0):
            skipped_gaps += 1
            continue

        window = labels[start:end]
        primary, majority, dur_100, counts, longest_1, longest_2 = compare_labels(
            window, minimum_duration_samples=int(round(FS * 100 / 1000))
        )
        row = {
            "day": day_name,
            "start_time": dates.iloc[start],
            "end_time": dates.iloc[end - 1],
            "start_sample": start,
            "maximum": primary,
            "majority": majority,
            "n_class0": int(counts[0]),
            "n_class1": int(counts[1]),
            "n_class2": int(counts[2]),
            "class1_total_ms": int(counts[1] * 1000 / FS),
            "class2_total_ms": int(counts[2] * 1000 / FS),
            "class1_longest_ms": int(longest_1 * 1000 / FS),
            "class2_longest_ms": int(longest_2 * 1000 / FS),
        }
        for ms in DURATION_THRESHOLDS_MS:
            min_n = int(round(FS * ms / 1000))
            row[f"duration_{ms}ms"] = (
                2 if longest_2 >= min_n else 1 if longest_1 >= min_n else 0
            )
        rows.append(row)

    windows = pd.DataFrame(rows)
    print(f"  Original samples: {n:,}")
    print(f"  Candidate windows: {candidate_count:,}")
    print(f"  Skipped for missing: {skipped_missing:,}")
    print(f"  Skipped for gaps: {skipped_gaps:,}")
    print(f"  Valid windows: {len(windows):,}")
    print(f"  Timestamp gap check enforced: {ENFORCE_TIMESTAMP_GAPS}")
    if windows.empty:
        return None

    path = os.path.join(OUTPUT_DIR, f"{day_name}_window_labels.csv")
    windows.to_csv(path, index=False)
    print("  Saved:", path)
    return windows


def save_summary(windows):
    methods = ["maximum", "majority"] + [
        f"duration_{ms}ms" for ms in DURATION_THRESHOLDS_MS
    ]
    summary_rows = []
    for method in methods:
        counts = windows[method].value_counts().reindex([0, 1, 2], fill_value=0)
        for cls in [0, 1, 2]:
            summary_rows.append({
                "method": method,
                "class": cls,
                "windows": int(counts[cls]),
                "percent": round(100 * counts[cls] / len(windows), 3),
                "disagreement_vs_maximum_percent": round(
                    100 * (windows[method] != windows["maximum"]).mean(), 3
                ),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, "class_distribution_summary.csv"), index=False)
    print("\nCLASS DISTRIBUTIONS (UNBALANCED):")
    print(summary.to_string(index=False))

    for method in methods[1:]:
        confusion = pd.crosstab(
            windows["maximum"], windows[method],
            rownames=["maximum"], colnames=[method], dropna=False,
        ).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
        confusion.to_csv(os.path.join(OUTPUT_DIR, f"agreement_maximum_vs_{method}.csv"))
        print(f"\nAgreement table: maximum vs {method}")
        print(confusion)

    class2 = windows[windows["maximum"] == 2]
    excursion_rows = []
    for ms in DURATION_THRESHOLDS_MS:
        short_count = int((class2["class2_longest_ms"] < ms).sum())
        excursion_rows.append({
            "duration_threshold_ms": ms,
            "max_label_class2_windows": len(class2),
            "class2_windows_with_no_continuous_run_of_at_least_threshold": short_count,
            "percent": round(100 * short_count / len(class2), 3) if len(class2) else np.nan,
        })
    excursion_summary = pd.DataFrame(excursion_rows)
    excursion_summary.to_csv(os.path.join(OUTPUT_DIR, "class2_short_excursion_summary.csv"), index=False)
    print("\nCLASS 2 SHORT-EXCURSION SENSITIVITY:")
    print(excursion_summary.to_string(index=False))


def export_manuscript_table(windows):
    """Export Section 4.2 comparison table from actual, unbalanced windows.

    These values are PRELIMINARY while timestamp/sample continuity has not
    been validated under the instrument's custom timestamp convention.
    """
    methods = [("Maximum class", "maximum"),
               ("Majority class", "majority")] + [
        (f"Duration-aware ({ms} ms)", f"duration_{ms}ms")
        for ms in DURATION_THRESHOLDS_MS
    ]
    n = len(windows)
    original_event = windows["maximum"] > 0
    n_original_event = int(original_event.sum())
    records = []
    for label, col in methods:
        count = windows[col].value_counts().reindex([0, 1, 2], fill_value=0)
        changed_all = int((windows[col] != windows["maximum"]).sum())
        changed_event = int((windows.loc[original_event, col] !=
                             windows.loc[original_event, "maximum"]).sum())
        records.append({
            "Labelling strategy": label,
            "Class 0 (n)": int(count[0]),
            "Class 1 (n)": int(count[1]),
            "Class 2 (n)": int(count[2]),
            "Changed windows (n)": changed_all,
            "Changed windows (%)": round(100 * changed_all / n, 3),
            "Changed among maximum-labelled event windows (%)":
                round(100 * changed_event / n_original_event, 2)
                if n_original_event else np.nan,
        })
    table = pd.DataFrame(records)
    table.to_csv(os.path.join(OUTPUT_DIR, "TABLE_4_2_labelling_sensitivity.csv"), index=False)

    # Markdown publication table; no additional dependency such as tabulate.
    cols = ["Labelling strategy", "Class 0 (n)", "Class 1 (n)",
            "Class 2 (n)", "Changed windows (%)",
            "Changed among maximum-labelled event windows (%)"]
    def fmt(x):
        return "–" if pd.isna(x) else str(x)
    lines = [
        "# Section 4.2 — Sensitivity Analysis of Window-Level Labelling",
        "",
        "Table X. Class distribution and agreement across alternative window-level "
        "labelling strategies (original, unbalanced windows).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    lines += [
        "",
        f"Total analysed windows: {n:,}; day folders with results: "
        f"{windows['day'].nunique()}; maximum-labelled event windows "
        f"(Class 1 or 2): {n_original_event:,}.",
        "",
        "Note: Change percentages use maximum-class labels as the reference. "
        "Duration-aware labels require a continuous run of the given class "
        "for at least the specified number of samples. In case of majority "
        "ties, the lower-severity class is selected. Overlapping windows "
        "are not independent physical events.",
        "",
        "**PRELIMINARY ONLY:** Timestamp gaps are not enforced; the data "
        "continuity must be checked using the source timestamp encoding "
        "before these values are reported as final manuscript results.",
        "",
    ]
    md_path = os.path.join(OUTPUT_DIR, "TABLE_4_2_labelling_sensitivity.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSECTION 4.2 — MANUSCRIPT SUMMARY TABLE (PRELIMINARY):")
    print(table.to_string(index=False))
    print("Saved:", md_path)
    return table


if __name__ == "__main__":
    day_dirs = sorted(
        d for d in glob.glob(os.path.join(ROOT_PATH, "*_Day_*"))
        if os.path.isdir(d)
    )
    if not day_dirs:
        raise FileNotFoundError(f"No *_Day_* folders found in {ROOT_PATH}")
    if DAY_INDEX is None:
        selected_days = day_dirs
    else:
        selected_days = [day_dirs[DAY_INDEX]]

    analyses = []
    for day_path in selected_days:
        result = analyze_day(day_path)
        if result is not None:
            analyses.append(result)
    if analyses:
        combined = pd.concat(analyses, ignore_index=True)
        combined.to_csv(os.path.join(OUTPUT_DIR, "all_selected_window_labels.csv"), index=False)
        save_summary(combined)
        export_manuscript_table(combined)
        print("\nResults directory:", OUTPUT_DIR)
    else:
        print("No valid windows were found. Check timestamp gaps and missing data.")
