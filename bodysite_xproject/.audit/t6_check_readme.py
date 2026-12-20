"""Check the table numbers of README "T1", "T2", "T4" and "T6 results" against the CSVs.

Run from bodysite_xproject/:  python .audit/t6_check_readme.py [--fix]
--fix rewrites the wrong cells with the value rounded once from the CSV.
"""
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")


def read(path):
    return pd.read_csv(path).set_index(["arm", "seed"])


prime = read("outputs/prime_complete_metrics/runs.csv")
comp = read("outputs/compendium_linear/runs.csv")
d_comp = read("outputs/compendium_linear/d_full_metrics.csv")
proxy = read("outputs/debiasm/prime/runs.csv")
ae = {b: read(f"outputs/autoencoder_metrics/{b}/runs.csv") for b in ("prime", "compendium")}
DATA = {
    "T1": {"": pd.concat([comp, d_comp])},
    "T2": {"": prime},
    "T4": {"": proxy},
    "T6": {"PRIME": pd.concat([prime, ae["prime"], proxy.loc[["D"]]]),
           "Compendium": pd.concat([comp, ae["compendium"], d_comp])},
}
TARGET = {"T1": "lopo", "T2": "lopo", "T4": "kfold", "T6": "lopo"}

PLAIN = {"Accuracy": "{t}_accuracy", "Balanced accuracy": "{t}_balacc", "F1 (weighted)": "{t}_f1_weighted",
         "Macro F1": "{t}_macro_f1", "Micro F1": "{t}_micro_f1", "Mixed accuracy": "mixed_accuracy",
         "Mixed balanced acc.": "mixed_balacc", "Mixed F1 (weighted)": "mixed_f1_weighted",
         "Mixed macro F1": "mixed_macro_f1", "Mixed micro F1": "mixed_micro_f1",
         "Study control": "study_control_acc", "Study control, balanced": "study_control_balacc"}
DELTA = {"Δ LOPO acc.": "{t}_accuracy", "Δ accuracy": "{t}_accuracy", "Δ LOPO balanced": "{t}_balacc",
         "Δ LOPO balanced acc.": "{t}_balacc", "Δ balanced acc.": "{t}_balacc",
         "Δ LOPO F1 (w)": "{t}_f1_weighted", "Δ F1 (w)": "{t}_f1_weighted",
         "Δ LOPO macro F1": "{t}_macro_f1", "Δ macro F1": "{t}_macro_f1",
         "Δ mixed balanced": "mixed_balacc", "Δ mixed balanced acc.": "mixed_balacc",
         "Δ study control": "study_control_acc", "Δ control, balanced": "study_control_balacc"}
CELL = re.compile(r"^([+\-−]?)(\d\.\d{3})(?: ± (\d\.\d{3}))?( \[(\d)/5\])?$")
MINUS = "−"


def close(x, text):
    return abs(x - float(text)) <= 0.0005 + 1e-9  # half a unit of the last digit


def main(fix):
    text = open("README.md", encoding="utf-8", newline="").read()
    lines = text.split("\n")
    sec = base = header = None
    bad, n = [], 0
    for i, line in enumerate(lines):
        m = re.match(r"### (T\d)\b.*results", line) or re.match(r"### (T\d):", line)
        if line.startswith("### "):
            sec = m.group(1) if m and m.group(1) in DATA else None
            base, header = "", None
        if sec is None:
            continue
        if line.startswith("**PRIME"):
            base = "PRIME"
        if line.startswith("**Compendium"):
            base = "Compendium"
        if not line.startswith("|"):
            continue
        end = line[len(line.rstrip("\r")):]
        cells = [c.strip() for c in line.rstrip("\r").strip("|").split("|")]
        if cells[0] in ("Arm", "Base", "Test", "#"):
            header = cells
            continue
        if set(cells[0]) <= {"-"} or header is None or header[0] in ("Test", "#"):
            continue
        first = 1
        row_base = base
        if header[0] == "Base":
            row_base, first = cells[0], 2
        label = cells[first - 1]
        arm = re.match(r"(A|P0|P1|M0|M2|D)\b", label)
        if not arm:
            continue
        runs = DATA[sec][row_base]
        arm = arm.group(1)
        pair = re.match(r"(\w+) - (\w+)$", label)
        changed = False
        for j in range(first, len(cells)):
            cell = CELL.match(cells[j])
            if not cell:
                continue
            name = header[j]
            delta = name in DELTA
            col = (DELTA if delta else PLAIN).get(name)
            if col is None:
                continue
            col = col.format(t=TARGET[sec])
            if "own classifier" in label:
                col = col.replace("kfold_", "head_")
            if delta:
                other = pair.group(2) if pair else "A"
                values = runs.loc[arm][col] - runs.loc[other][col]
            else:
                values = runs.loc[arm][col]
            sign, mean, sd, bracket, lower = cell.groups()
            stated = -float(mean) if sign in ("-", MINUS) else float(mean)
            n += 1
            ok = (abs(values.mean() - stated) <= 0.0005 + 1e-9
                  and (sd is None or close(values.std(), sd))
                  and (lower is None or int((values < 0).sum()) == int(lower)))
            if ok:
                continue
            new = f"{values.mean():+.3f}" if delta else f"{values.mean():.3f}"
            if sign == MINUS or (delta and MINUS in line):
                new = new.replace("-", MINUS)
            if sd is not None:
                new += f" ± {values.std():.3f}"
            if lower is not None:
                new += f" [{int((values < 0).sum())}/5]"
            bad.append(f"{sec} {row_base} {label} | {name}: {cells[j]} -> {new}")
            cells[j] = new
            changed = True
        if changed:
            lines[i] = "| " + " | ".join(cells) + " |" + end
    print(f"{n} cells checked, {len(bad)} wrong")
    print("\n".join(bad))
    if fix and bad:
        open("README.md", "w", encoding="utf-8", newline="").write("\n".join(lines))
        print("README.md rewritten")


if __name__ == "__main__":
    main("--fix" in sys.argv[1:])
