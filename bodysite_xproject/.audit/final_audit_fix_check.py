"""Check of the corrections made on 19/12/2026 after the final audit (cap of 200 per project).

1. The generated tables (from the full-precision CSVs of the two audit scripts) must appear verbatim in the README
   and, for the Portuguese one, in the roteiro.
2. Every number token on a line that the correction added or changed must exist in a source that is NOT the new
   text: the README before the correction, the audit outputs, or a value of the audit CSVs (3 or 4 decimals, as a
   percent with 1 decimal, or as an integer). Tokens that match nothing are listed for a manual look.

    python -I .audit/final_audit_fix_check.py README_before.md roteiro_before.md cap_text.md
"""
import difflib, re, sys
import pandas as pd

rd_old, rt_old, gen = sys.argv[1:4]
norm = lambda s: s.replace("\r\n", "\n").replace("\u2212", "-")
rd_new = norm(open("README.md", encoding="utf-8", newline="").read())
rt_new = norm(open("roteiro_reuniao_after_24nov.md", encoding="utf-8", newline="").read())
rd_before = norm(open(rd_old, encoding="utf-8", newline="").read())
rt_before = norm(open(rt_old, encoding="utf-8", newline="").read())
g = open(gen, encoding="utf-8").read()
sec = {m.group(1): m.group(2).strip("\n") for m in re.finditer(r"## ([^\n]+)\n(.*?)(?=\n## |\Z)", g, re.S)}
bad = 0
for name, text, where in (("README main table", rd_new, "README"), ("gaps", rd_new, "README"), ("instrument", rd_new, "README"),
                          ("roteiro table", rt_new, "roteiro")):
    ok = sec[name] in text
    bad += not ok
    print(f"{'ok ' if ok else 'MISSING'} generated table '{name}' verbatim in the {where}")

# sources
vals = set()
for f in (".audit/final_audit_cap_bootstrap.csv", ".audit/final_audit_cap_bootstrap_draws.csv",
          ".audit/final_audit_cap_check_main.csv", ".audit/final_audit_cap_check_instrument.csv"):
    d = pd.read_csv(f, index_col=0)
    for v in d.to_numpy().ravel():
        try: v = float(v)
        except (TypeError, ValueError): continue
        for dec in (3, 4): vals.add(f"{v:.{dec}f}")
        vals.add(f"{100 * v:.1f}"); vals.add(f"{100 * v:.0f}"); vals.add(f"{int(round(v))}")
extra = " ".join(open(f, encoding="utf-8").read() for f in (".audit/final_audit_cap_check.out.txt",
      ".audit/final_audit_cap_bootstrap.out.txt", ".audit/microbeatlas_stage1_report.out.txt", ".audit/final_audit_20261219.md"))
S = re.sub(r"(?<=\d),(?=\d{3})", "", rd_before) + "\n" + re.sub(r"(?<=\d),(?=\d{3})", "", norm(rt_before)) + "\n" + extra + "\n" + " ".join(sorted(vals))
# derived numbers quoted in the text, each recomputed here from the CSVs
t = pd.read_csv(".audit/final_audit_cap_bootstrap.csv", index_col=0)
CS, CN, MC, MA = t.index[0], t.index[1], t.index[3], t.index[2]
der = {"gap capped": t.loc[CS, "U"] - t.loc[MC, "U"], "gap none": t.loc[CN, "U"] - t.loc[MA, "U"], "gap first": t.loc[CS, "U"] - t.loc[MA, "U"],
       "Compendium U drop": t.loc[CS, "U"] - t.loc[CN, "U"], "acc gap capped": t.loc[CS, "accuracy"] - t.loc[MC, "accuracy"],
       "ratio gap": (t.loc[CS, "U"] - t.loc[MC, "U"]) / (t.loc[CS, "U"] - t.loc[MA, "U"])}
for k, v in der.items(): print(f"   derived {k}: {v:.4f}")
S += " " + " ".join(f"{v:.3f} {v:.4f}" for v in der.values())

def added(old, new):
    return [l[2:] for l in difflib.ndiff(old.split("\n"), new.split("\n")) if l.startswith("+ ")]

def tokens(line, pt):
    t = re.sub(r"`[^`]*`", " ", line)
    t = re.sub(r"\d{1,2}/\d{1,2}(/\d{4})?", " ", t)
    if pt:
        t = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", t)
        t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    else:
        t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    return [(m.group(0), t[max(0, m.start() - 40):m.end() + 25].strip()) for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", t)]

for label, old, new, pt in (("README", rd_before, rd_new, False), ("roteiro", rt_before, rt_new, True)):
    miss, n = [], 0
    for line in added(old, new):
        pt_line = pt and not line.lstrip().startswith(">")
        for tok, ctx in tokens(line, pt_line):
            n += 1
            cands = {tok, tok.rstrip("0").rstrip(".") if "." in tok else tok}
            if not any(re.search(r"(?<![\w.])" + re.escape(c) + r"(?![\d])", S) for c in cands):
                miss.append((tok, ctx))
    print(f"\n{label}: {n} number tokens on added or changed lines, {len(miss)} not found in any source")
    for tok, ctx in dict.fromkeys(miss): print(f"   {tok:>8}  ...{ctx}...")
    dashes = [c for c in ("\u2014", "\u2013") if any(c in l for l in added(old, new))]
    print(f"   dash characters on added lines: {dashes or 'none'}")
print("\nGenerated tables missing:", bad)
