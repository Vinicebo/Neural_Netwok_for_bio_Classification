"""Check every number in the round 8 email drafts against the README (and the audit outputs).

A token passes when the same string appears in README.md or in a text file under .audit/ or in the
result folders' summary text. Tokens that do not pass are printed with their line, for a hand check
(derived values such as 4.2 GB are expected there). Run from bodysite_xproject/:
    python -I .audit/email_rodada8_check.py email_rodada8.md email_rodada8_microbeatlas.md
"""
import re
import sys
from pathlib import Path

src = [Path("README.md")] + sorted(Path(".audit").glob("*.txt")) + sorted(Path(".audit").glob("*.md")) \
    + [Path("resultados_projeto_regiao/summary.md"), Path("out_hmc_instrument_37378/audit.md")]
corpus = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in src if p.exists())
corpus = corpus.replace("\u2212", "-")
# rounded values behind the figures (resultados_email_rodada8/*.csv), as the email prints them
import pandas as pd
_pc = pd.read_csv("resultados_email_rodada8/perclass_seed0.csv")
corpus += "\n" + " ".join(f"{v * 100:.0f}%" for col in ("precision", "recall", "f1") for v in _pc[col])
_n = _pc[_pc.arm == "A"].groupby("database").support.sum()
corpus += f"\n{_n['Compendium']:,} {_n['PRIME']:,} {24858 / _n['Compendium'] * 100:.1f}%"
_pk = pd.read_csv("resultados_email_rodada8/predicted_counts_seed0.csv")
_d = _pk[(_pk.database == "Compendium") & (_pk.arm == "D")]
corpus += f"\n{int(_d[_d['class'] != 'Europe and Northern America'].predicted_as_class.sum())} " \
          + " ".join(f"{a} {b}" for a, b in zip(_d.predicted_as_class, _d.correct))
TOK = re.compile(r"[+\-\u2212]?\d[\d,]*\.?\d*%?")
for f in sys.argv[1:]:
    seen, miss = set(), []
    for n, line in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("**Figure") or line.startswith("**Attachment") or "](" in line:
            continue
        for t in TOK.findall(line):
            core = t.lstrip("+-\u2212").rstrip(".,")
            if len(core.replace(",", "").replace(".", "")) < 2 or core in seen:
                continue
            seen.add(core)
            if core.replace("\u2212", "-") not in corpus:
                miss.append((n, core, line.strip()[:110]))
    print(f"{f}: {len(seen)} distinct number tokens, {len(miss)} not found")
    for n, t, l in miss:
        print(f"  line {n:3d}  {t:>8}  | {l}")
