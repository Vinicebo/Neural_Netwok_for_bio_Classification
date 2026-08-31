"""Harmonization helpers: raw body-site strings -> controlled vocabulary, and a
project-of-origin proxy derived from the sequencing accession.

NOTE on the project proxy: the current dataset has no BioProject/study column, so we
approximate "project" by the accession archive prefix (ERR/SRR/DRR) plus a coarse numeric
bucket, which groups nearby submissions. This is good enough to demonstrate the
cross-project design; replace with a real study_id when moving to a curated source.
"""
import re

# Controlled body-site vocabulary, designed against the real PRIME vocabulary
# (94 Body_Site values -- see experiments/vocab_audit.py and
# outputs/prime_bodysite_vocab.csv), NOT guessed.
#
# ORDER MATTERS: first match wins. Two orderings are load-bearing:
#   - Nasal BEFORE Throat/Oral, so "Nasopharyngeal" is nose, not throat. (The old
#     rules put "pharyng" in Oral, which sent "Nasopharyngeal" to Oral while
#     "Nasopharynx" -- no 'g' -- fell through to Airway: the same anatomical site
#     landed in two different classes depending on spelling.)
#   - Throat BEFORE Oral, so "Oropharyngeal swab" (827 samples, Respiratory
#     System in PRIME) is not swallowed by Oral's "oral" keyword.
#
# The old single "Airway" class mixed nose (skin-like), oropharynx (mouth-like)
# and lower airway, and scored F1 0.12. It is now split into Nasal / Throat /
# LowerAirway, each of which independently clears min_projects_per_site=5.
_SITE_RULES = [
    ("Gut",         ["stool", "feces", "faeces", "rectum", "ileum", "ileal", "colon",
                     "cardia", "stomach", "bile duct", "gut", "intestin", "cecum",
                     "duoden", "jejun"]),
    ("Nasal",       ["nasal", "nasopharyn", "nostril", "nares", "turbinate"]),
    # Throat (oropharynx/pharynx/tonsil) is FOLDED INTO Oral, decided by the data:
    # held out as its own class it scored F1 0.008 with 82% of its samples predicted
    # Oral, and merging it raises Oral F1 from 0.70 to 0.77 (see
    # experiments/site_scheme_test.py, outputs_site_scheme/). At phylum level, across
    # studies, an oropharyngeal swab is an oral sample.
    # "squamous" was deliberately dropped: on its own it matched PRIME's bare
    # "Squamous" term (146 samples, Digestive System), pulling oesophageal tissue
    # into Oral. The specific OSCC/TSCC terms still match via "oral"/"tongue".
    ("Oral",        ["oral", "saliva", "tongue", "dental", "gingiva", "buccal",
                     "mouth", "plaque", "endodontic",
                     "oropharyn", "pharyngeal", "pharynx", "tonsil", "throat"]),
    ("LowerAirway", ["sputum", "bronch", "lung", "breath", "alveolar", "trachea"]),
    # "auxillary" is PRIME's own typo in "human auxillary vault" (16 samples).
    ("Skin",        ["skin", "scalp", "facial", "hand", "axillary", "auxillary",
                     "auditory", "gluteal", "nose", "perineum", "forearm", "toe"]),
    ("Urogenital",  ["vagina", "urine", "semen", "prostat", "ovary", "urethra",
                     "genital", "penis", "cervical cancer", "endometri"]),
    ("Milk",        ["milk", "colostrum"]),
    ("Blood",       ["blood", "plasma", "serum"]),
    # Conjunctiva used to sit in "Airway" -- PRIME classifies it as Visual System.
    # Eye has only 2 studies, so audit_design drops it; labelling it correctly is
    # still better than silently mixing it into a respiratory class.
    ("Eye",         ["conjunctiva", "ocular", "cornea", "eye"]),
]


def harmonize_site(raw: str) -> str:
    """Map a raw Body_Site string to a controlled category, or 'Other'."""
    if not isinstance(raw, str):
        return "Other"
    b = raw.lower()
    for label, keys in _SITE_RULES:
        if any(k in b for k in keys):
            return label
    return "Other"


def harmonize_site_column(raw_series):
    """Vectorized harmonize_site over a pandas Series. Returns
    (mapped_series, unmapped_counts): unmapped_counts is a {raw_value: count}
    dict of the distinct raw strings that fell through to 'Other', so callers
    can log them instead of silently discarding the information."""
    mapped = raw_series.map(harmonize_site)
    unmapped = raw_series[mapped == "Other"]
    return mapped, unmapped.value_counts().to_dict()


def project_id(sample_id: str) -> str:
    """Proxy for the study/project: accession prefix + coarse numeric bucket."""
    m = re.match(r"^([A-Za-z]+)(\d+)", str(sample_id))
    if not m:
        return "UNK"
    prefix, num = m.group(1), int(m.group(2))
    return f"{prefix}_{num // 1000}"
