# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Research code (EESI Lab, Prof. Gail Rosen) for removing inter-study noise from microbiome data.
Body site is the test target: a good method lowers the **study control** (a forest that guesses the
study) without lowering **LOPO** (body-site accuracy on studies never seen in training).

- `bodysite_xproject/`: current work. All commands below run from this folder.
- `bootstrap_ssl/`: phase 1 (seasonal allergies, self-training). It is closed; the root `README.md`
  explains why.

`bodysite_xproject/README.md` is the lab notebook. Each meeting round has a section with its
design, results tables (each number cites its CSV), reading and caveats. `TAREFAS_rodadaN.md` lists
each round's tasks, and `email_rodadaN.md` holds drafts to Prof. Rosen.

Meeting records:

- `resumo_reuniao_DDmes.md` holds each meeting with Prof. Rosen: the tl;dv summary as pasted, plus
  where the answers are. Meetings so far: 06/10, 27/10, 03/11 and 24/11; the next one is on 21/12/2026
  (Monday, 16h).
- `roteiro_reuniao_after_DDmes.md` is the Portuguese cheat sheet for the meeting after that date.
- The README section "Assessment: what changed since the DD/MM meeting" holds the review of each
  meeting.

When the user pastes a new tl;dv summary, also save it as a new `resumo_reuniao_DDmes.md`.

DEBIAS-M (the batch-correction paper from the 24/11 meeting) is installed in its own environment,
`C:\Users\vinic\venvs\debiasm`, run with `C:\Users\vinic\venvs\debiasm\Scripts\python.exe`. It is
kept apart because it needs numpy 1.26, and the main environment is on numpy 2.2. Rerun any
baseline in that environment before comparing.

## Commands

There is no test suite, linter or build step. Scripts are run directly with `python`.

```bash
cd bodysite_xproject
pip install -r requirements.txt
python main.py --config config.yaml   # full LOPO / mixed / study-control run -> outputs/
```

Experiments in `experiments/` are standalone scripts with `argparse`. Each docstring gives its run
line, inputs and outputs. They insert the project root into `sys.path`, use relative paths, and
assume the working directory is `bodysite_xproject/`. Examples:

```bash
python experiments/ablation_seeds.py --config config.yaml --rank genus --seeds 0 1 2 3 4
python experiments/paper_methods.py --base prime --smoke   # quick check: few projects, 3 epochs, 20 trees
python experiments/paper_methods.py --base compendium --conditions M0 --seeds 0 --no-negative --subdir reproduce_check
```

Never use `--subdir reproduce` on the Compendium: that folder holds the saved M0/M2 baseline, and a
run there overwrites it (the script now refuses). paper_methods' checkpoint key is `name|seed` only,
so a rerun in a folder that already has the row replays it without training: use a fresh `--subdir`.

To verify a change, use the script's `--smoke` flag where it has one (`paper_methods.py`,
`compendium_model.py`). Otherwise rerun one seed of a saved condition and compare it with the saved
CSV. LOPO and study control should match to about 0.005; PRIME reproduces exactly.

Full runs are long on CPU: about 17 min per autoencoder seed on PRIME, and about 30–60 min per
raw-genus seed. Run them in the background. Long scripts checkpoint to `checkpoint.jsonl` and resume
on rerun, and they call `keep_awake` to stop Windows from sleeping.

## Architecture

**Data path:** `data.load_dataset(config)` → `ingest_prime.load_prime`, which fetches from the PRIME
API and caches in `data/prime/`. It then drops zero-depth samples, applies `normalization`
(`none` = raw counts, the default by the professor's decision), maps body sites with `harmonize.py`,
and returns `X` (samples × taxa DataFrame) and `meta` (`sample_id`, `site_std`, `project`).
`project` is the real BioProject. The taxonomic rank comes from `config["prime"]["rank"]`.
`config.yaml` is at phylum; `exclude_low_quality.rank_config(config, "genus")` (or
`config_genus.yaml`) switches to genus, which is what most recent work uses.

**Evaluation (`validate.py`), used by every experiment:**

- `audit_design`: keeps body sites in ≥ `min_projects_per_site` (5) studies. That gives 96 studies
  and 47,382 samples from 111 studies and 52,826 samples.
- `lopo`: leave one project out, for projects with ≥ `min_test_samples` (25), so 92 are held out.
  It reports pooled balanced accuracy and macro-F1.
- `mixed_cv_baseline`: stratified 5-fold that mixes studies, an upper bound. The gap is mixed minus
  LOPO.
- `project_control`: the study control. It is a stratified 3-fold over the samples (studies are
  mixed across folds) of the studies with ≥ 40 samples (87).
- `_rf(config)`: all of them use a `RandomForestClassifier(**config["rf"])` with balanced class
  weights.

**Shared experiment helpers.** Import these instead of re-implementing them:

- `ablation_unassigned`:
  - `run_condition(X, meta, config, name, drop, normalization)` → `(row, lopo_result)`, the standard
    metrics row;
  - `unassigned_columns`;
  - `load_checkpoint` / `append_checkpoint`;
  - `keep_awake`.
- `ablation_seeds.seeded(config, seed)` sets both the forest seed and the fold seed. Comparisons are
  paired by seed, using seeds 0–4.
- `exclude_low_quality.rank_config` switches the taxonomic rank, as above.

**Autoencoders (`experiments/dl_extended.py`):**

- `FlexAE` has three variants:
  - M0: plain;
  - M1: study adversary with gradient reversal;
  - M2: study one-hot concatenated at the decoder input.
- `transform(X, kind)` prepares the input. The default is log1p(counts / depth × 10⁴).
- `train(...)` takes the configuration from `DEFAULT` (latent 32, 30 epochs).
- The 32-dimension latent goes into the same random forest and metrics. Pre-training is
  transductive: it sees counts and study ids of held-out studies, never their body-site labels.

**Other databases, never merged with PRIME:**

- Compendium: `compendium_load.py` → `outputs/round6/compendium/`, scored by
  `compendium_model.py`. It is gut only, so the target is world region, with 10 GroupKFold folds by
  project.
- curatedMetagenomicData: `curated_load.py` reads its `.rda` files with the Python `rdata` package,
  without R, → `outputs/round7/curated/`, scored by `curated_model.py`. Its input is shotgun relative
  abundance.
- `paper_methods.py`: the scDifformer-inspired variants (rank, mask, filter) across all three
  databases.

## Batch-correction methods to keep on the radar

This is the standing list of correction methods. Check it before proposing a new method or baseline,
and add to it when a search finds a better one (with a source and the date). It comes from literature
searches on 2026-11-29, read from excerpts: read the original paper before quoting a number from it.
The learning plan for these methods is `bodysite_xproject/roteiro_estudos_ML.md` (Portuguese, weekly
checklist). Keep the two in sync: a method added here also gets a line in that note's study table.

| Method | Idea | Caveat | Status here |
|---|---|---|---|
| ComBat, limma `removeBatchEffect`, BMC | Location/scale adjustment per batch | Needs the batch label; only adjusts a few moments | Not tested |
| MMUPHin | ComBat extended to microbiome | Assumes zero-inflated Gaussian, so fits some transformed relative abundances only | Not tested |
| ConQuR | Two-part conditional quantile regression (zeros and abundance) | Needs a known batch variable; a poor reference batch can distort | Not tested |
| DEBIAS-M | Per-microbe, per-batch factors learned jointly with the prediction; leave-one-study-out | Designed for case-control phenotypes, so check it on body-site classes | Tested on Compendium, defaults, 5 seeds (`debiasm_compendium.py`, own venv): study control −0.075 but region LOPO −0.085, a trade; README "DEBIAS-M on the Compendium". PRIME (`debiasm_prime.py`, 10-fold proxy, 5 seeds): study control −0.024, balanced accuracy −0.050, fails (README "T4 results") |
| Percentile normalization | Normalizes by each study's control distribution | Likely needs control samples per study, which body site lacks (inference, unconfirmed) | Not tested |
| DANN, CORAL, GroupDRO, IRM | Domain-generalization methods | In DomainBed, none beat ERM by more than 1 point under equal conditions; model selection is part of the method | M1 is a DANN-style adversary |
| GDmicro, masked self-supervised AE | Deep adaptation network with GCN; masked pre-training on gut metagenomes | Gut shotgun data; AUC fell 0.803 to 0.609 across datasets for GDmicro | `paper_methods.py` covers masks only |

Rules when evaluating any of them:

- Score with LOPO and the study control together (see the pitfalls below), seeds paired, success
  criterion fixed before running, with the metrics and comparators of the next section.
- Treat the held-out study as an unseen batch. Say whether the method needs its batch label, and
  whether it uses body-site labels to correct (leakage risk).
- Correction before training is not guaranteed to help: the sources disagree (BMC/limma helped in one
  benchmark; uncorrected pooling beat ComBat in a thesis; no overall winner among ConQuR, MMUPHin and
  ComBat in a 2025 comparison). Always run the uncorrected baseline beside it.
- Known gaps in the searches: no benchmark found with ComBat-seq or percentile normalization, and DANN
  applied to microbiome was not searched.

## Standing comparators and the metrics every table reports (user's decision, 12/12/2026)

**Comparators.** From now on, report every new method beside three arms run on the same samples,
folds and seeds: raw genus (A), PCA at 32 dimensions, and DEBIAS-M. Do this on both PRIME (body site)
and the Compendium (world region). State on 12/12/2026 (update a cell when it is run):

| | PRIME (body site) | Compendium (world region) |
|---|---|---|
| PCA(32) | Done: P0, P1, N0, 5 seeds (`linear_controls.py`; README "Linear controls for the autoencoders") | Done: P0, P1, 5 seeds, on D's frozen folds (`compendium_linear.py`; README "T1 results") |
| DEBIAS-M | Done, 5 seeds, on the frozen 10-fold proxy by study, not LOPO (`debiasm_prime.py`; README "T4 results"): fails, balanced accuracy −0.050 | Done, 5 seeds (`debiasm_compendium.py`; README "DEBIAS-M on the Compendium") |

**Metrics.** Every results table reports these, each as mean ± SD over the paired seeds (0–4), with
the seed count:

- accuracy;
- balanced accuracy;
- F1, weighted by class support (the plain "F1"; ask Prof. Rosen if she means another average);
- macro F1;
- micro F1. With one label per sample it equals accuracy exactly: show it anyway and say so under the
  table;
- standard deviation of each metric over the seeds. A number computed once, without seeds, gets the SD
  of a bootstrap over projects instead (as in `experiments/project_region_analysis.py`).

These apply to the target metrics (LOPO, mixed); the study control is reported as before, with its
balanced version (see the pitfalls). The CSVs that `validate.py` writes hold only balanced accuracy and
macro F1 for LOPO, so the other columns need the saved per-sample predictions or a rerun. Never leave
a column blank without saying why.

## Pitfalls specific to this project

- `data/` and every `outputs*/` folder are gitignored, so results live only on disk. Baselines are
  read from saved CSVs:
  - `outputs_seeds_round5/ablation_seeds.csv` (raw genus);
  - `outputs_dl/round5/dl_runs.csv` (M0, M2);
  - Compendium: A from `outputs/round6/compendium/model_runs.csv`; M0/M2 from
    `outputs/round7/compendium/reproduce/runs.csv` (the round 6 M0/M2 did not reproduce, README
    round 7 "Checks").
- Compendium folds depend on the numpy version. sklearn's GroupKFold breaks ties between
  equal-sized projects with an unstable sort, so numpy 1.26 (DEBIAS-M environment) and 2.2 put 166
  of 275 projects in different folds, and A's region LOPO is 0.231 against 0.246 on the same forest
  (audit 12/12/2026, verified). New Compendium arms read the frozen partition
  `outputs/round6/compendium/folds_groupkfold10.csv` (written by `experiments/compendium_folds.py`
  in the DEBIAS-M environment, the partition of the saved DEBIAS-M runs). `seeded()` does not change
  these folds; it changes only the forest and the stratified folds of mixed and the controls.
- Numbers move with library versions (a numpy/sklearn change moved every metric once; see the
  README) and with numerical input details: integer versus float32 counts changed Compendium M0/M2
  by about 0.01. Rerun a baseline before pairing new runs with old files.
- `paper_methods.py` refuses to run unless `max_unassigned_fraction` is `null`, the pipeline
  default.
- The American Gut Project (PRJEB11419) is 65% of the study-control samples. Body site alone predicts
  the study with 0.665 accuracy, so read the study control together with its balanced version and
  its version without that project (`experiments/fingerprint_diagnosis.py`).
- Study and body site are confounded (57 of 87 studies sample one site), so removing study signal
  usually costs LOPO too. Report both metrics together, never one alone.
- In GroupKFold evaluations, filtering samples reassigns projects to folds. Hold the folds fixed when
  comparing filtered against unfiltered (`filter_fixed_folds.py`).
- The repository is in OneDrive. Some files (`RUNBOOK.md`, `requirements.txt`, `harmonize.py`) can be
  cloud-only placeholders that fail to read until they are downloaded.

## Working conventions with this user

- Talk to the user in Portuguese. Write README sections, notes and emails to Prof. Rosen in English.
- Do only what was asked. Propose extra analyses separately, and keep them out of the deliverable.
- Ask before installing packages (R especially), and before downloading large data.
- Never commit, and never send or draft emails in a mail client, unless asked.
- Fix the success criteria before running. Report seed counts and paired differences, and check
  every number written in the README against its CSV.

## Routine when the user sends tl;dv meeting notes

When the user pastes the tl;dv summary of a meeting with Prof. Rosen, do these steps without being
asked again:

1. **Map the action items.** List each item and its status: done, partly done or not done. Cite
   the README section or CSV that answers it.
2. **Compare before and now.** Take the state at the previous meeting (baselines and the best
   settings then) and set it against the best results since. Read the numbers from the saved CSVs;
   never recall them. Always give LOPO and study control together, with seed counts and paired
   differences.
3. **Judge the size honestly.** Say plainly when a gain is small, within seed noise, or a trade,
   for example recall up while precision falls, or more studies worse than better. Separate what
   changed for real from what did not. Check each claim against every arm before writing it, so
   that a sentence like "no change exceeds X" is not contradicted by one arm.
4. **Say what can be changed.** Name what the results point to as the bottleneck (representation,
   labels, small classes, the study/site confound), and what that implies for the method.
5. **Propose the next tests.** For each test, give the question it answers, its success criterion
   fixed in advance, its cost in CPU hours, and the order in which to run them. Keep these as
   proposals: do not run anything until the user agrees.
6. **Record it.**
   - In the README, add a section "Assessment: what changed since the DD/MM meeting", in English.
   - In the user's Portuguese meeting cheat sheet (the Portuguese artifact page or roteiro of that
     round), add a short block in Portuguese with a ready English sentence to say in the meeting.

   Report the assessment to the user in Portuguese.

## Experiment cards, the ledger and the review subagents (added 24/12/2026)

The conventions above (criteria fixed before running, every number checked against its CSV, both
metrics together) are now backed by files and subagents, so they do not depend on being remembered.

- `bodysite_xproject/cards/` holds one card per experiment, from `_template.md`. A card carries the
  question, the arm, the folds, the baselines, **one** primary metric and a **numeric** decision
  rule. `Status: frozen` means it is closed to edits: a design change after freezing opens a new
  card. Results go in `<id>.result.md`, never in the card. Never change a metric or a rule after seeing a number.
- `bodysite_xproject/LEDGER.md` is the index of claims: one row per claim, each naming the CSV that
  supports it and its status. New claims get a row before they go into the README, an email to
  Prof. Rosen or the paper; claims from rounds 1-9 are only in the README. It also tracks the holdout budget.
- The `experimento-novo` skill opens and freezes a card. `fechar-experimento` applies the rule, runs
  the controls and writes the ledger row and the README section. The user can type them as commands,
  or the orchestrator starts them.
- Subagents in `.claude/agents/`: `critico` (vetoes a design before it runs, read-only),
  `verificador` (negative controls on a finished run), `estatistico` (paired seeds, intervals,
  applies the stated rule), `reprodutor` (rebuilds a result from its card, blind to the original).
  Each runs in its own context and sees only this file, its own prompt and the files it reads, so
  the card and the saved CSVs are how they learn anything: keep both current.

### Orchestrator: choose the subagent from the task

The main conversation is the orchestrator. The user describes a task or a test in their own words and
does not name an agent. Pick the route from this table, say in one Portuguese line which one you chose
and why, and start it. If the user names an agent, use that one.

| What the user describes | Route |
|---|---|
| A new method, arm or test they want to run | `experimento-novo` skill (it calls `critico`) |
| A doubt about a design, leakage, folds or baselines, with nothing run yet | `critico` |
| "Did it beat the baseline?", comparing arms or seeds from saved CSVs | `estatistico` |
| A result that looks too good or odd, or a request for controls | `verificador` |
| A finished run of a frozen card, ready to be recorded | `fechar-experimento` skill (it calls `estatistico`, then `verificador`) |
| A result about to go to Prof. Rosen or the paper | `reprodutor`, once the experiment is closed |
| Ideas for methods, literature, code, README, emails, meeting notes | No subagent: do it here |

- A task that spans several rows goes in this order: design, run, statistics, controls, record,
  reproduce. Stop at the first step that blocks or fails and report it.
- The orchestrator runs the experiment itself, after the card is frozen. Subagents do not see this
  conversation: give each one the card id, the file paths and the exact question. Never give
  `reprodutor` any result number.
- If two routes fit and the choice changes cost or outcome, ask one short question. Otherwise choose.
- Choosing a route is not permission to spend. Ask before a full run, giving its CPU hours, and before
  freezing a card: the user confirms the metric and the decision rule.
- Report what each subagent concluded, including a block or a failed control, without softening it.
