# What each database offers, and what is missing

Round 6. Three databases were run with the current model (README, "Round 6"). "Checked" means read in the source named in the row, or measured here. Anything not
confirmed is written as such. The databases are never merged: their preprocessing differs.

## Databases we have run

| | PRIME (current base) | Human Microbiome Compendium | curatedMetagenomicData | MicrobeAtlas (metadata only, added 17/12) |
|---|---|---|---|---|
| Reference | Database paper, PMC12807763 | Abdill et al., Cell 2025, doi:10.1016/j.cell.2024.12.017 | Waldron lab, Bioconductor package (Pasolli et al., Nat Methods 2017) | microbeatlas.org, University of Zurich; companion data for Rodrigues, Tackmann et al. (the page cites 2025 and 2026); paper not read |
| Version used | Cached table (`data/prime/`) | Zenodo record 22035984, v1.1.2, CC BY 4.0 | Sample metadata from the package's devel branch; newest relative-abundance file of each study (`meta.csv` has the release) | MicrobeAtlas 1.0, MAPv3 (mapref-3.0), MAPseq v1.2.6 (site footer). Three metadata files downloaded 16/12 (`data/microbeatlas/metadata_2026-12-17/`, dated 29/01/2026 by the server); the OTU table was not downloaded |
| Samples, as downloaded | 52,826 with counts | 168,464 | 22,593 | None downloaded. The metadata list 2,254,619 samples in 2,690,735 runs; the landing page says 2,056,412 analysed samples; the filtered table's count is not stated |
| Projects | 111 | 482 | 93 studies | 51,183 BioProjects in the run table; the landing page says 51,772 projects |
| Used in the model | 47,382 samples, 96 projects, 6 body sites | Pre-training: 93,612 samples, 326 projects (filters below). Scored: 37,492 samples, 275 projects, 7 world regions | Pre-training: 22,584 samples, 93 studies. Scored: 22,387 samples, 93 studies, 3 body sites | Not run |
| Raw genus, new projects (balanced accuracy) | 0.626, body site | 0.245, world region (chance 0.143). Not comparable with PRIME: different target | 0.939, body site (chance 0.333). Only 3 sites, 94% stool: an easier test than PRIME | Not run |
| Body site per sample | **Yes** | **No.** Gut only; `sample_type` exists per project and is mixed in some | **Yes.** Stool 86 studies, oral cavity 9, skin 6; vagina 3, nasal cavity 1, milk 1 | **Partly.** No body-site field: terms extracted from the submitters' metadata (`animal;human` plus one of gut, oral, skin, urogenital, nose, lung). 431,854 human runs have exactly one term and are not RNA-seq; projects: Gut 1,224, Oral 334, Skin 154, Urogenital 125, LowerAirway 116, Nasal 30. On 25,714 runs shared with PRIME: stool 97.0% Gut, skin 93.8% Skin, oral cavity 100% Oral; Nasal not validated |
| Project id per sample | Yes | Yes | Yes, `study_name` | Yes, for 100% of runs (BioProject in `runs.info.tsv.gz`) |
| Country / region | `Country`, `Continent` | `iso`, UN SDG `region` | `country` | Latitude and longitude parsed for 64.6% of samples (58.9% of the labelled human ones); no country or region field read |
| 16S region | `Variable_Region`, 13 of 96 studies Unknown | `amplicon` per project, inferred; blank for 73 of 482 | Does not apply: shotgun | Not checked. The run table has `AdapterPrimer`; the technology column is amplicon for 2,367,919 runs and WGS for 260,850 |
| Instrument | Yes | Yes | Not checked | Yes, for 100% of runs (model name). Among labelled human runs: MiSeq 44.0%, HiSeq 26.6%, 454 16.1%, Ion Torrent 4.0%, others 9.3% |
| Extraction kit, bead beating | Not used so far | `kit`, `bead_beating` per project | Not checked | Not in the columns read |
| Phenotype | `Phenotype`, per sample | `condition` per project; BioSample tags in `tags.tsv.gz` (not downloaded) | Not checked | Not checked. The third column of `samples.env.info.tsv` (header `_`) mixes disease terms ('disease' 61,266 entries, 'healthy' 47,947) with the site terms |
| Pipeline | Uniform (database paper) | DADA2, one pipeline; ASVs classified together in 1.1.x | Uniform: MetaPhlAn3 on all studies | MAPseq maps SSU reads to MAPref 3.0 OTUs at 90 to 99% identity; processing not read in detail |
| Taxonomy | SILVA 138.2, Greengenes2 | SILVA 138.2, Greengenes2 | MetaPhlAn3 marker database, not SILVA | MAPref 3.0 with NCBI taxonomy (`otus.info.tsv`); a SILVA mapping is offered (`otus.silva.csv`) |
| Genus columns | 4,593 | 4,680 | 555 | None: the columns are OTUs (480,990 taxa on the landing page); genus would be built by summing OTUs |
| Reads with no phylum (pooled) | 3.0% (96 modelled studies) | 9.6% (all 482 projects) | Not available: relative abundance of assigned taxa only | Not available: no OTU table read |
| Reads with no domain (pooled) | 1.8% | 2.0% | Not available | Not available |
| Projects above 10% no-phylum reads | 8 of 96 | 66 of 482 | Not available | Not available |
| Median project, no-phylum reads | 0.05% | 0.02% | Not available | Not available |

Sources: `outputs/read_assignment_by_study.csv`, `outputs_dl/data_inventory.csv`,
`outputs/round6/compendium/filter_steps.csv`, `data/compendium/README.md`,
`outputs/round7/curated/filter_steps.csv`, `outputs/round6/curated/`. The reads-with-no-phylum
rows use the same definition for both (`d__Bacteria;__` and similar in PRIME, `Bacteria.NA...` and
similar in the Compendium), but the two tables cover different material.

**MicrobeAtlas column (added 17/12).** It comes from the download and landing pages and three metadata
files only. No OTU table was read and no model was run, so it is not a database we have run: rows about
reads, genus columns and the model say "Not run" or "Not available". Its body-site terms are extracted
by MicrobeAtlas from the submitters' metadata and are checked only on runs shared with PRIME, 99.2% of
them from the American Gut Project. Overlap by run id: 3 of PRIME's 111 projects (25,714 runs, 48.7% of
its runs) and 74.5% of the Compendium's 275 projects (72.1% of its 37,492 drawn runs) are in
MicrobeAtlas. Sources: `.audit/microbeatlas_metadata_check.out.txt`, `.audit/microbeatlas_explore.out.txt`
and the README, "MicrobeAtlas as a candidate database".

**Unassigned reads are not lower in the Compendium.** The median project is cleaner, but the pooled
share is about three times PRIME's. At the 27/10 meeting "the other database has fewer unassigned"
may have meant the students' database, which we have not seen, so this does not contradict it.

## Compendium: filters applied

`outputs/round6/compendium/filter_steps.csv`, `experiments/compendium_load.py`.

| filter | samples | projects | taxa |
|---|---|---|---|
| As downloaded | 168,464 | 482 | 4,680 |
| ≥ 10,000 reads | 151,683 | 478 | 4,680 |
| ≤ 10% of reads with no phylum | 121,625 | 451 | 4,680 |
| Taxa ≥ 1,000 reads and in ≥ 100 samples | 121,625 | 451 | 1,466 |
| Project `sample_type` is exactly "stool" (ours) | 93,612 | 326 | 1,466 |

**One count differs a lot from the paper.** The preprint removes 943 samples with the no-phylum
filter and ends with 150,721 samples and 1,422 taxa. The same rule on v1.1.2 removes 30,058. The
preprint describes an earlier release, classified differently (`CHANGELOG.md`), but we have not
confirmed that this explains the difference, and we did not read the Cell version's Methods. These
reads concentrate in projects whose 16S region could not be identified: 73% of their samples
exceed 10%, against 6% in V4 and 2% in V3-V4. The depth and taxa filters agree with the paper
(151,683 vs 151,703 samples; 1,466 vs 1,422 taxa).

## Other candidates

Criteria: uniform processing, peer-reviewed, public download without a request, project id and body
site per sample. Only curatedMetagenomicData was run: its R files were read with the Python `rdata`
package (installed with pip), without R. The others need software not installed here, or could not
be accessed.

| database | what the sources state | body site | project id | access | status |
|---|---|---|---|---|---|
| curatedMetagenomicData | See the first table | | | | **Run** (README, "Round 6") |
| Qiita / redbiom | 16S contexts defined by processing; metadata noisy; the client is labelled alpha | `sample_type`; values are noisy | Not confirmed | `pip install redbiom`. The host answered 403 to a plain request; not tested with the client | Possible. Terms of use and human sample counts not confirmed |
| HMP16SData | V1-3: 2,898 samples; V3-5: 4,743. Oral, skin, urogenital, GI, airways | **Yes** | Not stated; looks like one programme, with several run centres | R package. Artistic-2.0 | Good labels, but no between-study test |
| Forensic Microbiome Database | 20,820 samples, 95 or 96 projects (the paper gives both), 54 body sites. SILVA v123. Excludes samples labelled with disease | Yes | Project level | Site refused the connection; no bulk file listed | Not accessible now. The paper says both "single pipeline" and "each project processed separately" |
| MiCoDa v2 | "Hundreds" of studies, all environments, re-processed. CC BY 4.0 | Not stated | Accessions | Web selection and a metadata API; data URLs not stated | Not confirmed for human samples |
| MicrobeAtlas 1.0 | MAPseq v1.2.6, MAPv3. OTUs at 97%; landing page: 2,056,412 samples, 51,772 projects. Filtered OTU table 3.3 GB | Not a field: terms in the third column of `samples.env.info.tsv` (header `_`); the 6 PRIME sites have 30 to 1,224 projects | BioProject accession for 99.4% of runs (0.6% hold the placeholder `-`) | Open download, no request; the pages need a browser (JavaScript) | Metadata checked 16/12 (README, "MicrobeAtlas as a candidate database"); OTU table not downloaded |
| GMrepo | "Human gut metagenomes" | Gut only | Not readable | The pages load only with JavaScript | Not assessed; adds no body site |
| Students' database | Presentation pending from Gail | Unknown | Unknown | Pending | Waiting |

**Recommendation.** curatedMetagenomicData is now usable for body-site LOPO without R, but with only
3 sites at ≥ 5 studies and 94% stool it does not replace PRIME's 6 sites. Results are in the README,
"Round 6".
