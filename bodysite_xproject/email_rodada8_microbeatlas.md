**Subject:** MicrobeAtlas: what the metadata shows, and one question

---

Hi Professor Rosen,

Thank you for pointing me to MicrobeAtlas. So far I have only looked at its metadata. I downloaded three metadata files (567 MB), no OTU table, and I trained no model.

**What I checked.** I fixed three criteria before downloading. All three pass.
- **Project id:** 99.4% of the runs have a BioProject accession.
- **Body sites:** all 6 PRIME sites are present, each with many projects (Nasal has the fewest, 30; Gut has 1,224).
- **Instrument:** 97.62% of the labelled runs have the instrument model (2.4% say unspecified).

I labelled a run with a body site when its environment terms include human and a single site term. That gives 431,854 labelled runs in 1,849 projects. I read the term "nose" as Nasal and "lung" as LowerAirway, which is an assumption. I could not check it, because no run shared with PRIME carries the nose term. The filtered OTU table is a subset of these runs of unknown size, so the counts are upper bounds.

**Project and site.** I computed the same project-label association as for the Compendium, from the metadata only. It is a count and not a model test: no model was trained, so there is no score on held-out projects, no study fingerprint and no PCA or DEBIAS-M result yet. The cap means at most 200 randomly drawn runs per project, which is how the Compendium set I scored is built.

| Database (label) | Runs | Majority-label accuracy | U(label given project) | Runs in one-label projects |
|---|---|---|---|---|
| Compendium (region), cap 200 | 37,378 | 0.992 ± 0.003 | 0.983 ± 0.007 | 95.9% |
| MicrobeAtlas (body site), cap 200 | 162,035 | 0.972 ± 0.004 | 0.950 ± 0.007 | 92.7% |
| Compendium (region), no cap | 78,279 | 0.978 ± 0.016 | 0.942 ± 0.034 | 88.0% |
| MicrobeAtlas (body site), every run | 431,854 | 0.920 ± 0.019 | 0.843 ± 0.038 | 77.8% |

Majority-label accuracy is the share of runs whose label is the most common label of their project; it is a lookup and not a trained model. ± is the standard deviation of a bootstrap over projects (10,000 draws). The capped MicrobeAtlas row is the mean of 5 random draws.

- **Most projects have one site in both databases:** 95.1% in MicrobeAtlas and 96.2% in the Compendium.
- **With the same cap, body site is a little less tied to the project than region is.** The gap in U is 0.033, which is 3.6 times its standard deviation.
- **Without any cap the gap is 0.099, which is 1.9 times its standard deviation.** The value of U depends on how heavily the largest projects are sampled, so a comparison between databases needs the same cap.

**Instrument.** The family tells little about the site: U(site given family) is 0.075 with every run and 0.036 with the cap, against 0.055 for region in the Compendium. MicrobeAtlas has 13 families against 7, and MiSeq holds 44.0% of the runs (53.4% with the cap) against 84.9%. So a correction by instrument would have more to act on than it had in the Compendium. This is my inference, not tested.

**Overlap with our databases.** Only 3 of PRIME's 111 projects have runs in MicrobeAtlas, and 99.2% of those 25,714 runs are from the American Gut Project. The other 108 PRIME projects have no run there. Still, the shared runs are 48.7% of PRIME's runs, so MicrobeAtlas could serve as a new test set for body site only with those runs left out. It is not independent of the Compendium: 72.1% of the Compendium runs I scored are also in MicrobeAtlas.

**Question.** The next step is the OTU table (3.3 GB) and the taxonomy file (935 MB), about 4.2 GB in total, and installing two Python packages to read the BIOM format (h5py and biom-format). The counts are OTUs at 97% identity, so I would sum them to genus. Training on all 431,854 runs is not feasible on my machine, so I would subsample projects with the same cap of 200 runs. I would then run raw genus, PCA(32) and DEBIAS-M with the same metrics as before, and also report the results without the 3 projects shared with PRIME and without the runs shared with the Compendium.

Do you want me to go on with this, or should I stay with PRIME and the Compendium?

Best,
Vinícius
