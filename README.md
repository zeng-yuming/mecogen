# MeCoGen

Mechanism-conditioned generation of single-cell transcriptomes at unseen future time points.

* **Stage 1 (mechanism).** A gene-regulatory network over a small panel of core genes (Hill kinetics,
  transcriptional bursting) coupled to a gene-gated continuous-time Markov chain over cell states, fitted to
  the state composition of the training days; its simulated core genes are calibrated on the training days (M3).
* **Stage 2 (generator).** The downstream genes are generated conditionally on the Stage-1 core genes and state:
  a joint occurrence model (discrete diffusion over the binary activation mask) followed by a joint magnitude
  model (conditional flow matching on positive values).

Datasets: iPSC-to-cardiomyocyte differentiation (GSE175634), MEF reprogramming (Waddington-OT, GSE122662),
and stem-cell-derived islets (GSE114412).

## Install

```bash
pip install -e .
export MECOGEN_DATA=/path/to/mecogen_data      # processed data files (see "Data")
```

## Usage

```python
from mecogen.stage1 import ipsc
from mecogen.stage2 import Generator
from mecogen.datasets.ipsc import IPSCExpansion
from mecogen import metrics

s1 = ipsc.fit(train_days=[0, 1, 3, 5, 7])          # fit the mechanism on the training days
core, state = s1.predict(day=11, n=3000)            # core genes + states at an unseen day

exp = IPSCExpansion(2000)
core_tr, state_tr, Y_tr = exp.cells([0, 1, 3, 5, 7])
gen = Generator.fit(state_tr, core_tr, Y_tr, n_states=6)   # or Generator.load("checkpoints/ipsc_2000_main_s2.pt")
Y = gen.sample(state, core, seed=9000)              # 2000 downstream genes
```

Command line:

```bash
mecogen fit-stage1 ipsc --train-days 0,1,3,5,7 --out ipsc_stage1.json
mecogen generate   ipsc --stage1 ipsc_stage1.json --checkpoint checkpoints/ipsc_2000_main_s2.pt --day 11 --out day11.npz
mecogen predict    mef  --stage1 paper --split A --day 9 --out mef_A_day9.npz      # Stage-1 parameters used in the paper
```

## Prior-knowledge GRN

`mecogen.grn` provides the compact signed GRN a mechanism starts from. The network is fixed before the
kinetic parameters are fitted and uses no expression data.

* **Knowledge graphs** (no credentials needed): `grn.kg.prior_network(genes, species)` returns the directed,
  signed STRING regulatory edges among the genes; `grn.kg.go_annotations` and `grn.kg.tf_flags` return Gene
  Ontology annotations. These edges are candidates, not evidence.
* **Two-stage literature curation** (Claude API): the construction agent identifies the core regulatory genes
  and records experimentally investigated interactions (regulator, target, sign, finding, assay, context,
  reference); a separate verification agent re-reads every cited source, judges evidence, direction, sign and
  context, and looks for conflicting reports. Both search PubMed, read abstracts and PubMed Central full text,
  and reject a citation whose text they have not retrieved in the same session. The construction and
  verification criteria are in `src/mecogen/grn/prompts/`.

```python
from mecogen import grn

prior = grn.kg.prior_network(["HES1", "NEUROG3", "NEUROD1", "PAX4", "NKX2-2"], "human")   # STRING candidates
r = grn.construct("human", cell_types="pancreatic progenitor, endocrine progenitor, beta, alpha, enterochromaffin",
                  context="stage-5 endocrine induction of stem-cell-derived islets")
v = grn.verify(r.table, species="human")
grn.write_edges(v.table, "scislet_grn_verified.csv")
```

```bash
mecogen grn-kg        --genes HES1,NEUROG3,NEUROD1 --species human --out prior.csv
mecogen grn-construct --species human --cell-types "..." --context "..." --out edges.csv
mecogen grn-verify    edges.csv --species human --out verified.csv
```

The agents need `pip install -e ".[grn]"` and Claude API credentials: `ant auth login`, or set
`ANTHROPIC_API_KEY`. A construction or verification run makes many API calls (default model
`claude-opus-5-5`), billed to that account. Setting `NCBI_API_KEY` raises the PubMed rate limit from 3 to 10
requests per second.

## Reproducing the paper

```bash
python scripts/reproduce_ipsc.py            # Table 1, iPSC-CM (days 11, 15)
python scripts/reproduce_mef.py             # Table 1 and Table 7, MEF (four rolling splits)
python scripts/reproduce_scislet.py         # Table 1, SC-islet (days 6, 7)
```

All three run the paper's evaluation protocol with the fitted Stage-1 parameters used in the paper
(`src/mecogen/paper/fitted/`) and generator checkpoints `checkpoints/<dataset>_2000_<split>_s<training seed>.pt`;
`--train` trains any missing generator with the paper's recipe, `--stage1 fit` re-fits Stage 1 on the training days.
`checkpoints/` holds the paper's own generator fits for iPSC-CM and SC-islet (training seed 2). Results are mean ± SD
over training seeds, each the mean of three generations; W2 = sqrt(2 S) is listed last because it does not see sparsity.

Retrained generators do not reproduce the paper's numbers digit for digit: on GPU the occurrence-model training is not
deterministic from run to run. On the smallest MEF training set (split A, 5,625 cells) its loss can stall at ~0.61 for
some seeds.

## Verification

The package was checked against the code that produced the paper, on identical inputs (exact array equality):

* Stage 1, all three datasets: simulator snapshots, the fits to the training days, the hazard correction (iPSC-CM, SC-islet), M3, and the
  final core genes and states (`tests/test_paper_stage1.py` checks the latter against the populations used in the paper).
* Stage 2: training of the occurrence and magnitude models (incl. the Sinkhorn term) gives identical weights on CPU;
  on GPU the magnitude model is identical, while the occurrence model differs between any two runs, the original code's
  included (`torch.use_deterministic_algorithms(True)` makes it repeatable). Sampling and scoring are identical.
* End to end with the paper's own generator fits: the iPSC-CM and SC-islet Table-1 rows of training seed 2 are
  reproduced exactly (every metric, every generation seed).
* GRN agents (`tests/test_grn.py`): the tool loop, the request parameters and the citation checks are tested
  against a mocked Claude API; `MECOGEN_NETWORK_TESTS=1` also queries PubMed, PubMed Central, STRING and QuickGO.

## Layout

```
src/mecogen/
  mechanisms/<dataset>/   model.py (simulator), params.json (fixed + initial parameters), fit.py (fit to training days)
  stage1/<dataset>.py     fitted mechanism + M3 calibration -> core genes and states at any day
  m3.py                   M3 calibration (shared)
  stage2/                 joint occurrence (mask.py) and magnitude (flow.py) models, Generator
  metrics.py              MMD, energy distance, Sinkhorn W2, KS, zero-fraction error
  datasets/               loaders for the processed data
  paper/                  evaluation settings and scoring used in the paper; fitted/ = fitted Stage-1 parameters
  grn/                    prior-knowledge GRN: kg.py (STRING, GO), literature.py (PubMed, PMC), agent.py
                          (construction + verification agents), prompts/ (criteria)
scripts/                  build the processed data files from the public data; reproduce the paper's tables
tests/                    pytest tests/; MECOGEN_SLOW=1 adds the Stage-1 fits, MECOGEN_NETWORK_TESTS=1 the web-service queries
```

## Data

The processed data (`data/`) and the generator checkpoints (`checkpoints/`) are distributed separately as
`mecogen_library_data.zip` and `mecogen_library_checkpoints.zip`; unzip both next to this repository (they unpack
into `mecogen/data` and `mecogen/checkpoints`). `scripts/build_*_data.py` rebuild the processed files from the public
GEO / Waddington-OT data.

## License

MIT (see `LICENSE`). The processed data are derived from the public datasets listed above; please cite the
original studies when using them.
