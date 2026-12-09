# NLRP3-Inflammasome-Allosteric-Atlas

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24925603.svg)](https://doi.org/10.5281/zenodo.24925603)
[![Verified Reproducible](https://github.com/jmbailey-bio/NLRP3-Inflammasome-Allosteric-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/NLRP3-Inflammasome-Allosteric-Atlas/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Preprint:** *Covalent and Non-Sulfonylurea Allosteric NLRP3 Inhibition vs. Downstream IL-1/Colchicine Therapy: 2026 Cryo-EM Forensics (9Q8V/9IHN/9Z03/8EJ4/7ALV/8RI2), Autoinflammatory Multi-Cohort Genomics, Indication-Stratified FAERS/DDI Safety, and CNS-vs-Peripheral Exit-Vector Design*

**Author:** Jacob M. Bailey (`Independent Researcher`, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)) | **Zenodo DOI:** [10.5281/zenodo.24925603](https://doi.org/10.5281/zenodo.24925603)  
**Date:** December 7, 2026  
**Preprint PDF:** [NLRP3_Inflammasome_Allosteric_Atlas_Preprint.pdf](NLRP3_Inflammasome_Allosteric_Atlas_Preprint.pdf) | **Markdown:** [NLRP3_Inflammasome_Allosteric_Atlas_Preprint.md](NLRP3_Inflammasome_Allosteric_Atlas_Preprint.md)

---

## Key Live-Verified Translational Findings

1. **Human Genetics, Purifying Constraint & 4-Cohort Autoinflammatory Transcriptomics (`scripts/01_genomics_and_geo_cohorts.py`):**
   - **gnomAD constraint:** `NLRP3` combines relative loss-of-function tolerance (`LOEUF = 0.6688`, `pLI = 8.40e-7`, `48` observed vs `91.29` expected pLoF variants) with strong missense purifying constraint (`mis_z = +3.52`), contrasting with essential mitotic `NEK7` (`LOEUF = 0.5988`, `pLI = 0.378`, `mis_z = +2.46`) and unconstrained `GSDMD` (`LOEUF = 1.2602`, `mis_z = -0.17`).
   - **Isoform & ClinVar forensics:** Verified `10/10` canonical `NLRP3`/`MEFV` ClinVar and UniProt (`Q96P20`/`O15553`) variant records via exact token-boundary matching, documenting both the universal `+2` residue numbering offset between canonical `Q96P20` (1,036 aa, used by all 6 PDB structures) and MANE Select `NM_001243133.2` (1,034 aa), as well as the GRCh38 `CGA`/`CGG` codon-260 annotation trap (`VCV000004374` `rs121908150` vs `VCV001701129` `rs2103107063`).
   - **4-cohort human GEO validation (0 pseudo-replication, `12/12` inflammasome genes + `7` leukocyte markers):** Across `GSE43553` (genotype-confirmed `NLRP3`-mutant CAPS `n=22` vs `34` healthy, separating mutation-negative `GSM1065201` into an `n=23` clinical CAPS sensitivity; other monogenic AID `n=43`), `GSE80060` (sJIA baseline `n=104` vs healthy `n=22`; paired Day 3 canakinumab `n=65` [`43` `SJIA_1` + `22` `SJIA_2`] vs paired placebo `n=9` [`SJIA_2`]), `GSE87466` (ulcerative colitis `n=87` vs normal `n=21`), and `GSE55235` (RA `n=10`, OA `n=10`, healthy `n=10`), formal Canakinumab-vs-Placebo DiD in randomized `SJIA_2` (`n=22` vs `9`) confirms differential Day 3 suppression of `NFE2L2` (`q_DiD = 0.0006`; Okin & Kagan, 2026), `NLRP3` (`q_DiD = 0.0033`), and `IL1B` (`q_DiD = 0.035`), whereas `AMBRA1` (`q_DiD = 0.684`; Pan & Jiang, 2026), `IL18` (`q_DiD = 0.684`), and `GSDMD` (`q_DiD = 0.463`) show no significant DiD and bulk whole-blood shifts partially track neutrophil/T-cell compositional normalization (`ΔIL1B r = +0.705`, `ΔNFE2L2 r = +0.565` vs `ΔCSF3R`).

2. **2026 FDA Labels, Harmonized Exact-Indication FAERS & 3-Step DDI Forensics (`scripts/02_openfda_faers_ddi_and_labels.py`, `34/34` offline pytest tests passing):**
   - **FDA labels & supplemental approvals:** Audits original and supplemental Drugs@FDA approvals (`ARCALYST` `2021-03-18` Recurrent Pericarditis `SUPPL-49`, `ILARIS` `2013-05-09` sJIA / `2016-09-23` FMF / `2020-06-16` AOSD / `2023-08-25` Gout `SUPPL-107`, `KINERET` RA/NOMID/DIRA + Nov 2022 COVID-19 EUA, `NDA022352` repackager `Direct Rx COLCHICINE` SPL `2025-01-20` vs branded `Colcrys` SPL `2022-10-01`, and `LODOCO` `2023-06-16` ASCVD with `sec7_statin_myopathy_directive = True`).
   - **OpenFDA metadata trap & exact-indication retrieval:** Querying `openfda.generic_name:"RILONACEPT"` yields `0` contemporaneous 2022–2026 reports, whereas harmonized generic+brand queries recover `1,054` rilonacept (`3,487` canakinumab, `6,599` anakinra, `11,010` colchicine) reports, and exact-indication queries capture `Gouty arthritis`, `Gouty tophus`, `Hyper IgD syndrome`, and `CINCA`.
   - **Indication-channeling dissection:** Unstratified `canakinumab` vs `anakinra` fatal-outcome disproportionality (`2.89%` vs `11.73%`, `OR = 0.224`, `q = 4.69e-51`) coincides with heavy `anakinra` ICU rescue channeling (`1,256/6,599 = 19.03%` non-double-counted HLH/MAS/CRS/COVID-19 union vs `174/3,487 = 4.99%` for `canakinumab`). In Pure Still's/sJIA excluding ICU indications, fatal outcome (`OR = 0.904`, `95% CI 0.544–1.502`, `q = 0.963`) and serious infection (`OR = 0.808`, `q = 0.316`) show no detectable disparity while injection-site/hypersensitivity (`OR = 0.196`), `MAS/HLH` (`OR = 0.423`), and `Diarrhoea` (`OR = 0.398`) persist; in Pure CAPS/FMF (`n=628` vs `279`), `canakinumab` shows higher serious infection (`OR = 1.89`, `q = 0.032`) and GI toxicity (`OR = 1.80`, `q = 0.032`).
   - **3-step query-aligned DDI pipeline (`raw` → `systemic route-filtered` → `exposed-arm-only heuristic clustering sensitivity`):** Confirms elevated `colchicine + statins` rhabdomyolysis/myopathy (`186/2,657 = 7.00%`, `OR = 1.74`, `q = 1.82e-8`; Step 3 `OR = 1.39`, `q = 0.0064`; exceeding index-excluded statin background `6.13%`), `colchicine + strong CYP3A4/P-gp` cytopenia (`OR = 2.09`, `q = 1.54e-8`, `60` topical/unspecified ketoconazole cases removed), `colchicine + clarithromycin` mortality (`OR = 2.01`, `q = 0.0075`, protopathic caveat), `colchicine + cyclosporine` rhabdomyolysis (`OR = 1.88`, `q = 0.0015`), and dual IL-1/TNF serious infections (`OR = 3.21` and `4.60`), alongside transparent negative-control polypharmacy bias (`canakinumab + PPI/statin`).

3. **2026 Cryo-EM Three-Pocket Triad, Direct 9Q8V Decamer Ablation & 8EJ4 Interface Decomposition (`scripts/03_pdb_nlrp3_cryoem_forensics.py`):**
   - **Mutually orthogonal three-pocket triad:** Superposing `9Q8V`/`9IHN` (`BAL-1516`, FISNA–NBD; Torp, Wilhelmsen, Hartman, Hagelueken & Geyer), `9Z03` (`VVD-908` butynamide → unsaturated vinyl thioether adduct at `Cys463.SG–C2` `1.818 Å`, WHD–HD2; Rogness, Bernard & Simon / Vividion), `7ALV` (`NP3-146`), and `8RI2` (`NP3-562`, central CRID3 pocket; Velcicky & Dekker) yields NACHT conserved-core (`≤2.0 Å`) Cα RMSDs of `0.81–0.91 Å` and **`0` shared contacting residues (`Jaccard = 0.000`)** between the three pockets (`23.9–35.9 Å` centroid separation).
   - **Direct `9Q8V` 10-protomer decamer ablation:** Intact cage assembly buries `1,011.6 Å²` on Chain A (`1,011.6–1,076.2 Å²` across all 10 chains A–J; `821.9 Å²` LRR, `189.8 Å²` NACHT), yet **`0/31` heavy atoms of `BAL-1516`** are occluded by neighboring protomers across modeled NACHT–LRR coordinates `133–1036` (`max ΔSASA = 0.000 Å²`, min neighbor distance `19.38 Å`, 10-chain CV `5.47%`, `9Q8V` vs `9IHN` Pearson `r = 0.9848`).
   - **Active-disk remodeling (`8EJ4`; Xiao, Magupalli & Hao Wu):** Active 20-subunit NLRP3–NEK7 disk assembly expands Chain A burial `3.29-fold` to `3,332.3 Å²`, decomposing into **`2,314.5 Å²` homomeric NLRP3–NLRP3 (`2.29-fold` vs `9Q8V`)** + **`1,017.8 Å²` heteromeric NLRP3–NEK7**, triggers a `15.144 Å` global NACHT shift (`3/513` Cα `≤2.0 Å`, `rmsd_core_A = NaN`), yields `12.9%–82.8%` rigid NBD-projected clashes across all five inactive structures, and opens wild-type `Arg262` by `+42.30` pp (`+43.30` pp with cofactors) right beside `BAL-1516` (`7.24 Å`).

4. **CNS-vs-Peripheral Exit-Vector 2D Design (`scripts/04_rdkit_nlrp3_analog_design.py`):**
   - Verified `12` structure-anchored 2D exit-vector hypotheses across unobstructed symmetry-unique `9Q8V:A1I4G C10` (`12.08 Å²`, Series A: `TPSA 84.0–127.1 Å²`) and `8RI2:A1H02 C29` (`12.83 Å²`, Series B: `TPSA 91.9–135.0 Å²`). All `12/12` pass strict `useChirality=True, uniquify=False` CCD-graph verification, `0` PAINS, `0` Brenk, `0` unassigned stereocenters, and `100%` Veber compliance (`3/12` have 1 Lipinski `MW > 500` violation), while explicitly flagging `8RI2` `N25–Glu629` (`2.688 Å`) salt-bridge risks (`NP3-B3`, `NP3-B5`), formal `(1R)→(1S)` CIP inversion on `BAL-A1`/`A2`/`A4` (with `BAL-A3`/`A5`/`A6` retaining `(1R)`), and `Colchicine` (`CNS-MPO-4 = 3.552`) as a built-in `P-gp`-efflux counterexample.

---

## Repository Structure

```text
├── NLRP3_Inflammasome_Allosteric_Atlas_Preprint.md   # Full manuscript source
├── NLRP3_Inflammasome_Allosteric_Atlas_Preprint.pdf  # Compiled preprint PDF
├── scripts/
│   ├── 01_genomics_and_geo_cohorts.py                # Open Targets, gnomAD, ClinVar/UniProt, 4 GEO cohorts + sJIA DiD/leukocyte audit
│   ├── 02_openfda_faers_ddi_and_labels.py            # 2026 FDA labels, Drugs@FDA suppls, harmonized FAERS strata, 12 3-step DDIs
│   ├── 03_pdb_nlrp3_cryoem_forensics.py              # 160-pt Shrake-Rupley SASA, 9Q8V decamer & 8EJ4 NLRP3/NEK7 disk ablation
│   ├── 04_rdkit_nlrp3_analog_design.py               # Provenance, 12 exit-vector 2D hypotheses, negative self-tests
│   ├── 05_generate_figures.py                        # 4 100%-CSV-driven dynamic 300-DPI publication figures
│   └── build_pdf.py                                  # Chrome-headless PDF build & 150-DPI QA renderer
├── tests/
│   └── test_openfda_fetch.py                         # 34 offline pytest unit tests
├── results/                                          # All 31 tracked empirical CSV (26) & JSON (5) outputs
├── figures/                                          # 4 300-DPI publication PNGs
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v tests/test_openfda_fetch.py
python scripts/01_genomics_and_geo_cohorts.py
python scripts/02_openfda_faers_ddi_and_labels.py
python scripts/03_pdb_nlrp3_cryoem_forensics.py
python scripts/04_rdkit_nlrp3_analog_design.py
python scripts/05_generate_figures.py
python scripts/build_pdf.py
```
