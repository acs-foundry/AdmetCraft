# Third-Party Licenses & Attribution

AdmetCraft's Rust source code (`chem-core`, `admet-calc`, `admet-qsar`, `admet-report`, `admet-engine`, `admetcraft-cli`, `admetcraft`) is dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).

AdmetCraft does **not** commit raw third-party datasets inside this Git repository. Users who download raw `.tab` files from Therapeutics Data Commons (TDC) or use pre-trained model packs (`$CRAFT_DATA_DIR/models/admetcraft_v1/admetcraft_tdc_v1.json`) must respect the upstream dataset licenses summarized below.

---

## Core Rust & Desktop UI Dependencies

| Component | Purpose | License | Upstream |
|---|---|---|---|
| **`craftbio-libs`** (`craftbio-sandbox`, `craftbio-scene`, `craftbio-report`, `craftbio-ui`) | Shared CraftBio sandboxing, Craft Link v1 IPC, XSS-safe reporting, and desktop UI chrome | MIT OR Apache-2.0 | https://github.com/acs-foundry/craftbio-libs |
| **`storytold/craft-libs`** & **`storytold/egui`** (`egui`, `eframe`) | Desktop UI framework | MIT OR Apache-2.0 | https://github.com/storytold/craft-libs |
| **`epaint_default_fonts`** | Default desktop UI typography | **OFL-1.1** AND **Ubuntu-font-1.0** | https://github.com/emilk/egui |
| **`icu_*` / `unicode-*`** | Unicode normalization and text segmentation | **Unicode-3.0** | https://github.com/unicode-org/icu4x |

---

## Therapeutics Data Commons (TDC) QSAR Training Datasets (32 Endpoints)

> **Important Redistribution & Commercial-Use Notice (Audit F6-04 / A4):** While the `PyTDC` software package is MIT-licensed and TDC hosts curated tables on Harvard Dataverse (many under **CC BY 4.0**), several underlying datasets originate from **ChEMBL (CC BY-SA 3.0)**, **AstraZeneca ChEMBL depositions (CC BY-SA 3.0)**, or **academic literature compilations** whose upstream redistribution terms vary. Before redistributing a trained `admetcraft_tdc_v1.json` model pack commercially or outside local research, verify compliance with every upstream source license in the table below (and exclude or replace any endpoint whose upstream terms conflict with your distribution model).

**TDC Platform Citation:** Huang, K., et al. *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS Datasets & Benchmarks 2021; *Nat. Chem. Biol.* 2022, 18, 1033–1036. https://tdcommons.ai

| # | AdmetCraft Endpoint ID | TDC Dataset File | Category | Primary Literature / Data Source | Upstream License Notes (Verify Before Redistribution) |
|---:|---|---|---|---|---|
| 1 | `herg_karim` | `herg_karim.tab` | Toxicity | Karim, A., et al. *J. Cheminform.* 2021, 13, 60 (integrated ChEMBL/PubChem/literature hERG) | CC BY 4.0 (TDC / paper); contains ChEMBL-derived records (CC BY-SA 3.0) |
| 2 | `ames` | `ames.tab` | Toxicity | Hansen, K., et al. *J. Chem. Inf. Model.* 2009, 49(9), 2077–2081 | CC BY 4.0 (TDC); verify academic benchmark terms |
| 3 | `dili` | `dili.tab` | Toxicity | Xu, Y., et al. *J. Chem. Inf. Model.* 2015, 55(10), 2085–2093 | CC BY 4.0 (TDC); literature compilation |
| 4 | `clintox` | `clintox.tab` | Toxicity | Gayvert, K. M., et al. *Cell Chem. Biol.* 2016; MoleculeNet (Wu et al. 2018) | MIT (MoleculeNet) / CC BY 4.0 (TDC) |
| 5 | `cyp1a2_veith` | `cyp1a2_veith.tab` | Metabolism | Veith, H., et al. *Nat. Biotechnol.* 2009, 27, 1050–1055 (NCGC / PubChem AID 1851) | Public Domain / CC0 (NIH NCGC PubChem BioAssay) / CC BY 4.0 (TDC) |
| 6 | `cyp2c9_veith` | `cyp2c9_veith.tab` | Metabolism | Veith, H., et al. *Nat. Biotechnol.* 2009, 27, 1050–1055 (PubChem AID 1851) | Public Domain / CC0 (NIH NCGC PubChem BioAssay) / CC BY 4.0 (TDC) |
| 7 | `cyp2c19_veith` | `cyp2c19_veith.tab` | Metabolism | Veith, H., et al. *Nat. Biotechnol.* 2009, 27, 1050–1055 (PubChem AID 1851) | Public Domain / CC0 (NIH NCGC PubChem BioAssay) / CC BY 4.0 (TDC) |
| 8 | `cyp2d6_veith` | `cyp2d6_veith.tab` | Metabolism | Veith, H., et al. *Nat. Biotechnol.* 2009, 27, 1050–1055 (PubChem AID 1851) | Public Domain / CC0 (NIH NCGC PubChem BioAssay) / CC BY 4.0 (TDC) |
| 9 | `cyp3a4_veith` | `cyp3a4_veith.tab` | Metabolism | Veith, H., et al. *Nat. Biotechnol.* 2009, 27, 1050–1055 (PubChem AID 1851) | Public Domain / CC0 (NIH NCGC PubChem BioAssay) / CC BY 4.0 (TDC) |
| 10 | `pgp_broccatelli` | `pgp_broccatelli.tab` | Absorption | Broccatelli, F., et al. *J. Med. Chem.* 2011, 54(6), 1740–1751 | CC BY 4.0 (TDC); literature compilation |
| 11 | `hia_hou` | `hia_hou.tab` | Absorption | Hou, T., et al. *J. Chem. Inf. Model.* 2007, 47(1), 208–218 | CC BY 4.0 (TDC); literature compilation |
| 12 | `bioavailability_ma` | `bioavailability_ma.tab` | Absorption | Ma, C. Y., et al. *J. Chem. Inf. Model.* 2008, 48(10), 2005–2013 | CC BY 4.0 (TDC); literature compilation |
| 13 | `caco2_wang` | `caco2_wang.tab` | Absorption | Wang, N.-N., et al. *J. Chem. Inf. Model.* 2016, 56(4), 763–773 | CC BY 4.0 (TDC); literature compilation |
| 14 | `bbb_martins` | `bbb_martins.tab` | Distribution | Martins, I. F., et al. *J. Chem. Inf. Model.* 2012, 52(6), 1686–1697 | CC BY 4.0 (TDC); literature compilation |
| 15 | `ppbr_az` | `ppbr_az.tab` | Distribution | AstraZeneca ChEMBL deposition (Wenlock & Tomkinson, ChEMBL) | **CC BY-SA 3.0** (ChEMBL) / CC BY 4.0 (TDC) — share-alike applies to derivative data |
| 16 | `vdss_lombardo` | `vdss_lombardo.tab` | Distribution | Lombardo, F., & Jing, Y. *J. Chem. Inf. Model.* 2016, 56(10), 2042–2052 | CC BY 4.0 (TDC); verify ACS supporting-info redistribution terms |
| 17 | `clearance_microsome_az` | `clearance_microsome_az.tab` | Excretion | AstraZeneca ChEMBL deposition (human liver microsomal CLint) | **CC BY-SA 3.0** (ChEMBL) / CC BY 4.0 (TDC) — share-alike applies to derivative data |
| 18 | `half_life_obach` | `half_life_obach.tab` | Excretion | Obach, R. S., et al. *Drug Metab. Dispos.* 2008, 36(7), 1385–1405 | CC BY 4.0 (TDC); literature compilation |
| 19 | `solubility_aqsoldb` | `solubility_aqsoldb.tab` | Physicochem | Sorkun, M. C., et al. *Sci. Data* 2019, 6, 143 (AqSolDB) | **CC BY 4.0** (AqSolDB / Harvard Dataverse) |
| 20 | `lipophilicity_astrazeneca` | `lipophilicity_astrazeneca.tab` | Physicochem | AstraZeneca ChEMBL deposition (LogD7.4, ChEMBL / MoleculeNet) | **CC BY-SA 3.0** (ChEMBL) / MIT (MoleculeNet) |
| 21–27 | `tox21_nr_ar`, `tox21_nr_ar_lbd`, `tox21_nr_ahr`, `tox21_nr_aromatase`, `tox21_nr_er`, `tox21_nr_er_lbd`, `tox21_nr_ppar_gamma` | `tox21.tab` | Tox21-NR | NIH/NCATS/EPA/FDA Tox21 10K Challenge (Huang et al. *Front. Environ. Sci.* 2016; Dataverse ID 4259612) | **Public Domain / CC0** (US federal NCATS/NIH Tox21 program) / CC BY 4.0 (TDC) |
| 28–32 | `tox21_sr_are`, `tox21_sr_atad5`, `tox21_sr_hse`, `tox21_sr_mmp`, `tox21_sr_p53` | `tox21.tab` | Tox21-SR | NIH/NCATS/EPA/FDA Tox21 10K Challenge (Huang et al. *Front. Environ. Sci.* 2016; Dataverse ID 4259612) | **Public Domain / CC0** (US federal NCATS/NIH Tox21 program) / CC BY 4.0 (TDC) |

---

## Mechanistic PK & Physicochemical References

- **TPSA:** Ertl, P., Rohde, B., & Selzer, P. *J. Med. Chem.* 2000, 43, 3714–3717.
- **Microsomal Binding (`fu_inc`):** Austin, R. P., et al. *Drug Metab. Dispos.* 2002, 30, 1497–1503.
- **Developability Classification System (DCS):** Butler, J. M., & Dressman, J. B. *J. Pharm. Sci.* 2010, 99, 4940–4954.
- **Split Conformal Prediction:** Lei, J., et al. *J. Am. Stat. Assoc.* 2018; Vovk, V., et al. *Algorithmic Learning in a Random World*.

*Trademarks (RDKit, SwissADME, Simcyp, GastroPlus, ADMET Predictor) belong to their respective owners and are referenced solely for scientific context.*
