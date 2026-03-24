# From Instrumental to Integral AI Learning

**Full title:** From Instrumental to Integral AI Learning: A Quasi-Experimental Evaluation of a Connectivist Framework for Multidimensional AI Literacy Among University Students

**Authors:** Hugo Javier Chiclayo Padilla · Carmen Graciela Arbulú Pérez Vargas

**Affiliation:** Universidad César Vallejo, Chiclayo, Perú

**Target journal:** Social Sciences & Humanities Open (Elsevier)

---

## Repository Structure

```
paraRepositorio/
│
├── 01_ethics/                      # Ethical documentation
│   ├── informed_consent.docx       # Informed consent form (Spanish)
│   └── ethics_protocol.docx        # Ethics committee protocol
│
├── 02_instruments/                 # Measurement instruments
│   ├── instrument_validated.xlsx   # Validated 26-item self-perception scale + 26-item knowledge test
│   └── pilot_validation.xlsx       # Pilot study data (n = 30)
│
├── 03_data/                        # Research data
│   ├── dataset_complete.xlsx       # Complete anonymized dataset (N = 150)
│   └── DATA_DICTIONARY.md         # Variable descriptions and coding
│
├── 04_analysis/                    # Analysis scripts
│   └── statistical_analysis.py     # Full statistical analysis pipeline (Python)
│
├── 05_results/                     # Analysis outputs
│   ├── figures/                    # All figures (PDF + PNG)
│   │   ├── Fig01_CFA_Loadings_Heatmap.*
│   │   ├── Fig02_Means_Perception.*
│   │   ├── Fig02b_Means_Knowledge.*
│   │   ├── Fig03_Interaction_Profiles.*
│   │   ├── Fig04_Violin_PostTest.*
│   │   ├── Fig05_Forest_Plot.*
│   │   ├── Fig06_ANOVA_Heatmap.*
│   │   ├── Fig07_Scatter_Perception_Knowledge.*
│   │   ├── Fig08_SEM_Path_Diagram.*
│   │   ├── Fig09_Subgroup_Effects.*
│   │   └── Fig10_Dashboard.*
│   └── tables/                     # All statistical tables (XLSX)
│       ├── Table01_Reliability_Both_Scales.xlsx
│       ├── Table02_Item_Analysis_Knowledge.xlsx
│       ├── Table03_CFA_Fit_Indices.xlsx
│       ├── Table04_Descriptive_Statistics.xlsx
│       ├── Table05_Shapiro_Wilk.xlsx
│       ├── Table06_Mixed_ANOVA.xlsx
│       ├── Table07_ANCOVA.xlsx
│       ├── Table08_Effect_Sizes.xlsx
│       ├── Table09_Bonferroni.xlsx
│       ├── Table10_Multilevel_Model.xlsx
│       ├── Table11_Subgroup_Analysis.xlsx
│       ├── Table12_Correlation_Perception_Knowledge.xlsx
│       └── Table13_SEM_Results.xlsx
│
├── 06_manuscript/                  # Article source files
│   ├── documento_principal_elsarticle.tex
│   ├── introduccion.tex
│   ├── metodologia.tex
│   ├── resultados.tex
│   ├── discusion.tex
│   ├── conclusiones.tex
│   ├── referenciasHugo.bib
│   └── documento_principal_elsarticle.pdf
│
├── 07_submission/                  # Journal submission documents
│   ├── coverletterSSHO.docx
│   ├── titlePageR2.docx
│   ├── Highlights.docx
│   ├── declarationStatement.docx
│   └── Ethical_Statement.docx
│
├── README.md                       # This file
└── LICENSE                         # License
```

## Study Design

- **Design:** Quasi-experimental, pretest (T0) – posttest (T1) – follow-up at 4 weeks (T2)
- **Sample:** 150 undergraduate students (n = 75 per group), 8 intact classroom sections, 6 faculty clusters
- **Setting:** Public university in Lambayeque, Perú
- **Intervention:** 10-week connectivist framework (20 sessions, 30 hours) with networked instructional design, technological mediation, and connectivist assessment
- **Instruments:** 26-item self-perception scale (Cronbach's α = .953) + 26-item objective knowledge test (KR-20 = .748)

## Key Findings

| Measure | Post-test (d) | Follow-up (d) |
|---------|:---:|:---:|
| Objective knowledge (composite) | 0.956 | 0.690 |
| Self-perception (composite) | 0.488 | 0.389 |
| Perception–knowledge correlation | r = .907 | r = .911 |

## Reproducibility

1. Place the dataset (`03_data/dataset_complete.xlsx`) in the expected path
2. Run `python 04_analysis/statistical_analysis.py`
3. Outputs are generated in `05_results/`

### Requirements

```
numpy, pandas, scipy, matplotlib, seaborn, statsmodels, scikit-learn, factor_analyzer, semopy
```

## License

This repository is shared for academic transparency and reproducibility purposes.

## Contact

Hugo Javier Chiclayo Padilla — hchiclayopa@ucvvirtual.edu.pe
