# Language-Aware Topic Modeling for Bengali Mental Health Corpora

**Project page:** [research.glyphsmith.dev/bapc-advice-columns](https://research.glyphsmith.dev/bapc-advice-columns), part of [Glyphsmith](https://glyphsmith.dev/), the research and engineering practice of Ann Naser Nabil.

Analysis code for the paper **"Language-Aware Topic Modeling for Non-Latin Low-Resource Mental Health Corpora"**, which introduces the **Bengali-Aware Preprocessing Continuum (BAPC)** — a diagnostic framework for evaluating preprocessing and model compatibility in low-resource topic modeling.

## Citation

If you use this code or framework, please cite:

```bibtex
@article{nabil2026bengali,
  title={Language-Aware Topic Modeling for Non-Latin Low-Resource Mental Health Corpora},
  author={Nabil, Ann Naser},
  year={2026}
}
```

## Dataset

The Bengali mental health dataset (Moner Janala) is available at Zenodo:

> Mollah, M. A. R., & Nabil, A. N. (2026). Moner Janala: A Curated Bengali Mental Health Advice Dataset from Newspaper Columns [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21481172

## Repository Structure

```
.
├── analysis_v4/
│   ├── config.py                       # Configuration and preprocessing parameters
│   ├── data_loader.py                  # Data loading utilities
│   ├── model_comparison.py             # Model training and comparison
│   ├── preprocessing_ablation.py       # BAPC preprocessing ablation
│   ├── stability.py                    # Seed stability analysis
│   ├── expert_evaluation.py            # Computational expert evaluation
│   ├── topic_network.py                # Topic network analysis
│   ├── statistical_comparison.py       # Statistical tests (bootstrap, Wilcoxon)
│   ├── review_enhancements.py          # Additional analysis for review
│   └── run_all.py                      # Main analysis pipeline
├── requirements.txt                    # Python dependencies
└── README.md
```

## Reproduction

### Prerequisites

- Python 3.10+

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Analysis

```bash
cd analysis_v4
python run_all.py
```

This reproduces all results reported in the paper:
- Preprocessing ablation (7 strategies × 4 models)
- Model comparison (LDA, NMF, BERTopic, Top2Vec)
- Seed stability (20 random initializations)
- Topic network analysis
- Expert evaluation (3 judge profiles × 5 dimensions)

## Key Findings

| Finding | Value |
|---------|-------|
| Best preprocessing | No stopwords, no stemming (BAPC S6/S7) |
| Coherence improvement over aggressive cleaning | 21.5% |
| Most stable model | NMF (Jaccard = 0.715) |
| Least stable model | LDA (Jaccard = 0.223) |
| Failed model | Top2Vec (non-ASCII corruption) |

## License

This code is provided for research reproducibility.

## Contact

For questions about the code or analysis:
- **Ann Naser Nabil**: [ann.n.nabil@gmail.com](mailto:ann.n.nabil@gmail.com)
- **ORCID**: [0009-0006-3561-045X](https://orcid.org/0009-0006-3561-045X)
