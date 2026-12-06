# CLUE: Correlated Latent Uncertainty for Single-Pass Deep Uncertainty Estimation

**Yucheng Wang<sup>1</sup>, Wenyuan Zhao<sup>1</sup>, Weifeng Zhang<sup>1</sup>, Chao Tian<sup>1</sup>, Xiaoning Qian<sup>1,2,3</sup>**

<sup>1</sup>Department of Electrical & Computer Engineering, Texas A&M University ·
<sup>2</sup>Department of Computer Science & Engineering, Texas A&M University ·
<sup>3</sup>Brookhaven National Laboratory

*Advances in Neural Information Processing Systems (NeurIPS), 2026*

[[Paper]](https://openreview.net/forum?id=bJi84wx0rb) ·
[[Poster]](https://neurips.cc/virtual/2026/poster/151334) ·
[[Project page]](docs/index.html) ·
[[BibTeX]](#citation)

This repository contains the official implementation and experiment code of CLUE.

---

## Overview

Evidential deep learning (EDL) estimates uncertainty from a single forward
pass. Its epistemic uncertainty, however, hardly shrinks as more training
data are observed. **CLUE** (Correlated Latent Uncertainty Estimation) keeps
the amortised, single-pass prediction of EDL but places a **kernel-correlated
prior** over the per-input latent variables. Each training observation then
sends a message that informs the posterior at nearby query inputs, which gives
Bayesian-like posterior contraction. CLUE needs no posterior sampling, no
ensembles and no matrix inversion at test time. In the white-noise limit of
the kernel it reduces to standard EDL, which shows that EDL is amortised
variational inference with independent latents.

The paper presents two variants:

* **CLUE** for regression with known (homoscedastic) observation noise, whose
  objective is available in closed form;
* **CLUE-H** for unknown heteroscedastic noise, which places a second
  correlated latent on the log noise scale.

## Repository structure

| Folder | Experiment | Paper reference | Entry point |
|---|---|---|---|
| [`toy-example/`](toy-example/) | Synthetic experiments: 1D regression with known homoscedastic and unknown heteroscedastic noise; binary classification | Section 4.1; Appendices E.2, E.6.1 | `CorrEDL_1DToy.ipynb` |
| [`uci-regression/`](uci-regression/) | Tabular regression on five UCI benchmarks (Concrete, Housing, Yacht, Energy, Airfoil) | Section 4, Table 1; Appendix E.3 | `reproduce.sh` |
| [`utkface/`](utkface/) | Age regression from face images (UTKFace, ResNet-18) | Section 4.2; Appendix E.5 | `reproduce.py` |
| [`docs/`](docs/) | Project web page | — | `index.html` |

The three experiment folders are independent of each other. Each has its own
dependencies, and each command below runs from inside its folder. All
experiments were developed with Python 3.11 and PyTorch 2.9.

## Getting started

### Synthetic experiments (`toy-example/`)

The notebook trains CLUE and the baselines on one-dimensional regression
problems and plots the resulting uncertainty bands. It needs `numpy`, `torch`,
`matplotlib`, `tqdm` and Jupyter.

```bash
cd toy-example
python -m pip install numpy torch matplotlib tqdm jupyter
jupyter notebook CorrEDL_1DToy.ipynb
```

### UCI regression (`uci-regression/`)

Five datasets × six methods (CLUE, CLUE-H, EDR, EDR-ELBO, MFVI-BNN, deep
ensembles) × three seeds. The datasets are downloaded through the
[`uci_datasets`](https://github.com/treforevans/uci_datasets) package.

```bash
cd uci-regression
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

bash reproduce.sh plan cpu      # print the 90 training commands
bash reproduce.sh train cuda    # run them and aggregate the results
```

### UTKFace age regression (`utkface/`)

Six methods (CLUE, CLUE-H, EDR, EDR-ELBO, MC Dropout, MFVI-BNN) × three seeds
on a fixed split of 23,708 face images. See
[`utkface/README.md`](utkface/README.md) for the full protocol,
hyperparameters and results.

```bash
cd utkface
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python reproduce.py reference                                    # rebuild the results tables from the bundled run records
python reproduce.py train    --data-root /path/to/UTKFace --device cuda
python reproduce.py evaluate --data-root /path/to/UTKFace --device cuda
```

## Data

This repository contains no datasets. The UCI benchmarks are obtained through
the MIT-licensed `uci_datasets` package. The underlying data are credited to
their original creators and the UCI Machine Learning Repository. UTKFace
(Zhang et al., CVPR 2017) is available from its
[project page](https://susanqq.github.io/UTKFace/) for non-commercial
research only. Our experiments use only its age labels. The UTKFace backbone
is initialised with torchvision's ImageNet-1K ResNet-18 weights, which are
subject to the ImageNet terms of access.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2026clue,
  title     = {{CLUE}: Correlated Latent Uncertainty for Single-Pass
               Deep Uncertainty Estimation},
  author    = {Wang, Yucheng and Zhao, Wenyuan and Zhang, Weifeng
               and Tian, Chao and Qian, Xiaoning},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

This work was supported in part by the U.S. National Science Foundation (NSF)
grants SHF-2215573 and IIS-2212419. The work of W. Zhao and C. Tian was
supported in part by NSF grants DMS-2312173 and ECCS-2433631. Portions of
this research were conducted with the advanced computing resources provided by
Texas A&M High Performance Research Computing.

The codebase (`utkface/`) and the documentation in this repository were
reorganized with the assistance of Claude (Anthropic). 
