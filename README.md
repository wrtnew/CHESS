# CHESS: Chebyshev Spectral Synthesis for Trajectory Condensation

Official implementation of the [ICML 2026 paper](https://proceedings.mlr.press/v306/wu26ca.html).

[CHESS checkpoints](CHESS_ckpt/) have been uploaded.

---

## 📖 Introduction

**CHESS** (Chebyshev Spectral Synthesis for Trajectory Condensation) uses Chebyshev polynomials to synthesize continuous-time sensor trajectories.

Departing from conventional discrete pixel-wise optimization, CHESS shifts the synthesis process from discrete samples to underlying continuous-time signal trajectories. By jointly enforcing **low-rank spatial coherence** and **piecewise Chebyshev polynomial temporal parameterization**, CHESS constrains synthesis to a physically meaningful function manifold, achieving:

- **Extreme compression** — up to **133× per synthetic sample** on high-sampling-rate sensor signals.
- **Cross-architecture generalization** — distilled data transfers reliably across CNN, lightweight, and Transformer backbones.
- **Zero-shot resolution adaptation** — a single distilled set can be analytically resampled to arbitrary sequence lengths without redistillation.

---

## Erratum

[Figure 1 Erratum](ERRATA.md)

---

## 📂 Dataset Preparation

### WiFi CSI datasets collected for CHESS

| Dataset | Recording environment | Download |
| --- | --- | --- |
| ActR | Activity room | [Google Drive](https://drive.google.com/drive/folders/1xsHIOvZgS9VQPpZHvlp_sad1wqBP6JVr?usp=sharing) |
| MeR | Meeting room | [Google Drive](https://drive.google.com/drive/folders/1fwpu7SLlzldwzrHFkoXYm-XJYfpKwCvH?usp=drive_link) |
| FacT | Factory | [Google Drive](https://drive.google.com/drive/folders/1kx-SikvY8w0QHJaZiYmGloaumgy1o2n2?usp=sharing) |

For each dataset, check that you have both the signals (`x_train.npy`, `x_test.npy`) and the labels (`y_train.npy`, `y_test.npy`).

### Public benchmarks

| Dataset | Source | Download |
| --- | --- | --- |
| NTU-Fi (activity recognition) | [SenseFi](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark#download-processed-data) | [NTU-Fi_HAR.zip on Google Drive](https://drive.google.com/file/d/1DszE7byFzlpyI9gZvmVn51fTr8L1iZaI/view?usp=sharing) |
| PAMAP2 | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) | [Download ZIP](https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip) |
| UCI-HAR | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | [Download ZIP](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) |

See Appendix D.2 of the [paper](https://proceedings.mlr.press/v306/wu26ca.html) for dataset descriptions.

### ActR setup

Save the four ActR files in `./data/actr/`. In [pretrain.py](pretrain.py) and [chess_actr.py](chess_actr.py), replace the `/home/wrt/ActR/` prefix in the four `np.load` calls with `./data/actr/` before running the commands below from the repository root.

---

## 🚀 Getting Started

Please follow the experimental settings in [Appendix D of the paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wu26ca/wu26ca.pdf#page=14).

### Step 1 — Prepare the Expert Model

You have **two options**:

#### Option 1 — Train from scratch

```bash
python pretrain.py --reproduce
```

#### Option 2 — Download our pre-trained weights

🔗 **[Google Drive — Pre-trained Expert Weights](https://drive.google.com/drive/folders/18-ocCvcvRPwUw0E_ZynAaYFnOtvEM1cn?usp=sharing)**

After downloading, place the weight files into the corresponding checkpoint directory.

### Step 2 — Run Distillation

```bash
python chess_actr.py --ipc 5 --reproduce
```

---

## Baselines

[Appendix D.3 of the CHESS paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wu26ca/wu26ca.pdf#page=16) describes all eight baselines. The external links below provide original implementations and selection examples. Reproducing the CHESS comparisons requires adapting the data loaders and models to the sensor datasets.

### Dataset distillation

| Method | Matching objective | Original repository |
| --- | --- | --- |
| DC | Match gradients on real and synthetic samples | [VICO-UoE/DatasetCondensation](https://github.com/VICO-UoE/DatasetCondensation) |
| MTT | Match training trajectories | [GeorgeCazenavette/mtt-distillation](https://github.com/GeorgeCazenavette/mtt-distillation) |
| DANCE | Align distributions within and across classes | [Hansong-Zhang/DANCE](https://github.com/Hansong-Zhang/DANCE) |
| NCFM | Match the amplitude and phase of neural characteristic functions | [gszfwsb/NCFM](https://github.com/gszfwsb/NCFM) |

### Coreset selection

| Method | Selection rule within each class | Reference |
| --- | --- | --- |
| Random | Sample uniformly without replacement | [NumPy `choice`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.choice.html) |
| K-Means | Select the sample nearest to each cluster center | [scikit-learn `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) |
| Herding | Select samples so their mean approaches the class mean | [DeepCore example](https://github.com/PatrickZH/DeepCore/blob/main/deepcore/methods/herding.py) |
| K-Center | Repeatedly select the sample farthest from its nearest selected neighbor | [DeepCore example](https://github.com/PatrickZH/DeepCore/blob/main/deepcore/methods/kcentergreedy.py) |

---

## 📬 Contact

- **Email:** wrt15399487329sdu@163.com
- **WeChat:** 15399487329

---

## 📝 Citation

If you find CHESS useful for your research, please consider citing our work:

```bibtex
@inproceedings{wu2026chess,
  title={CHESS: Chebyshev Spectral Synthesis for Trajectory Condensation},
  author={Wu, Ruituo and Zhang, Hongyu and Wang, Qiang and Du, Jiawei and Cui, Wei and Zhu, Ce and Li, Bing},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```
