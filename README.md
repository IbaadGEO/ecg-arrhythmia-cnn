<div align="center">

# ECG arrhythmia CNN

**A 1D convolutional network classifying MIT-BIH heartbeats into four AAMI classes, tested on people outside the training data**

[![Live explorer](https://img.shields.io/badge/live_explorer-ecg--beat--explorer.streamlit.app-56c7b8?style=flat-square)](https://ecg-beat-explorer.streamlit.app) ![Data: MIT-BIH](https://img.shields.io/badge/data-MIT--BIH_Arrhythmia_Database-2f9e44?style=flat-square) [![Code: MIT](https://img.shields.io/badge/code-MIT-868e96?style=flat-square)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-1-dark.svg">
  <img src="docs/media/strip-1-light.svg" width="100%" alt="Eight seconds of ECG from MIT-BIH record 200 with the reference label above each beat. V beats alternate with N beats, with one S beat.">
</picture>

<sub>MIT-BIH record 200 with reference labels. N: normal group. V: ventricular ectopic. S: supraventricular ectopic. One large square is 0.2 s by 0.5 mV.</sub>

| **47,532** | **21** | **12** | **63.9%** |
|:---:|:---:|:---:|:---:|
| test beats | test recordings | training runs | of abnormal beats detected |

**[Open the live explorer](https://ecg-beat-explorer.streamlit.app)** · [Class weighting](#class-weighting) · [Abnormal-beat alarm](#abnormal-beat-alarm) · [Method](#method) · [Limitations](#limitations) · [References](#references)

<sub>By [Ibaad Sidik](https://github.com/IbaadGEO)</sub>

</div>

About nine in ten beats in the MIT-BIH Arrhythmia Database (Moody and Mark, 2001) are in the normal group. I tested whether weighting the rarer classes in the training loss improves their recall, using three random seeds and a split with no person in more than one partition.

## Main results

- Class weighting did not improve recall for ventricular (V) beats. Recall fell in all six paired runs, by about 7 percentage points on average.
- Mean recall for supraventricular (S) beats was below 4% in every configuration.
- Adding the intervals between beats (RR) gave no consistent improvement.
- The selected model detected 63.9% of abnormal beats, with a false alarm rate of 13.4% on N beats. Of its alarms, 37.7% were correct.
- An earlier version of this project reported that weighting raised V recall from 54% to 91%. This was not reproduced.

## Class weighting

| Configuration | N group | S | V | F |
|---|---|---|---|---|
| CNN, plain | 87.9 ± 5.4 [79.9, 94.5] | 0.4 ± 0.2 [0.3, 1.7] | 90.4 ± 3.0 [80.1, 95.6] | 6.1 ± 10.6 [0.0, 7.7] |
| CNN, weighted | 82.4 ± 11.0 [75.6, 89.1] | 3.2 ± 1.8 [0.8, 16.0] | 83.5 ± 3.7 [68.0, 92.7] | 17.9 ± 26.2 [0.0, 18.8] |
| CNN+RR, plain | 86.0 ± 6.0 [77.2, 93.2] | 2.2 ± 1.5 [0.5, 10.7] | 92.2 ± 2.6 [82.7, 96.6] | 0.4 ± 0.7 [0.0, 0.5] |
| CNN+RR, weighted | 87.1 ± 3.7 [80.9, 93.1] | 3.4 ± 1.3 [0.6, 16.3] | 85.7 ± 6.4 [71.6, 93.5] | 12.1 ± 20.4 [0.0, 12.9] |

<sub>Recall (%) on 21 test recordings: mean ± standard deviation over three seeds, with the 95% interval from resampling patients 2,000 times. F: fusion beats. Precision, F1, counts and results by patient are in the [full summary](runs/strict_2026-11-08/summary.md).</sub>

Mean F recall is higher with weighting, but most of the difference comes from seed 1. F recall was 5.4% or lower in nine of the 12 runs.

The rare classes are concentrated in a few recordings. Record 232 contains 1,382 of the 1,782 S beats, and record 213 contains 362 of the 387 F beats. The patient intervals are wide for this reason.

### Comparison with the first version

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/weighting-dark.svg">
  <img src="docs/media/weighting-light.svg" width="100%" alt="V recall without and with class weighting. Version 1, one seed: one model rises from 54% to 91%. Version 2, three seeds and separate patients: recall falls in all six pairs.">
</picture>

<sub>V recall without and with class weighting. Each line is one model and seed.</sub>

The first version used one seed and no validation set. The unweighted CNN scored 54% on V beats in that run. In the repeat, the same configuration averaged 90% over three seeds.

It also used the DS1/DS2 split of de Chazal, O'Dwyer and Reilly (2004), which places records 201 and 202 on opposite sides. Both records come from the same person (Moody and Mark, 2005), so the test set was not fully independent. The repeat removes record 202 from testing. De Chazal et al. report 75.9% sensitivity and 38.5% positive predictivity for S beats on the original split. My S recall is far lower, although the change of split means that the two are not directly comparable.

The repeat changed the split, the number of training recordings and the stopping rule together, so the cause of the difference between versions was not isolated. The original code and results are in [historical/v1](historical/v1/README.md).

<details>
<summary>Demo videos and recall charts for both versions</summary>

Both demos show record 200 from 966 to 974 s. The [full videos](https://github.com/IbaadGEO/ecg-arrhythmia-cnn/releases/tag/v2.0) are in the v2.0 release.

<table>
<tr>
<td width="50%"><img src="docs/media/demo_v1.webp" alt="Version 1 demo: predicted class above each beat, reference label below"><br><b>Version 1.</b> CNN + RR, plain loss, trained on all 22 DS1 recordings with one seed and no validation set. In record 200 it flagged 816 of 857 abnormal beats and 162 of 1,742 N beats (9.3%).</td>
<td width="50%"><img src="docs/media/demo_v2.webp" alt="Version 2 demo: each beat marked correct, false alarm or missed, with running counts"><br><b>Version 2.</b> The validation-selected model at threshold 0.56. In record 200 it flagged 825 of 857 abnormal beats and 412 of 1,742 N beats (23.7%).</td>
</tr>
<tr>
<td><img src="docs/media/recall_v1.png" alt="Version 1 recall by class for the beat-level and patient-level splits"><br><b>Version 1 recall.</b> One seed. The beat-level split mixes beats from the same patients, including overlapping windows.</td>
<td><img src="docs/media/recall_v2.png" alt="Version 2 recall by class, mean and standard deviation over three seeds"><br><b>Version 2 recall.</b> Subject-separated split, mean ± standard deviation over three seeds.</td>
</tr>
</table>

<sub>ECG signals and reference labels: MIT-BIH record 200 (Moody and Mark, 2005), ODC-By 1.0.</sub>

</details>

## Abnormal-beat alarm

The alarm is raised when the abnormal score, `1 − p(N)`, reaches a threshold. It is independent of the predicted class, so a V beat classified as S still counts as detected. The model (weighted, with RR, seed 1) and the threshold of 0.56 were selected on the validation recordings.

| Measure | Result | Beats |
|---|:---:|:---:|
| Abnormal beats detected (recall) | 63.9% | 3,429 of 5,369 |
| Alarms that were correct (precision) | 37.7% | 3,429 of 9,097 |
| False alarm rate on N beats | 13.4% | 5,668 of 42,163 |

Overall accuracy is a poor measure here. Classifying every beat as N would score 89%.

## Live explorer

<img src="docs/media/explorer.webp" width="100%" alt="Explorer replaying record 200: predicted label above each beat, reference label below, with class probabilities, the alarm threshold and running totals at the side">

The [explorer](https://ecg-beat-explorer.streamlit.app) runs the 12 models and the four from version 1 on recordings from unseen (test) patients. Labels in the replay appear once the full window and the next beat are available. Classification is offline and uses the annotated beat positions.

<table>
<tr>
<td width="55%" valign="top"><img src="docs/media/threshold.webp" alt="Tables and the recall and precision chart updating with the alarm threshold"><br><b>Alarm threshold.</b> Recall and precision for the selected recording at every threshold. Values other than 0.56 are marked as exploratory.</td>
<td width="45%" valign="top"><img src="docs/media/beat.jpg" alt="A missed V beat in record 200, with the surrounding ECG, the model input, RR intervals and class probabilities"><br><b>Single beats.</b> Beats can be filtered by outcome. Each view shows ±3 s of ECG, the 504-sample input, RR intervals and class probabilities. The probabilities are not calibrated.</td>
</tr></table>

### Inside the network

The *How it works* tab follows one beat through the network, using the loaded model's own weights.

<table>
<tr>
<td width="50%"><img src="docs/media/ml-detector.webp" alt="One first-layer filter moving along the beat, with its 7 input samples, 7 weights and output"><br><b>First-layer filters.</b> Input samples, weights and output of any of the 32 filters, after scaling and ReLU.</td>
<td width="50%"><img src="docs/media/ml-layers.webp" alt="Four layers shown as heatmaps of decreasing width, followed by a strip of 128 averaged values"><br><b>Convolution blocks.</b> Four blocks reduce the input from 504 to 31 time positions. The outputs are averaged into 128 features.</td>
</tr>
<tr>
<td><img src="docs/media/ml-decision.webp" alt="Class scores split into shape, timing and bias, then converted into probabilities"><br><b>Class scores.</b> Each score is the exact sum of 128 shape features, 4 timing features and a bias.</td>
<td><img src="docs/media/ml-sweep.webp" alt="A flattened section moving across a missed V beat, with the abnormal score plotted at each position"><br><b>Sensitivity.</b> The abnormal score as each section of the ECG is flattened, or as the preceding RR interval is varied from 0.3 to 2 times the average.</td>
</tr></table>

Edited beats are artificial inputs. The results describe the model's response and have no physiological meaning.

## Method

### Data

The MIT-BIH Arrhythmia Database contains 48 half-hour, two-channel recordings from 47 people, made between 1975 and 1979. Two cardiologists independently reviewed the automatic beat labels (Moody and Mark, 2001, 2005). Labels were grouped into the AAMI EC57 classes (AAMI, 2012). The N group includes bundle branch block and escape beats.

| Partition | Recordings | Use |
|---|:---:|---|
| Training | 16 | All four configurations |
| Validation | 6 | Early stopping, model selection and alarm threshold |
| Test | 21 | 47,532 beats from people outside the other two partitions |

### Model

Each beat is 504 samples of the MLII lead at 360 Hz, centred on the annotated R peak. The CNN has about 190,000 parameters. The RR configurations also take four ratios of beat-to-beat intervals. Two losses, with and without RR, and three seeds give 12 runs.

A full description is in [WALKTHROUGH.md](WALKTHROUGH.md).

<details>
<summary>Remaining 24 seconds of the record 200 excerpt</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-2-dark.svg">
  <img src="docs/media/strip-2-light.svg" width="100%" alt="Record 200, seconds 9 to 16 of the excerpt, with V beats, N beats and one S beat.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-3-dark.svg">
  <img src="docs/media/strip-3-light.svg" width="100%" alt="Record 200, seconds 17 to 24 of the excerpt. Four V beats are followed by six N beats.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-4-dark.svg">
  <img src="docs/media/strip-4-light.svg" width="100%" alt="Record 200, seconds 25 to 32 of the excerpt, with V and N beats and baseline noise.">
</picture>

</details>

### Limitations

- Beat positions come from the annotations. The network does not detect beats.
- The RR inputs use the next beat and the mean interval of the whole recording, so those models work offline only.
- The single validation set contains 30 F beats. Cross-validation was not run.
- Most S and F test beats come from a few people.
- DS2 results were seen during version 1, so the test set was not fully unseen when version 2 was designed.
- An N prediction does not establish normal sinus rhythm, because the N group is broader.

<details>
<summary><b>Sources and credits for each part</b></summary>

| Part | Status | Source |
|---|---|---|
| ECG signals, MLII lead, 360 Hz | Observed (recorded 1975–1979) | Moody and Mark (2001, 2005) |
| Beat positions and beat labels | Reported (automatic labels, reviewed by two cardiologists) | Moody and Mark (2005) |
| Records 201 and 202 from the same subject | Reported | Moody and Mark (2005) |
| N, S, V, F grouping of the labels | Standard, applied by this project | AAMI (2012) |
| Beat windows and RR-interval features | Derived by this project | `ecgcnn/data.py` |
| Model probabilities, predictions and alarms | Model output | this project |
| Filter outputs, layer activations and score parts in the explorer | Model internals, read from the checkpoint | `ecgcnn/explain.py` |
| Answers for flattened, shifted or re-timed beats | Model output on edited inputs, not recordings | `ecgcnn/explain.py` |
| Recall, precision, F1, flag metrics, per-patient results | Computed against the reference labels | this project |
| Confidence intervals | Estimated (patient-cluster bootstrap) | this project |
| Alarm threshold 0.56 and the selected model | Chosen on validation recordings | this project |

All ECG signals and reference labels, including those in the strips on this page, are from the MIT-BIH Arrhythmia Database (Moody and Mark, 2005), licensed under Open Data Commons Attribution License v1.0. Recordings are not bundled and are downloaded from PhysioNet. README media consist of this project's explorer recordings, demo excerpts, plots and diagrams, edited and exported as WebP, JPEG, PNG and SVG. No figures or outputs from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors).

</details>

## Run it

The saved models run in the [live explorer](https://ecg-beat-explorer.streamlit.app), or locally without training.

[WALKTHROUGH.md](WALKTHROUGH.md) · [historical/v1/README.md](historical/v1/README.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Install, run, retrain, render</b></summary>

### Install

Python 3.13. Dependencies are pinned in `requirements.txt`. Linux installs CPU-only PyTorch by default. For Linux GPU training, install the CUDA build first and remove the `+cpu` line.

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # CPU: pip install torch==2.14.1
.venv/Scripts/pip install -r requirements.txt
```

To retrain the models, extract the full [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) into `data/mitdb/`. The folder should contain `100.hea`, `100.dat` and `100.atr`. The explorer does not need this download. It fetches each recording from PhysioNet when selected (three files, about 2 MB).

### Explore the saved models

Run this from the repository root so Streamlit loads `.streamlit/config.toml` (theme, fonts and usage statistics disabled):

```bash
.venv/Scripts/streamlit run explorer.py
```

Restart Streamlit after changing `ecgcnn/` files, as imported modules remain in memory.

### Host the explorer on Streamlit Community Cloud (free)

The live app uses Streamlit Community Cloud. Saved checkpoints are included in the repository; missing recordings download on first use; Linux uses CPU-only PyTorch; and theme files load from `.streamlit/config.toml` and `static/`. To host it yourself, create an app at share.streamlit.io from the `main` branch, choose `explorer.py` and select Python 3.13 if available.

The free tier provides roughly 0.7–2.7 GB RAM. The explorer used about 0.75 GB locally and caches up to 4 recordings. Apps sleep after 12 hours without visitors and resume on the next visit. A new recording takes a few seconds to download.

### Retrain and evaluate

```bash
.venv/Scripts/python -m pytest                                  # 28 unit tests
.venv/Scripts/python run_experiments.py --out runs/my_run       # 4 configs x 3 seeds, about 5 min on a consumer GPU
.venv/Scripts/python summarize.py runs/my_run                   # writes runs/my_run/summary.md
```

`run_experiments.py` does not overwrite an existing run, so each run needs a new output folder. The split, seeds, hyperparameters and software versions are saved in `config.json`. CUDA seeds are set and deterministic operations are used where supported. Some PyTorch kernels can still give slightly different results.

### Render a demo video

Requires `ffmpeg` on PATH. The script rejects recordings from subjects present in the checkpoint's training or validation data.

```bash
.venv/Scripts/python demo.py --checkpoint runs/strict_2026-11-08/checkpoints/cnn+rr_weighted_seed1.pt --record 200
.venv/Scripts/python demo.py --checkpoint historical/v1/results/cnn+rr_unweighted.pt --legacy --record 200 --out v1_check.mp4
```

### Code layout

| Path | Role |
|---|---|
| `ecgcnn/data.py` | record-to-subject map, splits, AAMI labels, RR features, windows, input checks, on-demand record download |
| `ecgcnn/model.py` | 1D CNN, self-describing checkpoints, explicit `legacy=True` loading for v1 files |
| `ecgcnn/train.py` | seeded training with validation early stopping |
| `ecgcnn/metrics.py` | confusion-matrix metrics (undefined values kept as undefined), alarm metrics, patient bootstrap |
| `ecgcnn/inference.py` | per-record inference, beat status, subject-based eligibility |
| `ecgcnn/explain.py` | layer outputs, exact score split, edited-input sweeps and beat summaries for the explorer |
| `ecgcnn/live.js` | the explorer's animated canvas diagrams |
| `ecgcnn/chart.js` | the threshold chart, with values on hover |
| `.streamlit/config.toml`, `observatory.mplstyle`, `static/fonts/` | explorer theme, matching plot style, self-hosted fonts |
| `run_experiments.py`, `summarize.py`, `demo.py`, `explorer.py` | entry points |
| `readme_figures.py` | the ECG strips and weighting chart on this page |
| `record_media.py` | the explorer images on this page, recorded from the running app |

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6), NumPy and scikit-learn for class weights.
- Data: wfdb 4.3.1 reads PhysioNet ECG recordings and annotations.
- Evaluation and plots: project-specific confusion-matrix metrics and patient bootstrap, with matplotlib using `observatory.mplstyle`.
- Explorer: Streamlit 1.67 with `.streamlit/config.toml`. The animations use canvas JavaScript (`ecgcnn/live.js`) and the threshold chart uses SVG (`ecgcnn/chart.js`), both through `st.components.v2`, embedded in the page with the same fonts.
- Video and images: matplotlib and ffmpeg for demos; Playwright (headless Chrome) and Pillow for README captures (`record_media.py`); `readme_figures.py` draws the ECG strips and the weighting chart.
- Tests: 28 pytest tests for subject separation, labels, RR features, metrics, checkpoint loading, on-demand downloads and explanation calculations, including the exact sum of shape, timing and bias scores.

</details>

## References

<details>
<summary><b>Papers, data and software</b></summary>


**Research papers**

- de Chazal, P., O'Dwyer, M. and Reilly, R.B. (2004) 'Automatic classification of heartbeats using ECG morphology and heartbeat interval features', *IEEE Transactions on Biomedical Engineering*, 51(7), pp. 1196–1206. doi:10.1109/TBME.2004.827359.
- Kachuee, M., Fazeli, S. and Sarrafzadeh, M. (2018) 'ECG heartbeat classification: a deep transferable representation', *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444. doi:10.1109/ICHI.2018.00092.
- Moody, G.B. and Mark, R.G. (2001) 'The impact of the MIT-BIH Arrhythmia Database', *IEEE Engineering in Medicine and Biology Magazine*, 20(3), pp. 45–50. doi:10.1109/51.932724.

**Data and standards**

- AAMI (2012) *ANSI/AAMI EC57:2012 Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms* (reaffirmed 2020). Arlington, VA: Association for the Advancement of Medical Instrumentation. doi:10.2345/9781570204784.
- Moody, G. and Mark, R. (2005) *MIT-BIH Arrhythmia Database* (version 1.0.0). PhysioNet. doi:10.13026/C2F305.
- Pollard, T., Moody, B.E., Lehman, L.H., Gow, B.J., Fernandes, C., Xie, C., Johnson, A., Mark, R.G. and Heldt, T. (2026) 'PhysioNet as a global platform for biomedical research', *Nature Health*, 1(8), pp. 792–795. doi:10.1038/s44360-026-00096-z.

**Software**

- Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. arXiv:1912.01703, doi:10.48550/arXiv.1912.01703.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12(85), pp. 2825–2830.
- Xie, C., McCullum, L., Johnson, A., Pollard, T., Gow, B. and Moody, B. (2023) *Waveform Database Software Package (WFDB) for Python* (version 4.1.0). PhysioNet. doi:10.13026/9njx-6322. (Version 4.3.1 from PyPI was used.)

Accessed 9th of November 2026. Kachuee, Fazeli and Sarrafzadeh (2018) provided the pre-segmented Kaggle MIT-BIH dataset. It was not used, because its rows have no recording ID and a patient-separated split is therefore impossible.

</details>

## Notices

This is a learning project.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. MIT-BIH signals and annotations remain under Open Data Commons Attribution License v1.0; see [DATA-LICENCES.md](DATA-LICENCES.md). Animations and images in `docs/media/` show MIT-BIH data from this project's outputs and follow the same attribution terms.
