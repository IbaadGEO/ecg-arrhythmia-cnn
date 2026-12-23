<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-1-dark.svg">
  <img src="docs/media/strip-1-light.svg" width="100%" alt="Eight seconds of ECG from MIT-BIH record 200 on graph paper, each beat labelled by the cardiologists. Wide V beats alternate with narrow N beats, with one S beat.">
</picture>

# ECG Arrhythmia CNN

This network sorts heartbeats on an ECG. In the strip above, N is a normal beat, V is an extra beat that starts in the ventricles, the lower chambers, and S is an early beat from above them.

My first version found something good. When I gave the rarer beats more weight in training, it went from finding 54% of V beats to 91%. Then I repeated it properly and the improvement disappeared.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/weighting-dark.svg">
  <img src="docs/media/weighting-light.svg" width="100%" alt="Two slope charts of V recall before and after class weighting. In the first try, one of two lines climbs from 54% to 91%. In the repeat with three seeds and a stricter split, all six lines go down.">
</picture>

Each line is one setup with and without weighting. All six repeats went down. The 54% was the odd one out: the same network without weighting averaged 90% over three seeds.

You can watch the final model read record 200, including its mistakes, in the **[live explorer](https://ecg-beat-explorer.streamlit.app)**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-2-dark.svg">
  <img src="docs/media/strip-2-light.svg" width="100%" alt="The next eight seconds of record 200, with V beats, N beats and one S beat.">
</picture>

## What went wrong the first time

**Records 201 and 202 belong to the same person** (Moody and Mark, 2005). The widely used DS1/DS2 split puts them on opposite sides, so even with the recordings kept apart, I had trained and tested on the same person. I had also used a single random seed.

The split comes from de Chazal, O'Dwyer and Reilly (2004), who reported 75.9% sensitivity and 38.5% positive predictivity for S beats. For the repeat I kept people apart, set aside a validation group and ran three seeds of each setup. That changes the test, so my results aren't a direct comparison with theirs.

| Recordings | How I used them |
|---|---|
| 16 for training | I trained all four configurations on the same recordings. |
| 6 for validation | I used these to decide when to stop training, which model to keep and where to set the alarm threshold. |
| 21 for testing | I evaluated 47,532 beats from people outside the training and validation sets. I mapped recordings to people and added a unit test to check the split. |

<details>
<summary>Both versions replaying the same eight seconds, with their recall charts</summary>

I kept the same eight seconds of record 200 (966–974 s) in both demos. In v2 you can see the false alarms I left unmarked in v1. I recorded the [full videos](https://github.com/IbaadGEO/ecg-arrhythmia-cnn/releases/tag/v2.0) before I changed the explorer theme.

<table>
<tr>
<td width="50%"><img src="docs/media/demo_v1.webp" alt="v1 demo excerpt: predicted class above each beat, cardiologist label below with a tick or cross"><br><b>v1 demo.</b> CNN + RR with plain loss, trained on all 22 DS1 recordings with one seed and no validation set. On record 200 it flagged 816 of 857 abnormal beats and 162 of 1,742 N-group beats (9.3%). False alarms were not identified on screen.</td>
<td width="50%"><img src="docs/media/demo_v2.webp" alt="v2 demo excerpt: each beat labelled correct, false alarm or missed, with running counts"><br><b>v2 demo.</b> The validation-selected model at threshold 0.56 flagged 825 of 857 abnormal beats and 412 of 1,742 N-group beats (23.7%) in record 200. Misses and false alarms are shown. One recording is not enough for a fair comparison between the protocols.</td>
</tr>
<tr>
<td><img src="docs/media/recall_v1.png" alt="v1 per-class recall bar chart for beat-split and patient-split models"><br><b>v1 recall.</b> Results come from one seed. The conventional DS1/DS2 split includes subject overlap between records 201 and 202. The beat-level split also mixes beats from the same patients, including overlapping windows.</td>
<td><img src="docs/media/recall_v2.png" alt="v2 per-class recall bar chart, mean and standard deviation over three seeds"><br><b>v2 recall.</b> Strict subject-separated split, mean ± standard deviation over 3 seeds. The v1 finding that weighting increased V recall from 54% to 91% did not hold.</td>
</tr>
</table>

<sub>ECG signals and reference labels come from MIT-BIH record 200 (Moody and Mark, 2005), under ODC-By 1.0. The excerpts were taken from `demo.py` videos and converted to animated WebP at 8 fps. `demo.py` retains its own video layout.</sub>

</details>

## What the repeat found

| Config | N group | S | V | F |
|---|---|---|---|---|
| CNN, plain | 87.9 ± 5.4 [79.9, 94.5] | 0.4 ± 0.2 [0.3, 1.7] | 90.4 ± 3.0 [80.1, 95.6] | 6.1 ± 10.6 [0.0, 7.7] |
| CNN, weighted | 82.4 ± 11.0 [75.6, 89.1] | 3.2 ± 1.8 [0.8, 16.0] | 83.5 ± 3.7 [68.0, 92.7] | 17.9 ± 26.2 [0.0, 18.8] |
| CNN+RR, plain | 86.0 ± 6.0 [77.2, 93.2] | 2.2 ± 1.5 [0.5, 10.7] | 92.2 ± 2.6 [82.7, 96.6] | 0.4 ± 0.7 [0.0, 0.5] |
| CNN+RR, weighted | 87.1 ± 3.7 [80.9, 93.1] | 3.4 ± 1.3 [0.6, 16.3] | 85.7 ± 6.4 [71.6, 93.5] | 12.1 ± 20.4 [0.0, 12.9] |

Recall (%) for each class across the 21 test recordings: mean of three seeds ± standard deviation, with 95% intervals from resampling whole patients 2,000 times. RR means the model also gets the time between beats. The [full breakdown](runs/strict_2026-11-08/summary.md) includes precision, F1, counts and results by patient.

Weighting didn't reliably help with any of the rarer beats. Mean S recall stayed below 4% in every setup. F looks better on average, but seed 1 pulls that mean up: in nine of the 12 runs F recall was 5.4% or lower. Adding RR intervals gave no consistent improvement either.

A few people supply most of the rare beats. Record 232 alone has 1,382 of the 1,782 S beats, and 362 of the 387 F beats come from record 213.

### How often was the alarm right?

The alarm only asks whether a beat is abnormal, using `1 − p(N)`, so it can be right even when the exact type is wrong. I chose the model (weighted, with RR, seed 1) and the 0.56 threshold on the validation recordings.

It caught 3,429 of the 5,369 abnormal test beats (63.9%). It also went off for 5,668 of the 42,163 N beats (13.4%), so of its 9,097 alarms, 37.7% were right. Accuracy would have hidden this. Calling every beat N scores roughly 90%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-3-dark.svg">
  <img src="docs/media/strip-3-light.svg" width="100%" alt="Eight more seconds of record 200. After three V beats and one tall V beat, the rhythm settles into six N beats.">
</picture>

## Watch it read an ECG

<img src="docs/media/explorer.webp" width="100%" alt="The explorer's live monitor: an ECG trace from record 200 sweeps across the screen; the model's label appears above each beat once its input is complete, the cardiologists' label sits below, and a side panel shows the latest beat's percentages, the alarm meter and a running tally">

The delay before each label is real: the model needs the whole window and the next beat first. The replay runs in real time, but the classification is done offline with beat positions I already know.

In the [explorer](https://ecg-beat-explorer.streamlit.app), select record 200, move the alarm threshold and watch the false alarms change. Then open **Beat** and filter for a missed one. All 12 repeat models are there with the four originals, and each only shows recordings from unseen (test) patients.

<details>
<summary>What you can change, and what each view shows</summary>

| You choose | You get |
|---|---|
| Recording and alarm threshold (checkpoint and data folder under *Advanced*) | Only recordings from subjects unseen by the chosen model. Missing recordings download from PhysioNet on first use. |
| A threshold | Updated headline numbers, whole-record tables and a chart of both alarm measures at every threshold, labelled on the lines. 0.56 is the validated value; anything else is marked exploratory. |
| A beat filter | All, correct, wrong 4-class guess, alarm with the wrong type, missed abnormal, false alarm, as chips with their counts. A time slider and Previous / Next buttons step through them. |
| A beat | A coloured, labelled status (correct, wrong class, missed, false alarm), ±3 s of context with predicted labels above and reference labels below, the 504-sample model input, sorted and labelled probabilities, RR intervals in seconds and as ratios. |
| *A simpler explanation* | The same beat in everyday words: a one-line verdict, the experts' label against the model's top guess, and a bar showing how unusual the model rated it against the alarm line. |

<table>
<tr>
<td width="55%" valign="top"><img src="docs/media/threshold.webp" alt="Whole-record tables and the recall and precision against threshold chart updating as the alarm threshold slider moves away from 0.56 and back"><br><b>Alarm threshold.</b> The headline numbers, tables and chart all follow the slider. The alarm uses <i>1 − p(N)</i> independently of the 4-class prediction. At threshold 0.56 on record 200, it flags 825 of 857 abnormal beats but also 412 of 1,742 N-group beats (23.7% false alarms).</td>
<td width="45%" valign="top"><img src="docs/media/beat.jpg" alt="A ventricular beat on record 200 that the model missed: Previous and Next beat buttons; the ±3 s context with predicted and reference labels, the 504-sample model input and the RR intervals; a red missed-abnormal status label, the beat's reference and prediction, the 'A simpler explanation' panel explaining the miss in everyday words and the sorted class probabilities"><br><b>A missed V beat.</b> The explorer gives both the model's detailed output and a simpler explanation. It uses the word <i>scores</i>, not <i>confidence</i>, because the softmax outputs are not calibrated.</td>
</tr></table>

On a phone, the verdict appears above the ECG traces in a single column. Labels sit alongside the Okabe–Ito colours (off-white for N, sky blue for S, orange for V and reddish purple for F). For the original models you'll see a warning, because I never validated an alarm threshold for them. The app starts them at 0.50.

</details>

## Take one mistake apart

**How it works** follows a beat you pick through the network, using the loaded model's own weights. You can change the input and see how that model responds.

<table>
<tr>
<td width="50%"><img src="docs/media/ml-detector.webp" alt="One first-layer detector sliding along the beat: a box of 7 samples moves left to right, the inset multiplies them by the detector's 7 weights, and the detector's output fills in underneath"><br><b>Pattern detectors.</b> You can follow any of the 32 first-layer filters across the 504-sample ECG window. The diagram shows its 7 input samples, 7 learned weights and output after scaling and ReLU. A separate 7-slider example lets you build your own filter.</td>
<td width="50%"><img src="docs/media/ml-layers.webp" alt="The beat passing through four layers shown as heatmaps of shrinking width, then collapsing into a strip of 128 averaged values"><br><b>Bigger patterns.</b> Heatmaps show the four convolution blocks reducing the input from 504 to 252, 126, 63 and 31 time positions. The final outputs are averaged into 128 features. You can select any one and see where it responds along the beat and how it contributes to each class score.</td>
</tr>
<tr>
<td><img src="docs/media/ml-decision.webp" alt="Each class score built from a shape part, a timing part and a starting point, then converted into percentages and the alarm meter"><br><b>The decision.</b> Each class score is broken down into the 128 shape features, 4 RR timing features and a bias before softmax converts it into a percentage. You can remove the shape or timing contribution from the calculation and compare the exact score components in a table.</td>
<td><img src="docs/media/ml-sweep.webp" alt="A flattened stretch sliding across a missed ventricular beat while a curve below records the model's chance-not-ordinary at each position, against the alarm line"><br><b>What it relies on.</b> The app flattens one section of the ECG at a time and plots how the output changes. In the example of a missed V beat, the abnormal score remains well below the alarm threshold. Another sweep varies the preceding RR interval from 0.3× to 2× the average. You can try both changes manually.</td>
</tr></table>

Try changing the height of the trace or shifting its baseline in *What goes in*. Once the app normalises the 1.4-second window, those changes disappear. These are artificial edits, so they say what the model relies on and nothing about how a heart would behave.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/strip-4-dark.svg">
  <img src="docs/media/strip-4-light.svg" width="100%" alt="The last eight seconds, with V beats returning among N beats under a noisy baseline.">
</picture>

## The data

The MIT-BIH Arrhythmia Database has 48 half-hour, two-channel ECG recordings from 47 people, collected between 1975 and 1979. Two cardiologists independently reviewed the automatic beat labels (Moody and Mark, 2001 and 2005). The strips on this page are 32 consecutive seconds of record 200. One large square is 0.2 seconds across and 0.5 mV high.

I grouped the labels using AAMI EC57 (AAMI, 2012). Around nine in ten beats are N, which also includes bundle branch block and escape beats. The others are supraventricular ectopic (S), ventricular ectopic (V) and fusion (F). Each beat goes in as 504 samples of the MLII lead at 360 Hz, centred on its annotated R peak, with 4 RR ratios where used. The 1D CNN has about 190k parameters. With plain or weighted loss, with or without RR, and seeds 0, 1 and 2, that made 12 runs.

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

If you just want to try the saved models, open the [live explorer](https://ecg-beat-explorer.streamlit.app). You can also run them locally without training anything.

[WALKTHROUGH.md](WALKTHROUGH.md) · [historical/v1/README.md](historical/v1/README.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Install, run, retrain, render</b></summary>

### Install

I used Python 3.13. Dependencies are pinned in `requirements.txt`. Linux installs CPU-only PyTorch by default. For Linux GPU training, install the CUDA build first and remove the `+cpu` line.

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # CPU: pip install torch==2.14.1
.venv/Scripts/pip install -r requirements.txt
```

To retrain the models, extract the full [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) into `data/mitdb/`. Check that `data/mitdb/100.hea`, `100.dat` and `100.atr` are there. For the explorer alone, you can skip this download. It fetches missing recordings from PhysioNet as you select them (three files, about 2 MB per recording).

### Explore the saved models (no training needed)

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

Choose a new output folder each time because `run_experiments.py` won't overwrite an existing run. I save the split, seeds, hyperparameters and software versions in `config.json`. I set the CUDA seeds and use deterministic operations where supported. Some PyTorch kernels can still give slightly different results.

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
| `ecgcnn/explain.py` | layer outputs, exact score split, edited-input sweeps and plain-language summaries for the explorer |
| `ecgcnn/live.js` | the explorer's animated canvas diagrams |
| `ecgcnn/chart.js` | the threshold chart, with values you can read by pointing at it |
| `.streamlit/config.toml`, `observatory.mplstyle`, `static/fonts/` | explorer theme, matching plot style, self-hosted fonts |
| `run_experiments.py`, `summarize.py`, `demo.py`, `explorer.py` | entry points |
| `readme_figures.py` | the ECG strips and weighting chart on this page |

### Limitations

- I used the annotated beat locations. The CNN doesn't find beats on its own.
- The RR models need the next beat and the mean interval across the recording, which limits them to offline use.
- N includes bundle branch block and escape beats, so an N prediction doesn't establish normal sinus rhythm.
- I used one fixed validation set with just 30 F beats and didn't run cross-validation. A few people also account for most of the S and F test beats.
- I had already looked at DS2 during v1. Even with the corrected split, I can't describe the entire test set as untouched.
- The edits in the explorer test one checkpoint at a time using artificial inputs outside the training data.


</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6), NumPy and scikit-learn for class weights.
- Data: wfdb 4.3.1 reads PhysioNet ECG recordings and annotations.
- Evaluation and plots: project-specific confusion-matrix metrics and patient bootstrap, with matplotlib using `observatory.mplstyle`.
- Explorer: Streamlit 1.67 with `.streamlit/config.toml`. The animations use canvas JavaScript (`ecgcnn/live.js`) and the threshold chart uses SVG (`ecgcnn/chart.js`), both through `st.components.v2`, embedded in the page with the same fonts.
- Video and images: matplotlib and ffmpeg for demos; Playwright (headless Chromium) and Pillow for README captures; `readme_figures.py` draws the ECG strips and the weighting chart.
- Tests: 28 pytest tests for subject separation, labels, RR features, metrics, checkpoint loading, on-demand downloads and explanation calculations, including the exact sum of shape, timing and bias scores.

</details>

<details>
<summary><b>References</b></summary>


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

Accessed 9th of November 2026. Kachuee, Fazeli and Sarrafzadeh (2018) provided the pre-segmented Kaggle MIT-BIH dataset. I did not use it because each row has 187 samples and a label but no recording ID, making a patient-separated split impossible.

</details>

## Notices

This is a learning project. I used MIT-BIH recordings and annotations. I've kept the code and results from my first attempt, including the mistakes, in [historical/v1](historical/v1/README.md).

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. MIT-BIH signals and annotations remain under Open Data Commons Attribution License v1.0; see [DATA-LICENCES.md](DATA-LICENCES.md). Animations and images in `docs/media/` show MIT-BIH data from this project's outputs and follow the same attribution terms.
