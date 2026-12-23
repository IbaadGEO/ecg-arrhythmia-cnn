<div align="center">

<img src="docs/media/banner.svg" width="100%" alt="ECG Arrhythmia CNN: heartbeat classes from a 1D CNN, tested on unseen (test) patients. Behind the title, an ECG trace from MIT-BIH record 200 with each beat labelled N, S or V by the cardiologists' reference annotations.">

[![Live explorer](https://img.shields.io/badge/live-explorer-f2c94c?style=flat-square&labelColor=161c22)](https://ecg-beat-explorer.streamlit.app) [![Demo videos](https://img.shields.io/badge/demo-videos-56c7b8?style=flat-square&labelColor=161c22)](https://github.com/IbaadGEO/ecg-arrhythmia-cnn/releases/tag/v2.0) ![Python 3.13](https://img.shields.io/badge/Python-3.13-f2c94c?style=flat-square&labelColor=161c22) ![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-f2c94c?style=flat-square&labelColor=161c22) ![Streamlit 1.67](https://img.shields.io/badge/Streamlit-1.67-f2c94c?style=flat-square&labelColor=161c22) [![Data: MIT-BIH, ODC-By 1.0](https://img.shields.io/badge/data-MIT--BIH_ODC--By_1.0-8b949a?style=flat-square&labelColor=161c22)](DATA-LICENCES.md) [![Code: MIT](https://img.shields.io/badge/code-MIT-8b949a?style=flat-square&labelColor=161c22)](LICENSE)

**[Open the live explorer ↗](https://ecg-beat-explorer.streamlit.app)** · **[The question](#the-question)** · **[The explorer](#the-explorer)** · **[Inside the model](#inside-the-model)** · **[Results](#results)** · **[v1 against v2](#v1-against-v2)** · **[Run it](#run-it)**

<img src="docs/media/glance.svg" width="100%" alt="At a glance: tested on 21 unseen (test) patients (47,532 beats); 63.9% of abnormal beats alarmed (3,429 of 5,369); 13.4% of N-group beats falsely alarmed (5,668 of 42,163); S recall below 4% in every setup, and class weighting did not fix it.">

</div>

<div align="center">

<img src="docs/media/explorer.webp" width="100%" alt="The explorer's live monitor: an ECG trace from record 200 sweeps across the screen; the model's label appears above each beat once its input is complete, the cardiologists' label sits below, and a side panel shows the latest beat's percentages, the alarm meter and a running tally">

<sub>I'm replaying record 200 here. This person is one of the unseen (test) patients. Watch for the delay before each prediction appears. It needs the full ECG window and the next beat. The outlined labels are alarms, and the panel keeps count of correct predictions, misses and false alarms.</sub>

</div>

## The question

I could get roughly 90% accuracy on these ECGs by calling every beat an N beat. I'd also miss every single S, V and F beat.

So I wanted to see whether giving the rarer beats more weight during training would help a convolutional neural network (CNN) pick them up. I also tried giving it the time between beats alongside the shape of the ECG trace.

### Why I redid the experiment

In v1, weighting the classes brought my recall for V beats up from 54% to 91%. When I repeated the experiment with a stricter split and three random seeds, that result didn't hold up.

The issue with the split is easy to miss. **Records 201 and 202 belong to the same person** (Moody and Mark, 2005). The widely used DS1/DS2 split puts them on opposite sides. So even if I'd kept the recordings separate, I could still have trained and tested on the same person.

That split comes from de Chazal, O'Dwyer and Reilly (2004), who divided the 44 non-paced recordings into two sets. They reported 75.9% sensitivity and 38.5% positive predictivity for S beats. I changed the split for v2, so the results below aren't a direct comparison with theirs.

### What counts as a beat here?

I used the MIT-BIH Arrhythmia Database. It contains 48 half-hour, two-channel ECG recordings from 47 people, collected between 1975 and 1979. Two cardiologists independently reviewed the automatic beat annotations (Moody and Mark, 2001 and 2005).

An ECG records the heart's electrical activity. I used the supplied annotations to locate each beat around the R peak of the QRS complex. The time from one R peak to the next is the RR interval.

I grouped the labels using AAMI EC57 (AAMI, 2012). Around nine in ten beats fall into N, which also includes bundle branch block and escape beats. The other groups are supraventricular ectopic (S), ventricular ectopic (V) and fusion (F). I measured recall separately for each group. For example, out of all the beats labelled S by the cardiologists, how many did the model also call S?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/flow-dark.svg">
  <img src="docs/media/flow-light.svg" width="100%" alt="The pipeline: an ECG (MLII lead, 360 Hz) gives each beat at its annotated R peak; the input is 504 samples plus 4 RR ratios; a 1D CNN with about 190k parameters outputs p(N,S,V,F); the class is the argmax; the alarm fires when 1 − p(N) is at least the threshold t.">
</picture>

### How I tested it

I trained the CNN with standard cross-entropy and then with class-weighted cross-entropy. I repeated both experiments with RR intervals included. With seeds 0, 1 and 2, that gave me 12 runs.

| Recordings | How I used them |
|---|---|
| 16 for training | I trained all four configurations on the same recordings. |
| 6 for validation | I used these to decide when to stop training, which model to keep and where to set the alarm threshold. |
| 21 for testing | I evaluated 47,532 beats from people outside the training and validation sets. I mapped recordings to people and added a unit test to check the split. |

I reported precision, recall and F1 for each class, plus macro F1 and balanced accuracy. I also counted how often the alarm caught abnormal beats, how often it was right and how often it flagged N beats. The results include counts and a breakdown by patient.

The replay runs in real time, but the classification happens offline. I already know where each beat is, and the RR features use both the next beat and the average interval for the entire recording.

## The explorer

Open the [live explorer](https://ecg-beat-explorer.streamlit.app) and select record 200. In **Record**, move the alarm threshold and watch what happens to the number of false alarms. Then open **Beat**, filter for a missed abnormal beat and use **How it works** to follow that beat through the network.

I included all 12 v2 checkpoints and the four from v1. Each model only shows recordings from people it hasn't seen. The URL remembers the recording and tab, so you can share that view. You can also [run it locally](#run-it).

<img src="docs/media/app.jpg" width="100%" alt="The explorer's first screen: a sidebar with the recording and alarm threshold; four headline numbers (beats, correct class, abnormal beats caught, false alarm rate); the Record, Beat and How it works tabs; whole-record results tables and a chart of both alarm measures at every threshold">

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
</tr>
</table>

On a phone, the verdict appears above the ECG traces in a single column. I used text labels alongside the Okabe–Ito colours (off-white for N, sky blue for S, orange for V and reddish purple for F) on a dark ECG grid. Timing explanations only appear for models that use RR intervals. For v1 you'll see a warning because I never validated an alarm threshold for those models. The app starts them at 0.50.

## Inside the model

I wanted to be able to pick a beat the model got wrong and see what contributed to that prediction. **How it works** starts with a 20-second replay and follows the selected beat through five steps. The animations use the loaded model's weights and activations, so you can change the input and see how that particular model responds.

<table>
<tr>
<td width="50%"><img src="docs/media/ml-detector.webp" alt="One first-layer detector sliding along the beat: a box of 7 samples moves left to right, the inset multiplies them by the detector's 7 weights, and the detector's output fills in underneath"><br><b>Pattern detectors.</b> You can follow any of the 32 first-layer filters across the 504-sample ECG window. The diagram shows its 7 input samples, 7 learned weights and output after scaling and ReLU. A separate 7-slider example lets you build your own filter.</td>
<td width="50%"><img src="docs/media/ml-layers.webp" alt="The beat passing through four layers shown as heatmaps of shrinking width, then collapsing into a strip of 128 averaged values"><br><b>Bigger patterns.</b> Heatmaps show the four convolution blocks reducing the input from 504 to 252, 126, 63 and 31 time positions. The final outputs are averaged into 128 features. You can select any one and see where it responds along the beat and how it contributes to each class score.</td>
</tr>
<tr>
<td><img src="docs/media/ml-decision.webp" alt="Each class score built from a shape part, a timing part and a starting point, then converted into percentages and the alarm meter"><br><b>The decision.</b> Each class score is broken down into the 128 shape features, 4 RR timing features and a bias before softmax converts it into a percentage. You can remove the shape or timing contribution from the calculation and compare the exact score components in a table.</td>
<td><img src="docs/media/ml-sweep.webp" alt="A flattened stretch sliding across a missed ventricular beat while a curve below records the model's chance-not-ordinary at each position, against the alarm line"><br><b>What it relies on.</b> The app flattens one section of the ECG at a time and plots how the output changes. In the example of a missed V beat, the abnormal score remains well below the alarm threshold. Another sweep varies the preceding RR interval from 0.3× to 2× the average. You can try both changes manually.</td>
</tr>
</table>

In *What goes in*, try changing the height of the trace or shifting its baseline. Once the app normalises the 1.4-second window, those changes disappear. Now move the window itself. The model sees a different section of the recording.

I use these edits to test what affects a prediction. They're artificial changes, so I can't draw conclusions about how a heart would behave. You can replay each diagram, and the animations respect reduced-motion settings.

## Results

For each beat I took the class with the highest score. The table shows recall (%) for each class across the 21 test recordings, averaged over three seeds ± standard deviation. I resampled whole patients 2,000 times to estimate the 95% intervals in brackets. The [full breakdown](runs/strict_2026-11-08/summary.md) includes the counts.

| Config | N group | S | V | F |
|---|---|---|---|---|
| CNN, plain | 87.9 ± 5.4 [79.9, 94.5] | 0.4 ± 0.2 [0.3, 1.7] | 90.4 ± 3.0 [80.1, 95.6] | 6.1 ± 10.6 [0.0, 7.7] |
| CNN, weighted | 82.4 ± 11.0 [75.6, 89.1] | 3.2 ± 1.8 [0.8, 16.0] | 83.5 ± 3.7 [68.0, 92.7] | 17.9 ± 26.2 [0.0, 18.8] |
| CNN+RR, plain | 86.0 ± 6.0 [77.2, 93.2] | 2.2 ± 1.5 [0.5, 10.7] | 92.2 ± 2.6 [82.7, 96.6] | 0.4 ± 0.7 [0.0, 0.5] |
| CNN+RR, weighted | 87.1 ± 3.7 [80.9, 93.1] | 3.4 ± 1.3 [0.6, 16.3] | 85.7 ± 6.4 [71.6, 93.5] | 12.1 ± 20.4 [0.0, 12.9] |

> [!IMPORTANT]
> **Weighting the classes didn't reliably help with the rarer beats.** Mean S recall stayed below 4% in every configuration. For V beats, weighting reduced recall from 90.4% to 83.5% without RR and from 92.2% to 85.7% with RR.

F recall looks better on average with weighting. Once I looked at the individual runs, I could see how much seed 1 was pulling up the mean. In nine of the 12 runs, F recall was 5.4% or lower. Adding RR intervals didn't give me a consistent improvement either.

### How often was the alarm right?

The alarm uses `1 − p(N)`, so it can flag a beat as abnormal even if it gets the exact type wrong. I used the weighted CNN with RR, seed 1, and a threshold of 0.56. I chose both the model and the threshold on the validation recordings.

Of the 5,369 abnormal test beats, the alarm picked up 3,429 (63.9%). Looking at it from the other direction, it went off 9,097 times and was right 3,429 times (37.7%). The other 5,668 alarms came from the 42,163 N beats, giving a false alarm rate of 13.4%.

One thing I'd keep in mind is how concentrated the rare beats are. Record 232 alone accounts for 1,382 of the 1,782 S beats. For F beats, 362 of 387 come from record 213.

## v1 against v2

<details>
<summary><b>Show the v1 and v2 demos and recall charts</b></summary>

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

## Where each part comes from

<details>
<summary><b>Show where each part comes from, with data and font credits</b></summary>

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

All ECG signals and reference labels, including those in the banner, are from the MIT-BIH Arrhythmia Database (Moody and Mark, 2005), licensed under Open Data Commons Attribution License v1.0. Recordings are not bundled and are downloaded from PhysioNet. README media consist of this project's explorer recordings, demo excerpts, plots and diagrams, edited and exported as WebP, JPEG, PNG and SVG. No figures or outputs from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The banner and figures strip embed Barlow Semi Condensed and JetBrains Mono.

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
- Video and images: matplotlib and ffmpeg for demos; Playwright (headless Chromium) and Pillow for README captures; SVG banner and figures strip drawn from record 200.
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

This is a learning project and not a medical device. I used MIT-BIH recordings and annotations. I've kept the code and results from my first attempt, including the mistakes, in [historical/v1](historical/v1/README.md).

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. MIT-BIH signals and annotations remain under Open Data Commons Attribution License v1.0; see [DATA-LICENCES.md](DATA-LICENCES.md). Animations and images in `docs/media/` show MIT-BIH data from this project's outputs and follow the same attribution terms.
