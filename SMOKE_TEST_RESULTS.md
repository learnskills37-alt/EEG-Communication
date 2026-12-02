# Executed checks and results

Executed on Linux with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3,
scikit-learn 1.8.0, MNE 1.13.2, PyTorch 2.15.0 CPU, and BrainFlow 5.24.0.
The notebook passed nbformat validation and its default cells executed in a fresh Jupyter
kernel. Public and optional local-data settings were also executed by running the notebook’s
code cells in order. PyTorch reported no CUDA runtime on this machine.

## Synthetic demo (simulated)

| Check | Result |
|---|---|
| Candidate followed by valid rest and confirmation | Passed. Final Telugu text and one speech stub event. |
| Inactivity | Passed. Timeout with zero final output events. |
| Activity during the rest check | Passed. Invalid rest with zero final output events. |
| Positive score after the deadline | Passed. Timeout with zero final output events. |
| Flat confirmation channel | Passed. Poor signal quality with zero final output events. |
| Missing confirmation data | Passed. Cancellation with zero final output events. |
| Repeated confirmation after acceptance | Passed. One final text and speech stub event total. |
| Unstable candidate | Passed. No proposal or final delivery. |
| Sample manifest and CSV | Passed. Eight channels, 4,000 samples, two opportunities. |
| Schema rejects an invalid exposure interval | Passed. |
| EEGNet, classical baselines, two-session fitting, held-session replay and reporting | Passed using artificially separable EEG and one simulated participant. |
| BrainFlow virtual board acquisition | Passed. 313 samples on the observed 1.25-second capture. |
| Configurable stub and text outputs | Passed. Exactly one final output on accepted replay, no final output on timeout. |

The synthetic EEG fit used 10 epochs and predeclared smoke-only thresholds that differ from
the GNITS defaults. Both arms replayed the same 26 opportunities (208 seconds), of which 18 were
intended deliveries. Rates below demonstrate arithmetic over short artificial exposure.

| Synthetic paired metric | Ungated | Gated |
|---|---:|---:|
| Cue-level message accuracy | 50.0% | 41.7% |
| Balanced accuracy | 50.0% | 41.7% |
| Macro-F1 | 0.400 | 0.361 |
| Correct deliveries out of 18 | 10 | 10 |
| Correct delivery rate | 55.6% | 55.6% |
| Unintended deliveries | 16 | 8 |
| Unintended deliveries per synthetic hour | 276.92 | 138.46 |
| Mean cue-to-correct delivery (s) | 2.00 | 5.00 |
| Mean confirmation-window processing to stub completion (ms) | Unavailable | 1.68 |
| Maximum confirmation-window processing to stub completion (ms) | Unavailable | 3.18 |
| Mean decision to text-ready (ms) | Unavailable | 0.003 |

The gated replay accepted 0/8 designated
no-delivery candidates and rejected 0/18
designated delivery candidates. The system still delivered wrong message IDs on some successful
confirmations. The simultaneous clean sensor-group error table had 48 matched
windows with counts `[[24, 0], [24, 0]]`. Phi was unavailable because the motor error indicator
was constant in these windows.

Synthetic paired confusion matrices use labels `water, pain, position, toilet, hungry, family, abstain` in row/column order.

- Ungated `[[4, 0, 0, 0, 0, 0, 0], [0, 4, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 4, 0, 0], [4, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]]`
- Gated `[[4, 0, 0, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0, 2], [4, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 2], [0, 0, 0, 0, 4, 0, 0], [2, 0, 0, 0, 0, 0, 2], [0, 0, 0, 0, 0, 0, 0]]`

## Public dataset experiment

Two real datasets were downloaded and trained separately for eight CPU epochs.
A fresh participant download and load also passed for both datasets using the notebook helpers.
The imagined-speech task used FEIS v1.1 participants 01–04 for training, 05 for validation, and
06 for testing. It retained 789/800 windows and 160/160 trials on the held-out participant.
EEGMMIDB v1.0.0 used S001–S005 for training, S006 for validation, and S007 for testing, with
runs 04, 08 and 12 per subject. It retained 45/360 windows and 34/90 trials for S007 under the
fixed quality thresholds. The initial subject range ending at S006 left S005 with no clean
validation windows. The successful run added S007 with the same quality limits.
[FEIS official release](https://zenodo.org/records/3554128) · [PhysioNet official release](https://physionet.org/content/eegmmidb/1.0.0/)

| Dataset | Held-out participant | Model | Trials | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|---:|
| FEIS | 06 | baseline | 160 | 6.88% | 6.88% | 0.0328 |
| FEIS | 06 | EEGNet | 160 | 8.12% | 8.12% | 0.0669 |
| EEGMMIDB | S007 | baseline | 34 | 23.53% | 21.85% | 0.2124 |
| EEGMMIDB | S007 | EEGNet | 34 | 32.35% | 25.56% | 0.1996 |

For the PhysioNet right-fist decision, counts use rest and left-fist trials as negatives.

- baseline false accepts 3/24 (12.5%), false rejects 9/10 (90.0%).
- EEGNet false accepts 7/24 (29.2%), false rejects 9/10 (90.0%).

The high PhysioNet rejection rate limits interpretation to the retained trials.

### Public confusion matrices

Rows are true labels and columns are predicted labels.

**FEIS 06, baseline.** Label order `fleece, goose, trap, thought, m, n, ng, f, s, sh, v, z, zh, p, t, k`.

```text
 0  0  1  1  0  0  0  0  0  1  3  3  0  0  0  1
 0  0  1  1  0  0  0  0  0  3  4  1  0  0  0  0
 0  0  2  0  0  1  0  0  0  2  3  1  0  1  0  0
 0  1  0  0  0  0  0  0  0  2  1  4  0  1  0  1
 0  0  0  0  0  0  0  0  0  3  5  2  0  0  0  0
 0  0  1  0  0  0  0  0  0  4  4  1  0  0  0  0
 0  1  1  0  0  0  0  0  0  3  1  3  0  1  0  0
 0  0  0  0  0  1  0  0  0  2  3  2  0  1  0  1
 0  1  0  0  0  0  0  0  0  4  3  1  0  0  1  0
 0  2  1  0  0  0  0  0  0  3  3  1  0  0  0  0
 0  0  0  0  0  0  0  0  0  4  4  2  0  0  0  0
 0  1  2  0  0  0  0  0  0  3  1  2  0  0  0  1
 0  1  1  0  0  0  0  0  0  3  3  0  0  0  0  2
 0  1  1  0  0  0  0  0  0  3  3  1  0  0  0  1
 0  1  2  0  0  1  0  0  0  1  4  1  0  0  0  0
 0  1  1  0  0  0  0  0  0  5  2  1  0  0  0  0
```

**FEIS 06, EEGNet.** Label order `fleece, goose, trap, thought, m, n, ng, f, s, sh, v, z, zh, p, t, k`.

```text
 0  0  0  0  2  0  0  2  4  0  0  0  1  1  0  0
 0  3  0  1  0  0  0  0  2  0  1  0  3  0  0  0
 0  0  0  0  2  0  0  3  3  0  0  0  2  0  0  0
 0  0  0  1  2  2  1  3  0  0  0  0  0  0  1  0
 0  0  0  2  0  0  0  4  0  0  0  0  4  0  0  0
 0  1  0  1  1  2  0  1  3  0  0  0  0  0  1  0
 0  3  0  1  1  0  2  0  0  0  0  0  1  0  2  0
 0  0  0  1  3  0  1  1  2  0  0  0  2  0  0  0
 0  0  0  2  1  1  0  1  2  1  0  0  2  0  0  0
 0  2  0  1  0  1  0  1  5  0  0  0  0  0  0  0
 0  0  1  0  2  0  0  3  1  0  0  0  2  0  1  0
 0  1  0  1  1  0  1  4  1  0  0  0  1  0  0  0
 0  1  0  2  0  1  1  1  1  0  0  1  2  0  0  0
 0  2  0  0  2  0  0  4  2  0  0  0  0  0  0  0
 0  0  0  0  3  2  0  2  1  0  0  0  1  1  0  0
 0  1  0  0  3  0  0  3  1  0  0  0  2  0  0  0
```

**EEGMMIDB S007, baseline.** Label order `rest, left, right`.

```text
 5  8  2
 6  2  1
 6  3  1
```

**EEGMMIDB S007, EEGNet.** Label order `rest, left, right`.

```text
10  0  5
 7  0  2
 9  0  1
```

## GNITS volunteer evaluation and hardware

No GNITS volunteer EEG or physical Cyton was supplied. The ten-volunteer chance tests and
all measured GNITS participant, joint replay, sensor-error, delivery, unintended-rate and
latency outcomes are unavailable. Public proxy outcomes and synthetic checks leave the
GNITS proposal targets unevaluated.

The Colab-hosted GPU runtime, real serial acquisition and synchronized acoustic onset were
unavailable here. The optional Gemma model and audible eSpeak playback were left unexecuted.
They require accepted model access and weights, or a speech executable and an audio path.
