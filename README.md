# GNITS Phase 1 EEG communication prototype

This healthy-volunteer laboratory prototype implements the GNITS SEED slide deck’s six-intent message decoder and separate right-hand imagery confirmation gate. The notebook contains all code. See `SMOKE_TEST_RESULTS.md` for executed checks, dataset results and unavailable measurements.

## Run in Colab

1. Open [Google Colab](https://colab.research.google.com/). Select **File → Upload notebook** and upload `GNITS_Phase1.ipynb`.
2. Choose **Runtime → Run all** for the default CPU smoke test. It uses simulated EEG and mock scores. Everything in the default workflow runs without public data, credentials, an LLM or hardware.
3. For other modes, edit the **Execution controls** cell and rerun from the top. Set `RUN_SMOKE = False` to skip the synthetic checks. To train on GPU, choose **Runtime → Change runtime type → GPU** first. The notebook uses CUDA when available, and the smoke test always uses CPU.

| Mode | Settings and inputs |
|---|---|
| Public FEIS v1.1 | Set `RUN_FEIS = True` and `DOWNLOAD_PUBLIC = True` for participants 01–06. For a local copy, set `FEIS_ROOT` and keep downloads disabled. Download and extract the archive, or provide `experiments/NN/thinking.zip` or `experiments/NN/thinking.csv` in the data directory. [FEIS official release](https://zenodo.org/records/3554128) |
| Public EEGMMIDB v1.0.0 | Set `RUN_PHYSIONET = True` and `DOWNLOAD_PUBLIC = True` for S001–S007. For a local copy, use `PHYS_ROOT` with files `Snnn/SnnnR04.edf`, `Snnn/SnnnR08.edf` and `Snnn/SnnnR12.edf` per participant. [PhysioNet official release](https://physionet.org/content/eegmmidb/1.0.0/) |
| GNITS schema sample | Upload `recording.json` and `eeg.csv` into the same directory. Set `RUN_SAMPLE_SCHEMA = True` and `SAMPLE_MANIFEST = Path("/content/recording.json")` if uploaded directly to Colab. This two-opportunity example validates the format. |
| GNITS recordings | Set `RUN_GNITS = True`, `GNITS_ROOT` and, if necessary, channel groups. Save one manifest and EEG CSV per participant/session, e.g. `GNITS_ROOT/P01/1/recording.json`. Use both sessions per volunteer, six cue labels and separate rest, right and other motor annotations. See the notebook for sample-grid, protocol and exposure requirements. The replay log is saved to `GNITS_REPORT_JSON`. |
| BrainFlow virtual board | Run `%pip install "brainflow>=5.13,<6"` in a setup cell and set `RUN_VIRTUAL_BOARD = True`. Uses no physical board. |
| Real Cyton acquisition | Open the notebook in local Jupyter on the computer connected to the USB dongle. Install BrainFlow, configure `CYTON_PORT` and `CHANNEL_MAP`, then set `RUN_CYTON_CAPTURE = True`. The raw CSV preserves board timestamps, packet numbers and markers. The notebook explains cue callbacks and conversion to the replay schema. |
| Configurable audio | Set `RUN_AUDIO_DEMO = True` and `LANGUAGE` to `en`, `te` or `hi`. Use `stub` or `text` without audio dependencies. For browsers, run `!apt-get -qq update && apt-get -qq install espeak-ng` in Colab and set `AUDIO_BACKEND = "wav"`. For local speakers, install eSpeak NG and use `"espeak"`. Use the notebook’s language-to-voice map to substitute voices. |
| Optional wording draft | Accept the Gemma terms on Hugging Face. Run `%pip install "transformers>=4.51,<5" "huggingface_hub>=0.30,<2" "accelerate>=1,<2" sentencepiece` and `from huggingface_hub import login; login()` in a private cell. Set `RUN_LLM_DRAFT = True`. Defaults to `google/gemma-3-4b-it` with a planning budget of 10 GB cache and a 16 GB GPU or 24 GB CPU RAM. After checking the meaning, add approved phrasing to `REVIEWED_WORDING`. [Gemma model and terms](https://huggingface.co/google/gemma-3-4b-it) |

For local Jupyter, create a Python 3.11 or 3.12 virtual environment and use its kernel. Install `jupyter numpy scipy pandas scikit-learn mne` and install a PyTorch build for the runtime. For CPU, run `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. The notebook's setup cell also installs missing core modules when enabled.
