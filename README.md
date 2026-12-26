# Bearing Attention

Can a transformer trained on healthy vibration data warn of bearing failure earlier than a simple amplitude threshold?

[Interactive demo](https://bearing-attention.streamlit.app) · [Full study](REPORT.md) · [Results as CSV](results/femto/summary.csv) · [Reproduce the experiments](REPORT.md#running-it)

## What I found

At a strict false-alarm limit, a simple RMS threshold detected three times as many failures as my forecasting transformer. Relaxing the limit changed the comparison. Both methods caught all 16 failures, and the transformer produced fewer alarms that later cleared.

| Method | Detected at 1% | Detected at 5% | Median warning at 5% | Cleared alarms at 5% |
| --- | ---: | ---: | ---: | ---: |
| RMS threshold | 12/16 | 16/16 | 7.4 min | 36 |
| ECOD | 13/16 | 15/16 | 7.8 min | 54 |
| Patch transformer (128/16) | 4/16 | 16/16 | 5.8 min | 27 |
| Chronos-Bolt small, zero-shot | 5/16 | 16/16 | 8.0 min | 93 |

The percentages limit the share of healthy calibration time spent in alarm. A detection must persist until the end of the recording. Median warning time includes only detected failures.

![Detection rates and warning times for the FEMTO experiments](results/figures/femto_comparison.png)

## Why forecasting can miss a failure

A bearing can vibrate more strongly while remaining predictable. A model that forecasts that rise accurately produces a small error, even when an amplitude threshold has already triggered. On other bearings the vibration pattern changes abruptly, and the forecaster can warn earlier. The [per-bearing comparison](results/figures/femto_lead_per_bearing.png) shows both cases.

I tested the methods on FEMTO/PRONOSTIA with separate bearings for evaluation and threshold calibration. I also applied the FEMTO model to [NASA IMS without retraining](REPORT.md#transfer-to-ims). IMS contains only one failure in the selected test. The records have no label for the onset of wear, so warning times refer to the end of each recording.

## Explore the project

- [Experimental protocol](REPORT.md#how-i-evaluated-it) and [limitations](REPORT.md#limitations)
- [What I got wrong along the way](REPORT.md#things-i-got-wrong-on-the-way), including a source of look-ahead bias in batch scoring
- [Transformer](src/bearing_attention/model.py), [baselines](src/bearing_attention/baselines.py) and [evaluation tests](tests/test_evaluation.py)

## Run locally

Use Python 3.12 from the repository root. The demo reads precomputed features, so you can explore the results without downloading the vibration recordings.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
streamlit run app/streamlit_app.py
```

In Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Tests that depend on raw recordings skip when those data are absent. See the [full study](REPORT.md#data) for data sources, download instructions and references.
