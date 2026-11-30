# Multi-task reservoir computing with a simulated VO₂ neuristor array

> **The current, maintained version of this work is here:**
> **https://github.com/mandanarst19/vo2-neuristor-multitask-rc**
>
> It holds the code, data and figures of the journal manuscript, including the later results on noise, memory and temporal tasks. This repository is an earlier snapshot (November 2026) and is no longer updated.

## About the work

A 28 × 28 array of thermally coupled VO₂ neuristors is used as a fixed physical reservoir. One set of reservoir features is read out by separate linear readouts for three tasks on Colored MNIST: digit, color and parity. The device model is that of Zhang et al., *Nat. Commun.* **15**, 6986 (2024).

The main finding: thermal coupling between neighboring neuristors trades amplitude for spatial information. Without noise, removing the coupling raises color accuracy by about 15 percentage points and lowers digit and parity accuracy by 3–5 points.

## Contents of this snapshot

```
simulations/
  reconstructed/  R1–R6: rewritten scripts for runs whose notebooks were lost (each re-run and checked)
  standalone/     the original scripts for the other results
figures/          make_fig*.py + iop_style.py: regenerate the figures from data/
data/             paper1_data.json (every reported number, with its source) + simulation outputs
```

## How to run

Each simulation script is a standalone Kaggle notebook cell (Python 3; numpy, torch, torchvision; scikit-learn for the logistic scripts; NVIDIA T4 GPU). Each script starts with `SMOKE = True`, a short test run. Set `SMOKE = False` for the full run.

The scripts import `model.py`, the device model of Zhang et al. It is not included here. Download it from the code repository given in the Code availability statement of their paper.

## Contact

Mandana Roosta — GitHub: [mandanarst19](https://github.com/mandanarst19)
