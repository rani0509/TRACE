# TRACE
Code for TRACE, an intrusion detection system for zonal in-vehicle networks that transfers detection knowledge from CAN to Automotive Ethernet so that only a few labelled Ethernet attack windows are needed.

TRACE has two branches whose logits are fused by a learned gate:

```
s(x) = α(x) · z_can(x) + β(x) · z_eth(x) + b(x),     α, β ≥ 0
```

* **CAN branch**: MLP on 7 protocol-agnostic window features (identifier and timing statistics),
  pretrained on CAN traffic and frozen.
* **Ethernet branch**: MLP on 9 Ethernet-specific Layer-2 features, trained on the labelled budget
  (B attack + B benign windows).
* **Gate**: small MLP on all 16 features that outputs α, β and b per window.

## Repository layout

| Path | Content |
|---|---|
| `traceids/features.py` | Count-based windows (50 frames, stride 25) and all window features |
| `traceids/data_public.py` | Feature caches for the public CAN and Automotive Ethernet datasets |
| `traceids/data_testbed.py` | Feature caches for the hardware-testbed capture (tag-based labels) |
| `traceids/split.py` | Block-level train/validation/test split of the raw frame stream |
| `traceids/model.py` | TRACE and its ablation variants |
| `traceids/baselines.py` | AutoGuard, TOW-IDS and AERO baselines |
| `traceids/metrics.py` | Threshold selection and metrics |
| `traceids/experiment.py` | Seed loops shared by the experiment scripts |
| `prepare_public.py`, `prepare_testbed.py` | Build the feature caches |
| `run_ablation.py` | Structural ablation (Table 5) |
| `run_compare.py` | Comparison with the baselines (Tables 7–10) |
| `run_cost.py` | Inference cost (Table 11) |
| `make_tables.py` | Prints the result tables from the raw result files |
| `check_split.py` | Verifies that no frame is shared between train, validation and test |
| `paper_results/` | Raw result files behind the tables in the paper |

## Setup

Python 3.10, CPU only.

```bash
pip install -r requirements.txt
```

## Data

| Dataset | Used for | Files |
|---|---|---|
| HCRL Car-Hacking Dataset (gear spoofing) | CAN pretraining | `gear_dataset.csv` (first 200,000 frames) |
| TOW-IDS Automotive Ethernet Intrusion Dataset | Public evaluation | `Automotive_Ethernet_with_Attack_original_10_17_20_04_test.pcap`, `y_test.csv` |
| Hardware testbed capture | Testbed evaluation (Table 9) | session pcap with tagged frames, see below |

Both public datasets must be downloaded from their providers; they are not redistributed here.

**Testbed capture.** Every frame injected on the testbed ends with a 2-byte tag naming its class
(`0x0000` benign, `CD`, `CR`, `FI`, `PI`, `MF` for the five attacks; for AVTP frames the tag sits at
bytes 50–51 before the padding). `traceids/data_testbed.py` reads the tag for the label and strips it
before computing features.

## Reproducing the paper

```bash
# 1. Feature caches (once). Each prepare script reads the capture with scapy and takes a while.
python prepare_public.py --pcap <...>_10_17_20_04_test.pcap --labels y_test.csv --can gear_dataset.csv
python prepare_testbed.py --pcap <testbed session>.pcap
python check_split.py --dataset public            # optional: prints "OK" if the splits share no frame

# 2. Experiments (results/*.json, written after every seed)
python run_ablation.py --seeds 0 30                      # Table 5
python run_compare.py --dataset public  --seeds 0 30     # Tables 7, 8, 10
python run_compare.py --dataset testbed --seeds 0 30     # Table 9
python run_cost.py                                       # Table 11 (run on an idle machine)

# 3. Tables
python make_tables.py
```

Seeds can be split over several processes, e.g. `--seeds 0 10 --tag a`, `--seeds 10 20 --tag b`, ...;
`make_tables.py` merges all result files of an experiment. Training AutoGuard and TOW-IDS is the slow
part of `run_compare.py`.

Every run is seeded, but multithreaded CPU arithmetic in PyTorch is not bit-exact between runs, so
re-running a seed can change individual metric values. In our checks TRACE changed by less than 0.004 per
attack/budget cell, while single AutoGuard/TOW-IDS cells (trained on a handful of windows) occasionally moved
more; the mean F1 over all cells of a seed changed by less than 0.001.

To print the tables reported in the paper from the included raw results:

```bash
python make_tables.py --results paper_results
```

| Table | Script | Dataset |
|---|---|---|
| 5 Structural ablation | `run_ablation.py` | public |
| 7 P/R/F1 by label budget | `run_compare.py` | public |
| 8 Per-attack results at B = 4 | `run_compare.py` | public |
| 9 P/R/F1 by label budget | `run_compare.py` | testbed |
| 10 AUROC, FPR, FNR, TPR@1% FPR at B = 4 | `run_compare.py` | public |
| 11 Inference cost | `run_cost.py` | – |

## Experimental protocol

* **Windows.** Count-based windows of 50 frames with a stride of 25 frames. A window is an attack
  window if it contains at least one attack frame. Public benign windows come from the first
  155,000 frames of the capture; attack windows come from each attack segment ±3,000 frames.
* **Split.** The raw frame stream is cut into blocks of 1,000 frames *before* windowing. Blocks are
  assigned to train/validation/test in a 6:2:2 ratio per class (seeded), and a window spanning two
  differently assigned blocks is dropped, so no frame appears in two splits.
* **Label budget.** For each seed, attack and budget B ∈ {1, 2, 4, 8, 16, 32, 64}, B attack and B
  benign windows are drawn from the training blocks. The remaining benign training windows train the
  fusion gate and the AERO autoencoder (benign traffic is assumed to be plentiful).
* **Metrics.** The threshold maximises F1 on the validation split. Precision, recall, F1, AUROC, FPR
  and FNR are computed on a class-balanced test set; TPR@x% FPR uses the (1−x) quantile of the benign
  validation scores. Results are averaged over the five attacks and over seeds.
* **Baselines.** AutoGuard (Transformer on payload bigrams) and TOW-IDS (CNN on wavelet images of the
  payload) are trained on the same budget. AERO uses its multimodal window features (protocol
  transitions, payload bytes, timing statistics) scored by the reconstruction error of an autoencoder
  trained on benign windows only (`baselines.AE`). The inference cost in Table 11 is measured on the
  full AERO encoder (`baselines.AEROFull`); `run_cost.py` also prints the cost of the autoencoder.

## Features

Common features (CAN branch): `n_unique_ids`, `id_entropy`, `max_id_share`, `iat_mean`, `iat_std`,
`iat_min`, `msgs_per_sec`.

Ethernet features (Ethernet branch): `n_ethertypes`, `ethertype_entropy`, `nonbase_etype_ratio`,
`ptp_ratio`, `avtp_ratio`, `vlan_switch_ratio`, `src_mac_div`, `src_mac_ent`, `dst_mac_div`.

The caches store a superset of these features (9 common and 19 Ethernet features); the selected
columns are `COM_KEEP` and `ETHR` in `traceids/model.py`.
