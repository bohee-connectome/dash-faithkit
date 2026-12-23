# Model Adaptation Configurations

This reference documents the downstream adaptation hyperparameters, input formats, and evaluation settings used across the four open EEG foundation models (**CBraMod**, **DIVER**, **REVE**, and **EEGPT**) and the supplementary non-pretrained baseline (**EEGNet**) in Lee and Cha (2026), *"High accuracy does not imply reliance on neural signals in brain foundation models"*.

## 1. Shared Protocol Rules Across All Models

1. **Subject-exclusive splits:** All models share identical subject-exclusive splits per cohort (fixed benchmark test splits on PhysioNet-MI, ADFTD, FACED, and ISRUC-Sleep; fixed recording-level test split on CAUEEG; deterministic stratified 4-fold subject cross-validation on Mumtaz2016 and 6-fold subject cross-validation on MentalArithmetic).
2. **Random seeds:** Every adapted model is trained independently across five random seeds (`41, 42, 43, 44, 45`) under two adaptation regimes, full fine-tuning (`Full FT`) and linear probing (`LP`, frozen pretrained encoder with trainable downstream classification head).
3. **Checkpoint selection:** Checkpoints are selected strictly on validation data using each repository's official validation metric (never on held-out test subjects).
4. **Deterministic counterfactual evaluation:** All DASH baseline, deletion, and replacement forward passes are evaluated in 32-bit floating point (`float32`) with dropout disabled (`eval()` mode, residual dropout probabilities set to `0.0`), applying waveform perturbations prior to model-specific scalar input normalization.

---

## 2. Per-Model Downstream Hyperparameters

### 2.1 CBraMod (`wjq-learning/CBraMod`, commit `b9e9610`, MIT License)

- **Sampling rate and scaling:** `200 Hz`, input divided by `100` (`uV / 100`).
- **Segment shapes:** `(C, T_sec, 200)` per segment, except ISRUC-Sleep which takes contiguous 20-epoch sequences `(20, 6, 6000)` and outputs per-epoch predictions (trained with layer-wise activation checkpointing during Full FT to preserve batch size 64 in `float32`).
- **Classification head:** Repository `all_patch_reps` three-layer MLP with ELU and dropout `0.1` on PhysioNet-MI, ADFTD, CAUEEG, FACED, Mumtaz2016, and MentalArithmetic; official 1-layer sequence Transformer head (`d_model=512`, `nhead=4`, `dim_feedforward=2048`) on ISRUC-Sleep.
- **Optimizer and schedule:** `AdamW`, weight decay `5e-2`, gradient norm clip `1.0`, `CosineAnnealingLR` (`T_max = 50 * steps_per_epoch`, `eta_min = 1e-6`), `50` epochs without early stopping, `float32` precision.
- **Learning rates:**
  - `Full FT`: backbone `1e-4`, classification head `5e-4` (`multi_lr` factor `5`).
  - `LP`: frozen backbone, trainable head `5e-4`.
- **Batch size and loss:** Batch size `64`; cross-entropy with label smoothing `0.1` on multiclass tasks (selecting best validation Cohen's kappa) and binary cross-entropy with logits on binary tasks (Mumtaz2016, MentalArithmetic; selecting best validation AUROC).

### 2.2 DIVER (`DIVER-1`, intracranially pretrained 12-layer / 512-dim backbone)

- **Sampling rate and scaling:** `500 Hz`; training inputs scaled by `uV / 100` (with cached `uV / 100` encoder features in `LP`).
- **Classification head:** `flatten_linear` on ADFTD and CAUEEG; 3-layer MLP (`T_sec * 200 -> 200 -> n_classes`, ELU, dropout `0.1`) on PhysioNet-MI, FACED, Mumtaz2016, MentalArithmetic, and ISRUC-Sleep.
- **Optimizer and schedule:** `AdamW` (single learning rate across trainable parameters), `CosineAnnealingLR` (`eta_min = lr * 1e-2`), `50` epochs, gradient norm clip `1.0`, dropout `0.1`, label smoothing `0.1`.
- **Task-specific learning rate, weight decay, and batch size:**
  - ADFTD, PhysioNet-MI, FACED, Mumtaz2016, MentalArithmetic, ISRUC-Sleep (`Full FT` and `LP`): `lr = 2e-4`, `weight_decay = 0.3`, `batch_size = 64` (`bf16` mixed precision for `Full FT`, `float32` for `LP`).
  - CAUEEG `Full FT`: `lr = 1e-5`, `weight_decay = 1e-4`, `batch_size = 32` (`bf16` mixed precision, early-stop patience `20`).
  - CAUEEG `LP`: `lr = 2e-4`, `weight_decay = 0.3`, `batch_size = 64` (`float32`, early-stop patience `20`).
- **Checkpoint selection:** Highest validation F1 on multiclass tasks and highest validation AUROC on binary tasks. (Main-audit PhysioNet-MI `Full FT` used shared 5-seed checkpoints evaluated at `500 Hz`; the supplementary PhysioNet-MI ICA retraining check trained fresh 5-seed `Full FT` models from pretrained weights under the same `lr = 2e-4`, `weight_decay = 0.3`, `batch_size = 64`, `50`-epoch recipe.)

### 2.3 REVE (`elouayas/reve_eeg`, commit `06a7059`, MIT code / REVE Responsible Use License v1.0 weights)

- **Sampling rate and patching:** `200 Hz`, 3D sensor coordinate positional encoding, 200-sample patches with 20-sample overlap.
- **Optimizer and precision:** `StableAdamW` (`betas = (0.92, 0.999)`, `eps = 1e-9`, `weight_decay = 1e-2`), gradient clip `2.0`, `fp16` autocast (following the official `dt.py` entry point without gradient scaling), selecting best validation balanced accuracy per stage. `Full FT` follows REVE's official two-stage `LP -> FT` schedule initialized from the final `LP` weights.
- **Dataset-specific official YAML configurations:**

| Cohort | Source Config | Input Scale Divisor | Head Pooling | Batch Size | LP Schedule (`epochs / patience / warmup / lr`) | FT Stage Schedule (`epochs / patience / warmup / lr`) | Mixup |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| PhysioNet-MI | `physio.yaml` | `100` | `no` (flatten) | `32` | `20 / 5 / 5 / 1e-4` | `5 / 11 / 0 / 1e-4` | No |
| ADFTD, CAUEEG, Mumtaz2016 | `mumtaz.yaml` | `100` | `last` (attention pool) | `16` | `50 / 15 / 3 / 5e-3` | `200 / 15 / 5 / 1e-4` | Yes |
| FACED | `faced.yaml` | `1000` | `no` (flatten) | `64` | `20 / 10 / 3 / 5e-3` | `200 / 10 / 5 / 1e-4` | Yes |
| MentalArithmetic | `stress.yaml` | `1000` | `last` (attention pool) | `16` | `20 / 5 / 3 / 5e-3` | `200 / 6 / 5 / 5e-5` | Yes |
| ISRUC-Sleep | `isruc.yaml` | `10` | `last` (attention pool) | `32` | `20 / 2 / 3 / 1e-4` | `50 / 2 / 5 / 1e-4` | Yes |

*(Note: Under REVE's unscaled `fp16` configuration, CAUEEG `Full FT` diverged across seeds and was excluded; one ADFTD `Full FT` seed diverged and the four converged seeds were retained.)*

### 2.4 EEGPT (`BINE022/EEGPT`, commit `ea7282f`, Apache-2.0 License)

- **Sampling rate, windowing, and scaling:** `256 Hz`, `uV / 100`. Segments of 5 to 10 s are partitioned into non-overlapping `4 s` (`1,024`-sample) windows (dropping trailing remainders shorter than `4 s`); `30 s` ISRUC-Sleep epochs enter intact (`7,680` samples). Named 10-20 / 10-10 scalp electrodes map directly to EEGPT's 62-channel vocabulary (`T3/T4/T5/T6` aliased to `T7/T8/P7/P8`; non-scalp ear/mastoid channels `A1`, `A2`, `A2-A1` omitted). Excluded on PhysioNet-MI because `eegmmidb` belongs to EEGPT's pretraining corpus.
- **Linear Probing (`LP`):**
  - Standard cohorts (ADFTD, CAUEEG, FACED, Mumtaz2016, MentalArithmetic): official `BCIC2A` linear-probe head (`Dropout(0.5)` + per-patch `LinearWithConstraint(2048 -> 16, max_norm=1.0)` + flatten + `LinearWithConstraint(16 * N_patches -> n_classes, max_norm=0.25)`), `AdamW` (`weight_decay = 0.01`), `OneCycleLR` (`max_lr = 4e-4`, `pct_start = 0.2`), `batch_size = 64`, `100` epochs, `float32`.
  - ISRUC-Sleep: official `Sleep-EDFx` frozen-encoder head (linear projection `2048 -> 64`, `Dropout(0.5)`, 4-layer `TransformerDecoder` with class token, linear classifier `64 -> 5`, omitting `chan_conv` so all 6 named derivations enter directly), `AdamW` (`weight_decay = 0.01`), `OneCycleLR` (`max_lr = 4e-4`, `pct_start = 0.2`), `batch_size = 32`, `40` epochs.
- **Full Fine-Tuning (`Full FT`):**
  - Transferred official `TUAB` fine-tuning recipe: spatial `chan_conv` + `Dropout(0.5)` + `LinearWithConstraint`, `AdamW` (`lr = 5e-4`, 5-epoch linear warmup followed by cosine decay to `1e-6`, `weight_decay = 0.05`), effective `batch_size = 200` (`100 x 2` gradient accumulation, or `25 x 8` on 30 s ISRUC-Sleep epochs to fit single-GPU memory), `50` epochs, label smoothing `0.1`, `fp16` mixed precision with `GradScaler`.
- **Checkpoint selection:** Highest validation macro-AUROC evaluated in `float32`.

### 2.5 Supplementary Non-Pretrained Comparator (`EEGNet`, PhysioNet-MI ICA Retraining Check Only)

- **Scope:** Used exclusively in the supplementary PhysioNet-MI ocular-ICA retraining experiment (Supplementary Fig. 1 and Supplementary Table 3) to test whether frontal low-frequency shortcut learning requires foundation-model pretraining.
- **Architecture and input:** Compact depthwise-separable convolutional network (`F1 = 8`, `D = 2`, `F2 = 16`, temporal kernel `64` samples at `200 Hz`, `64` scalp channels x `800` samples per `4 s` trial, scaled `uV / 100`).
- **Training:** Trained from random initialization across seeds `41` to `45` per condition (`Original`, `Removed`, `Cross-run`) using `AdamW` (`lr = 1e-3`, `weight_decay = 1e-2`, `CosineAnnealingLR`, `50` epochs, `batch_size = 64`), selecting the checkpoint with highest validation macro-F1 / balanced accuracy on the fixed validation split.
