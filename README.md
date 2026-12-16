<p align="center"><img src="docs/banner.svg" alt="Retinopathy grading: EfficientNetV2 with an ordinal head" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="timm" src="https://img.shields.io/badge/timm-EfficientNetV2--S-0B1220?style=flat-square">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-Tesla%20T4-20BEFF?style=flat-square&logo=kaggle&logoColor=white">
  <img alt="Course project" src="https://img.shields.io/badge/type-course%20project-A78BFA?style=flat-square">
</p>

Grades retinal fundus photos into the five diabetic retinopathy severity levels (0 to 4) from the APTOS 2019 Blindness Detection data. One notebook, `91-working.ipynb`, written for a deep learning course and run on Kaggle.

The grades are ordered, so the model predicts ordinal thresholds instead of picking one of five unrelated classes. A grade 4 mistaken for a 3 should cost less than a 4 mistaken for a 0, and the loss and the metric (quadratic weighted kappa) both reflect that.

| Best epoch (13) | After threshold tuning | Validation accuracy | Validation QWK |
| :---: | :---: | :---: | :---: |
| **0.9135** QWK | **0.9204** QWK | **0.7708** | **0.9124** |

These are validation-fold scores from one run, as printed in the notebook. They are not a leaderboard result.

<p align="center"><img src="docs/training-curves.png" alt="Training and validation loss, and validation QWK per epoch" width="100%"></p>

## How it works

```mermaid
flowchart LR
    A[Fundus PNG] --> B[Crop black border]
    B --> C[Ben Graham<br/>colour normalisation]
    C --> D[384x384, cached]
    D --> E[Augment +<br/>balanced sampler]
    E --> F[EfficientNetV2-S<br/>timm backbone]
    F --> G[CORAL head<br/>K-1 ordinal logits]
    G --> H[Tuned thresholds]
    H --> I[Grade 0-4]
```

<table>
<tr>
<td width="50%" valign="top">

**Ordinal head.** CORAL predicts K-1 binary "is the grade above k" outputs. The predicted grade is how many are above 0.5. The loss is weighted by inverse class frequency to offset the label imbalance.

</td>
<td width="50%" valign="top">

**Thresholds tuned afterwards.** The model outputs a continuous score. Cut points between grades are re-fitted on the validation fold, which lifted QWK from 0.9135 to 0.9204.

<img src="docs/threshold-tuning.png" alt="Validation scores against the optimised thresholds" width="100%">

</td>
</tr>
</table>

<details>
<summary>Training and inference details</summary>

<br>

- `tf_efficientnetv2_s` from `timm`, input 384x384, effective batch size 32 (8 with 4 accumulation steps), learning rate 3e-4 with OneCycleLR, 20 epochs maximum and early stopping on QWK (patience 5).
- Mixed-precision training, albumentations augmentations, a class-balanced sampler, and stratified k-fold splits.
- All 5,590 images are preprocessed once and cached, so epochs do not re-decode PNGs.
- Test-time augmentation for the final predictions.
- Grad-CAM is implemented in the notebook, with one example per severity class. The retinal images stay in the notebook output and are not copied here, because they come from a competition dataset.

</details>

## Run it

The notebook expects the competition data under `/kaggle/input` and writes `best_model.pth` and `thresholds.json` to `/kaggle/working`. The images are not in this repository.

1. Get the data from the [APTOS 2019 competition](https://www.kaggle.com/c/aptos2019-blindness-detection).
2. Change the paths in the `CFG` class if you are not on Kaggle.
3. Install `torch`, `timm`, `albumentations`, `opencv-python`, `scikit-learn`, `pandas` and `tqdm`, and use a CUDA GPU.

## References

- Cao, Mirjalili, Raschka. Rank consistent ordinal regression for neural networks with application to age estimation. Pattern Recognition Letters, 2020. (CORAL)
- Tan, Le. EfficientNetV2: Smaller models and faster training. ICML 2021.
- Ben Graham's preprocessing from the Kaggle Diabetic Retinopathy Detection competition (2015).
- Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.
