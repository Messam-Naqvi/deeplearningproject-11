# APTOS 2019 diabetic retinopathy grading

Course project (deep learning). A single Kaggle notebook, `91-working.ipynb`, that grades retinal fundus images into the five diabetic retinopathy severity levels (0 to 4) from the APTOS 2019 Blindness Detection data.

## Approach

Severity grades are ordered, so the notebook treats the task as ordinal regression instead of plain 5-way classification. The model is a `tf_efficientnetv2_s` backbone from `timm` with a custom head that predicts K-1 binary "is the grade above k" outputs (the CORAL formulation). The predicted grade is the number of outputs above 0.5. The loss is weighted by inverse class frequency to offset the imbalance in the training labels.

Preprocessing crops the black border around each fundus photo and applies Ben Graham's local-colour normalisation (a Gaussian-blur subtraction), then resizes to 384x384. All images are preprocessed once and cached, so training epochs do not decode PNGs again.

Other pieces in the notebook:

- stratified k-fold split, mixed-precision training, OneCycleLR schedule, early stopping on quadratic weighted kappa (QWK)
- albumentations augmentations and a class-balanced sampler
- decision thresholds tuned on the validation fold after training
- test-time augmentation for the final predictions
- Grad-CAM visualisations, one example per severity class

## Results recorded in the notebook

These are the numbers printed in the saved outputs, from a single run on a Kaggle Tesla T4. They are validation-fold scores, not a leaderboard result.

| Stage | Validation QWK |
| --- | --- |
| Best epoch (epoch 13) | 0.9135 |
| After threshold tuning | 0.9204 |

Final check with the tuned thresholds: accuracy 0.7708, QWK 0.9124.

## Running it

The notebook was written for Kaggle and expects the competition data under `/kaggle/input` and writes `best_model.pth` and `thresholds.json` to `/kaggle/working`. The images are not in this repository. To run it elsewhere, download the data from the [APTOS 2019 competition](https://www.kaggle.com/c/aptos2019-blindness-detection) and change the paths in the `CFG` class. It needs PyTorch, `timm`, `albumentations`, OpenCV, scikit-learn, pandas and tqdm, and a CUDA GPU in practice.

## References

- Cao, Mirjalili, Raschka. Rank consistent ordinal regression for neural networks with application to age estimation. Pattern Recognition Letters, 2020. (CORAL)
- Tan, Le. EfficientNetV2: Smaller models and faster training. ICML 2021.
- Ben Graham's preprocessing from the Kaggle Diabetic Retinopathy Detection competition (2015).
- Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.
