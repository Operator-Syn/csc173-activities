# CSC173 Activity

Group activity notebooks for CSC173.

## Contents

- `CSC173_FineTuning_CNN.ipynb` — fine-tuning a pretrained CNN (MobileNetV2) on the
  TensorFlow Flowers dataset: feature extraction, partial unfreezing, and a
  class-wide accuracy challenge.

## Running

The notebook is written for Google Colab with a GPU runtime
(`Runtime -> Change runtime type -> T4 GPU`). It downloads the dataset on first
run (~220 MB) and caches it under `flower_photos/`, which is git-ignored.

To run locally you need Python 3 with `tensorflow`, `numpy`, and `matplotlib`.
