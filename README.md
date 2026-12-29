# pneumonia-xray-classifier

> **For learning only. This is not a medical device and must not be used for
> diagnosis or any decision about a patient.**

## Question

How small can a model be and still separate normal from pneumonia chest X-rays,
and does it know when it is unsure? This matters for clinics with basic
computers and no specialist on site.

## Status

- [x] Stage 1: project setup and data exploration
- [ ] Stage 2: logistic regression baseline
- [ ] Later: small CNN, evaluation, uncertainty, efficiency, error analysis

No model has been trained yet, so there are no performance results.

## Dataset

[PneumoniaMNIST](https://medmnist.com/), from MedMNIST v2: 5,856 pediatric chest
X-rays, center-cropped and resized to 28 x 28 grayscale pixels. This project
uses the official train, validation and test splits.

| Split | Normal | Pneumonia | Total | Pneumonia share |
|---|---:|---:|---:|---:|
| train | 1,214 | 3,494 | 4,708 | 74.2% |
| val | 135 | 389 | 524 | 74.2% |
| test | 234 | 390 | 624 | 62.5% |

![Class balance](results/class_balance.png)
![Sample images](results/sample_images.png)

What exploration showed:

- Pneumonia is the majority class, so accuracy alone would be misleading.
  Always answering "pneumonia" already scores 74.2% on validation.
- The test split has a different class balance from train and validation.
- 8 validation images are exact copies of training images. No test image is an
  exact copy of a training or validation image.

Until the final evaluation, the test split is used only to count labels and
check for duplicates.

## Limitations so far

- The images are of children, so nothing here can be assumed to hold for adults.
- At 28 x 28 pixels, much of the detail in the original X-rays is gone.
- The files contain no patient IDs, so we cannot check whether one patient
  appears in more than one split.

## How to run

Tested with Python 3.13 on Linux.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.explore            # downloads about 4 MB, writes to results/
pytest
```

On Linux without a GPU, install the much smaller CPU version of PyTorch before
`requirements.txt`:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Use of AI assistance

I built this project with an AI coding assistant. I chose the question, the
requirements and the stages. The assistant wrote all of the stage 1 code, tests
and README.

## Licence and credit

- **Code:** MIT, see [LICENSE](LICENSE).
- **Dataset:** PneumoniaMNIST is licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and was downloaded
  from [Zenodo](https://doi.org/10.5281/zenodo.10519652). It is not stored in
  this repository. The sample image plot shows unmodified dataset images,
  enlarged for display.

Please cite the dataset and its source:

- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B.
  "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical
  image classification." *Scientific Data* 10, 41 (2023).
- Yang, J., Shi, R., Ni, B. "MedMNIST Classification Decathlon: A Lightweight
  AutoML Benchmark for Medical Image Analysis." *IEEE ISBI*, 191-195 (2021).
- Kermany, D. S., et al. "Identifying Medical Diagnoses and Treatable Diseases
  by Image-Based Deep Learning." *Cell* 172(5), 1122-1131 (2018).
