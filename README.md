# A Comparative Analysis of Fruit Ripeness Detection Using Deep Learning Models

**From classical CNNs to vision transformers.** This repo benchmarks eleven deep learning architectures on a joint fruit-and-ripeness task: 5 fruits × 3 ripeness states = **15 classes**.

> 📄 Paper accepted at **IC3AI-2026**, the International Conference on Computing, Communication, and Artificial Intelligence, Dr B R Ambedkar NIT Jalandhar (Paper ID 1242), to appear. The code and result files are here. The paper will be linked once it is published.

## Task and dataset

| | |
|---|---|
| Fruits | Banana, Orange, Green Apple, Red Apple, Strawberry |
| Ripeness states | Ripe, Unripe, Rotten |
| Images | 38,182 (31,347 in the training folder, 6,835 in the test folder) |
| Imbalance | Up to about 142:1 (banana is about 86% of the images) |

## Models compared

| Family | Models |
|---|---|
| Classical CNNs | AlexNet, GoogLeNet, RCCNet, ResNet-50, VGG16 |
| Efficient models | MobileNetV3, EfficientNet*, EfficientViT |
| Vision transformers | ViT, Swin Transformer, MaxViT |

Every model is trained with **no data augmentation (NDA)** and **with data augmentation (DA)**. The classical CNNs are also trained per fruit (the "split" setting).

\* In `src/modern_models/train_modern_models.py` this model is listed as "EfficientNetV2" but loaded as timm `efficientnet_b0`.

## Results: merged 15-class task (test accuracy, %)

| Model | NDA | DA |
|---|---|---|
| AlexNet | 66.16 | 65.88 |
| GoogLeNet | 76.44 | 72.68 |
| RCCNet | 76.85 | 69.23 |
| ResNet-50 | 73.62 | 73.50 |
| VGG16 | 72.13 | 83.10 |
| MobileNetV3 | 95.41 | 96.11 |
| EfficientNet* | 95.60 | 96.01 |
| EfficientViT | 95.49 | 96.19 |
| **ViT** | 95.12 | **96.60** |
| Swin Transformer | 95.82 | 96.43 |
| MaxViT | 95.57 | 96.35 |

**Key findings**
- All six modern models exceed 95%, and ViT + augmentation is the best at 96.60%. The classical CNNs reach 65.9–83.1% and over-fit the dominant banana classes.
- Augmentation helps every modern model but lowers the accuracy of four of the five classical CNNs.
- MobileNetV3 trains about **4.7× faster than ViT** (3,241 s vs 15,341 s with DA) for 0.49 points less accuracy, which makes it the most practical choice.

Full metrics (macro precision, recall, F1, train–test gap, training time) are in `results/merged_modern_models/Master_Research_Summary.csv` and the per-run `Final_Metrics` files.

## Experimental settings as run

Two sets of training scripts were used:

| | Classical CNNs (`src/classical_cnns/`) | Modern models (`src/modern_models/`) |
|---|---|---|
| Framework | TensorFlow / Keras | PyTorch + timm |
| Epochs | Up to 30, with early stopping | 25 |
| Input size | Varies by script (32 to 224 px; see each script) | 224 × 224 |
| Test images | The dataset's test folder (6,835) | Seeded 80/20 split of the training folder (6,270), also used for validation during training |

Because of the different test sets, the comparison between the two groups is indicative rather than exact.

## Repository layout

```
src/classical_cnns/       AlexNet, GoogLeNet, RCCNet, ResNet-50, VGG16 (DA and NDA), merged 15-class task
src/modern_models/        MobileNetV3, EfficientNet, EfficientViT, ViT, Swin, MaxViT (DA and NDA)
results/merged_classical_cnns/   metrics, classification reports, confusion matrices, training curves
results/merged_modern_models/    metrics, confusion matrices, epoch histories, master summary
results/split_per_fruit/         per-fruit (3-class) results of the classical CNNs
```

The trained weights (about 9 GB) and the dataset are not included. The scripts expect the dataset as one folder per class; update the dataset path at the top of each script.

## Authors

Syed Abbas Hussain, P. Sreeja, Kancharagunta Kishan Babu, Nagarare Shreya, Rachakonda Rahul, Mudavath Nithin Nayak

Department of CSE (AIML & IoT), R&AI, VNR Vignana Jyothi Institute of Engineering and Technology, Hyderabad · BVRIT Hyderabad College of Engineering for Women
