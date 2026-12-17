import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
DATASET_PATH = r"C:\Users\E028.6\Downloads\Merged Fruit Dataset"
# Updated to Phase 4 for a clean workspace
OUTPUT_BASE_DIR = r"C:\Users\E028.6\Downloads\Phase-4\Results"
NUM_EPOCHS = 25
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224

# Cutting-edge Architectures
MODELS_DICT = {
    "MobileNetV3": "mobilenetv3_large_100",
    "EfficientNetV2": "efficientnet_b0",
    "VisionTransformer": "vit_base_patch16_224",
    "SwinTransformer": "swin_tiny_patch4_window7_224",
    "MaxViT": "maxvit_tiny_rw_224",          # Multi-Axis Attention (Google)
    "EfficientViT": "efficientvit_b1"        # Linear Attention (MIT)
}

# ==========================================
# 2. TRANSFORMS & DATA PREPARATION
# ==========================================
def get_data_transforms(augment: bool = False):
    if augment:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

class CustomSubset(torch.utils.data.Dataset):
    def __init__(self, full_dataset, indices, transform=None):
        self.full_dataset = full_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path, target = self.full_dataset.samples[self.indices[idx]]
        img = self.full_dataset.loader(img_path)
        if self.transform:
            img = self.transform(img)
        return img, target

def analyze_and_prepare_datasets(dataset_path: str):
    print("\n--- DATASET INTELLIGENCE & SPLIT ANALYSIS ---")
    train_dir = os.path.join(dataset_path, "Train set") if os.path.exists(os.path.join(dataset_path, "Train set")) else dataset_path
    full_raw_dataset = datasets.ImageFolder(train_dir)
    class_names = full_raw_dataset.classes
    num_classes = len(class_names)
    total_samples = len(full_raw_dataset)
    
    print(f"Targeting Multiclass Classification: 5 Fruits | Ripe/Unripe/Rotten Profiles")
    print(f"Total Images Discovered: {total_samples} across {num_classes} distinct classes.")
    
    train_size = int(0.8 * total_samples)
    test_size = total_samples - train_size
    train_indices, test_indices = random_split(
        range(total_samples), [train_size, test_size], generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Applying 80/20 Train-Test Split:")
    print(f" -> Training Set: {train_size} images")
    print(f" -> Testing/Validation Set: {test_size} images")
    print("---------------------------------------------\n")
    
    return full_raw_dataset, train_indices, test_indices, class_names, num_classes

def build_model(model_name: str, num_classes: int):
    timm_identifier = MODELS_DICT[model_name]
    model = timm.create_model(timm_identifier, pretrained=True, num_classes=num_classes)
    return model

# ==========================================
# 3. TRAINING, EVALUATION & METRICS ENGINE
# ==========================================
def run_experiment(model_key: str, mode: str, dataloaders: dict, class_names: list, num_classes: int, exp_dir: str):
    os.makedirs(exp_dir, exist_ok=True)
    prefix = f"{model_key}_{mode}"
    
    model = build_model(model_key, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    print(f"=======================================================")
    print(f" Initializing {model_key} | Strategy: {mode} | Hardware: {DEVICE}")
    print(f"=======================================================")
    
    total_train_duration = 0.0
    total_test_duration = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        for phase in ['train', 'test']:
            phase_start = time.time()
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            phase_time = time.time() - phase_start
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = (running_corrects.double() / len(dataloaders[phase].dataset)).item()

            if phase == 'train':
                tr_loss, tr_acc = epoch_loss, epoch_acc
                total_train_duration += phase_time
            else:
                te_loss, te_acc = epoch_loss, epoch_acc
                total_test_duration += phase_time
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

        overfitting_gap = tr_acc - te_acc
        
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)

        print(f"Epoch [{epoch:02d}/{NUM_EPOCHS:02d}] | Train Acc: {tr_acc:.4f} | Test Acc: {te_acc:.4f} | Overfitting Gap: {overfitting_gap:+.4f}")

    # ==========================================
    # FAILSAFE: FORCE DIRECTORY CREATION AGAIN
    # (Prevents Windows/OneDrive from breaking the save process)
    # ==========================================
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    # Load best weights for final prediction metrics
    model.load_state_dict(best_model_wts)
    model.eval()
    all_preds, all_labels = [], []
    
    predict_start = time.time()
    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    prediction_duration = time.time() - predict_start

    # Comprehensive Metric Generation
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    
    final_train_acc = history["train_acc"][-1]
    final_test_acc = history["test_acc"][-1]
    final_overfitting_gap = final_train_acc - final_test_acc

    # Confusion Matrix Output
    cm = confusion_matrix(all_labels, all_preds)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(os.path.join(exp_dir, f"{prefix}_Confusion_Matrix.csv"))
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{prefix} Confusion Matrix")
    plt.ylabel("Actual Fruit Class")
    plt.xlabel("Predicted Fruit Class")
    plt.xticks(rotation=45, ha="right")
    plt.savefig(os.path.join(exp_dir, f"{prefix}_Confusion_Matrix.png"), bbox_inches='tight')
    plt.close()

    # Save Checkpoints and Histories
    torch.save(best_model_wts, os.path.join(exp_dir, f"{prefix}_Best_Weights.pt"))
    pd.DataFrame(history).to_csv(os.path.join(exp_dir, f"{prefix}_Epoch_History.csv"), index=False)

    return {
        "Model": model_key,
        "Mode": mode,
        "Epochs Completed": NUM_EPOCHS,
        "Training Accuracy": final_train_acc,
        "Test Accuracy": final_test_acc,
        "Overfitting (Train - Test)": final_overfitting_gap,
        "Training Loss": history["train_loss"][-1],
        "Test Loss": history["test_loss"][-1],
        "Macro Precision": macro_p,
        "Macro Recall": macro_r,
        "Macro F1": macro_f1,
        "Weighted Precision": weighted_p,
        "Weighted Recall": weighted_r,
        "Weighted F1": weighted_f1,
        "Training Duration (s)": round(total_train_duration, 2),
        "Testing Duration (s)": round(total_test_duration, 2),
        "Prediction Duration (s)": round(prediction_duration, 2)
    }

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def main():
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    full_dataset, train_idx, test_idx, class_names, num_classes = analyze_and_prepare_datasets(DATASET_PATH)

    summary_records = []
    
    for model_key in MODELS_DICT.keys():
        for mode, augment in [("NDA", False), ("DA", True)]:
            exp_dir = os.path.join(OUTPUT_BASE_DIR, f"{model_key}_{mode}")
            
            train_ds = CustomSubset(full_dataset, train_idx, transform=get_data_transforms(augment=augment))
            test_ds = CustomSubset(full_dataset, test_idx, transform=get_data_transforms(augment=False))

            dataloaders = {
                'train': DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
                'test': DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            }

            metrics = run_experiment(model_key, mode, dataloaders, class_names, num_classes, exp_dir)
            summary_records.append(metrics)

    # Master Consolidated CSV Failsafe
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    df_summary = pd.DataFrame(summary_records)
    summary_path = os.path.join(OUTPUT_BASE_DIR, "Master_Research_Summary.csv")
    df_summary.to_csv(summary_path, index=False)

    print("\n" + "="*60)
    print(f"PIPELINE COMPLETE. All advanced metrics and matrices saved to:")
    print(OUTPUT_BASE_DIR)
    print("="*60)

if __name__ == "__main__":
    main()