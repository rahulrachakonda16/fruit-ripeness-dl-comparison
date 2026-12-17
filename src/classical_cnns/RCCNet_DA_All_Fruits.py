# ============================================================
# PHASE 2
# RCCNet - ALL 5 FRUITS
# DATA AUGMENTATION (DA)
#
# Fruits:
#   1. Banana
#   2. Orange
#   3. Green Apple
#   4. Red Apple
#   5. Strawberry
#
# Framework:
#   TensorFlow / Keras
#
# Dataset root:
#   C:\Users\E028.6\Downloads\Fruit
#
# Each fruit is trained SEPARATELY.
#
# Classes:
#   Ripe
#   Unripe
#   Rotten
#
# Each fruit gets its own:
#   - Training
#   - Validation
#   - Test
#   - Accuracy graph
#   - Loss graph
#   - Confusion matrix
#   - Epoch CSV
#   - Classification report
#   - Final metrics
#   - Best model
#   - Final model
#
# IMPORTANT:
#   Data augmentation is applied ONLY to training images.
#   Validation and Test images are NOT augmented.
# ============================================================

import os

# Disable oneDNN messages before TensorFlow import
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dense,
    Dropout,
    Flatten
)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. GLOBAL SETTINGS
# ============================================================

DATASET_ROOT = Path(
    r"C:\Users\E028.6\Downloads\Fruit"
)

# ALL FIVE FRUITS
FRUITS = [
    "Banana",
    "Orange",
    "Green Apple",
    "Red Apple",
    "Strawberry"
]

# EXACT ORDER OF RIPENESS CLASSES
CLASS_NAMES = [
    "Ripe",
    "Unripe",
    "Rotten"
]

NUM_CLASSES = 3

# RCCNet image size
IMG_WIDTH = 32
IMG_HEIGHT = 32

# Standard settings for ALL fruits
BATCH_SIZE = 64
EPOCHS = 30

# Used only if your dataset does not already contain
# Train/Test folders.
#
# 20% = Test
# 80% = Training
TEST_SIZE = 0.20

# 10% of the training portion is validation.
#
# Therefore, when a raw class-only dataset is used:
#   72% Training
#    8% Validation
#   20% Test
VALIDATION_FROM_TRAIN = 0.10

RANDOM_STATE = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 2. RESULT ROOT
# ============================================================

RESULTS_ROOT = (
    DATASET_ROOT.parent
    / "Fruit_Research_Results"
    / "Phase_2"
    / "RCCNet"
    / "DA"
)

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

random.seed(
    RANDOM_STATE
)

np.random.seed(
    RANDOM_STATE
)

tf.random.set_seed(
    RANDOM_STATE
)


# ============================================================
# 4. GPU CHECK
# ============================================================

print()
print("=" * 90)
print("TENSORFLOW / GPU CHECK")
print("=" * 90)

print(
    "TensorFlow version:",
    tf.__version__
)

GPUS = tf.config.list_physical_devices(
    "GPU"
)

if GPUS:

    print()
    print("GPU detected:")

    for gpu in GPUS:
        print(
            "   ",
            gpu
        )

    try:

        for gpu in GPUS:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

        print(
            "GPU memory growth: ENABLED"
        )

    except RuntimeError as error:

        print(
            "GPU configuration message:"
        )

        print(error)

else:

    print()
    print(
        "WARNING: GPU not detected."
    )

    print(
        "This run will use CPU."
    )

print("=" * 90)


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def get_image_files(folder):

    """
    Return all supported image files in a folder recursively.
    """

    if not folder.exists():

        return []

    return sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )


# ------------------------------------------------------------
# Dataset structure detection
# ------------------------------------------------------------

def detect_layout(fruit_dir):

    """
    Detect one of these structures:

    A)
    Fruit/
      Ripe/
        Train/
        Test/
      Unripe/
        Train/
        Test/
      Rotten/
        Train/
        Test/

    B)
    Fruit/
      Train/
        Ripe/
        Unripe/
        Rotten/
      Test/
        Ripe/
        Unripe/
        Rotten/

    C)
    Fruit/
      Ripe/
      Unripe/
      Rotten/

    For C, the script creates an 80:20 split.
    """

    # --------------------------------------------------------
    # A: class -> train/test
    # --------------------------------------------------------

    layout_a = True

    for class_name in CLASS_NAMES:

        train_dir = (
            fruit_dir
            / class_name
            / "Train"
        )

        test_dir = (
            fruit_dir
            / class_name
            / "Test"
        )

        if (
            not train_dir.exists()
            or not test_dir.exists()
        ):

            layout_a = False
            break

    if layout_a:

        return "CLASS_THEN_SPLIT"

    # --------------------------------------------------------
    # B: train/test -> class
    # --------------------------------------------------------

    train_root = (
        fruit_dir
        / "Train"
    )

    test_root = (
        fruit_dir
        / "Test"
    )

    layout_b = True

    for class_name in CLASS_NAMES:

        train_dir = (
            train_root
            / class_name
        )

        test_dir = (
            test_root
            / class_name
        )

        if (
            not train_dir.exists()
            or not test_dir.exists()
        ):

            layout_b = False
            break

    if layout_b:

        return "SPLIT_THEN_CLASS"

    # --------------------------------------------------------
    # C: class-only
    # --------------------------------------------------------

    layout_c = True

    for class_name in CLASS_NAMES:

        class_dir = (
            fruit_dir
            / class_name
        )

        if not class_dir.exists():

            layout_c = False
            break

        files = get_image_files(
            class_dir
        )

        if len(files) == 0:

            layout_c = False
            break

    if layout_c:

        return "CLASS_ONLY"

    return "UNKNOWN"


# ------------------------------------------------------------
# Collect class -> Train/Test
# ------------------------------------------------------------

def collect_class_then_split(
    fruit_dir
):

    train_paths = []
    train_labels = []

    test_paths = []
    test_labels = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        train_dir = (
            fruit_dir
            / class_name
            / "Train"
        )

        test_dir = (
            fruit_dir
            / class_name
            / "Test"
        )

        train_files = get_image_files(
            train_dir
        )

        test_files = get_image_files(
            test_dir
        )

        print(
            f"    {class_name:<10} "
            f"Train={len(train_files):<6} "
            f"Test={len(test_files):<6}"
        )

        for path in train_files:

            train_paths.append(
                str(path)
            )

            train_labels.append(
                class_index
            )

        for path in test_files:

            test_paths.append(
                str(path)
            )

            test_labels.append(
                class_index
            )

    return (
        np.array(train_paths),
        np.array(
            train_labels,
            dtype=np.int64
        ),
        np.array(test_paths),
        np.array(
            test_labels,
            dtype=np.int64
        )
    )


# ------------------------------------------------------------
# Collect Train/Test -> class
# ------------------------------------------------------------

def collect_split_then_class(
    fruit_dir
):

    train_paths = []
    train_labels = []

    test_paths = []
    test_labels = []

    train_root = (
        fruit_dir
        / "Train"
    )

    test_root = (
        fruit_dir
        / "Test"
    )

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        train_dir = (
            train_root
            / class_name
        )

        test_dir = (
            test_root
            / class_name
        )

        train_files = get_image_files(
            train_dir
        )

        test_files = get_image_files(
            test_dir
        )

        print(
            f"    {class_name:<10} "
            f"Train={len(train_files):<6} "
            f"Test={len(test_files):<6}"
        )

        for path in train_files:

            train_paths.append(
                str(path)
            )

            train_labels.append(
                class_index
            )

        for path in test_files:

            test_paths.append(
                str(path)
            )

            test_labels.append(
                class_index
            )

    return (
        np.array(train_paths),
        np.array(
            train_labels,
            dtype=np.int64
        ),
        np.array(test_paths),
        np.array(
            test_labels,
            dtype=np.int64
        )
    )


# ------------------------------------------------------------
# Class-only dataset -> 80:20
# ------------------------------------------------------------

def collect_class_only(
    fruit_dir
):

    all_paths = []
    all_labels = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        class_dir = (
            fruit_dir
            / class_name
        )

        files = get_image_files(
            class_dir
        )

        print(
            f"    {class_name:<10} "
            f"Total={len(files)}"
        )

        for path in files:

            all_paths.append(
                str(path)
            )

            all_labels.append(
                class_index
            )

    all_paths = np.array(
        all_paths
    )

    all_labels = np.array(
        all_labels,
        dtype=np.int64
    )

    train_paths, test_paths, \
        train_labels, test_labels = (
            train_test_split(

                all_paths,

                all_labels,

                test_size=TEST_SIZE,

                random_state=RANDOM_STATE,

                stratify=all_labels
            )
        )

    return (
        train_paths,
        train_labels,
        test_paths,
        test_labels
    )


# ------------------------------------------------------------
# Load actual image arrays
# ------------------------------------------------------------

def load_images(
    paths,
    labels
):

    images = []
    valid_labels = []

    for index, path in enumerate(
        paths
    ):

        image = cv2.imread(
            path
        )

        if image is None:

            print(
                "WARNING: Could not read:",
                path
            )

            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (
                IMG_WIDTH,
                IMG_HEIGHT
            )
        )

        image = image.astype(
            np.float32
        )

        images.append(
            image
        )

        valid_labels.append(
            labels[index]
        )

    X = np.array(
        images,
        dtype=np.float32
    )

    y = np.array(
        valid_labels,
        dtype=np.int64
    )

    return X, y


# ============================================================
# 6. RCCNET DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(

    [

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.08
        ),

        layers.RandomZoom(
            0.10
        ),

        layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05
        ),

        layers.RandomContrast(
            0.10
        )

    ],

    name="RCCNet_Data_Augmentation"
)


# ============================================================
# 7. RCCNET MODEL
# ============================================================

def build_rccnet():

    inputs = Input(
        shape=(
            IMG_HEIGHT,
            IMG_WIDTH,
            3
        ),
        name="RCCNet_Input"
    )

    # --------------------------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------------------------

    x = data_augmentation(
        inputs
    )

    # --------------------------------------------------------
    # BLOCK 1
    # --------------------------------------------------------

    x = Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu",
        name="block1_conv1"
    )(x)

    x = BatchNormalization(
        name="block1_bn1"
    )(x)

    x = Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu",
        name="block1_conv2"
    )(x)

    x = BatchNormalization(
        name="block1_bn2"
    )(x)

    x = MaxPooling2D(
        (2, 2),
        name="block1_pool"
    )(x)

    # --------------------------------------------------------
    # BLOCK 2
    # --------------------------------------------------------

    x = Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        name="block2_conv1"
    )(x)

    x = BatchNormalization(
        name="block2_bn1"
    )(x)

    x = Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        name="block2_conv2"
    )(x)

    x = BatchNormalization(
        name="block2_bn2"
    )(x)

    x = MaxPooling2D(
        (2, 2),
        name="block2_pool"
    )(x)

    # --------------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------------

    x = Flatten(
        name="flatten"
    )(x)

    x = Dense(
        256,
        activation="relu",
        name="dense1"
    )(x)

    x = BatchNormalization(
        name="dense_bn"
    )(x)

    x = Dropout(
        0.5,
        name="dropout"
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="RCCNet_DA"
    )

    return model


# ============================================================
# 8. RUN ONE FRUIT
# ============================================================

def run_one_fruit(
    fruit_name
):

    start_time = time.time()

    fruit_dir = (
        DATASET_ROOT
        / fruit_name
    )

    fruit_results = (
        RESULTS_ROOT
        / fruit_name
    )

    fruit_results.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # FRUIT HEADER
    # --------------------------------------------------------

    print()
    print()
    print("#" * 90)
    print(
        f"# STARTING FRUIT: {fruit_name.upper()}"
    )
    print("#" * 90)

    print()
    print(
        f"Fruit dataset: {fruit_dir}"
    )

    print(
        f"Fruit results: {fruit_results}"
    )

    # --------------------------------------------------------
    # Check fruit folder
    # --------------------------------------------------------

    if not fruit_dir.exists():

        print()
        print(
            f"ERROR: {fruit_name} folder does not exist."
        )

        print(
            f"Expected: {fruit_dir}"
        )

        print(
            "Skipping this fruit."
        )

        return {
            "fruit": fruit_name,
            "status": "MISSING"
        }

    # --------------------------------------------------------
    # Detect dataset layout
    # --------------------------------------------------------

    layout = detect_layout(
        fruit_dir
    )

    print()
    print(
        "Detected dataset layout:",
        layout
    )

    if layout == "UNKNOWN":

        print(
            f"ERROR: Could not detect dataset "
            f"structure for {fruit_name}."
        )

        print(
            "Skipping this fruit."
        )

        return {
            "fruit": fruit_name,
            "status": "INVALID_STRUCTURE"
        }

    # --------------------------------------------------------
    # Collect Train/Test
    # --------------------------------------------------------

    print()
    print(
        "Dataset counts:"
    )

    if layout == "CLASS_THEN_SPLIT":

        original_train_paths, \
            original_train_labels, \
            test_paths, \
            test_labels = (
                collect_class_then_split(
                    fruit_dir
                )
            )

    elif layout == "SPLIT_THEN_CLASS":

        original_train_paths, \
            original_train_labels, \
            test_paths, \
            test_labels = (
                collect_split_then_class(
                    fruit_dir
                )
            )

    else:

        original_train_paths, \
            original_train_labels, \
            test_paths, \
            test_labels = (
                collect_class_only(
                    fruit_dir
                )
            )

    # --------------------------------------------------------
    # Create validation set from Train
    # --------------------------------------------------------

    (
        train_paths,
        val_paths,
        train_labels,
        val_labels
    ) = train_test_split(

        original_train_paths,

        original_train_labels,

        test_size=VALIDATION_FROM_TRAIN,

        random_state=RANDOM_STATE,

        stratify=original_train_labels
    )

    # --------------------------------------------------------
    # Counts
    # --------------------------------------------------------

    print()
    print(
        "FINAL DATA SPLIT"
    )

    print(
        f"Training   : {len(train_paths)}"
    )

    print(
        f"Validation : {len(val_paths)}"
    )

    print(
        f"Testing    : {len(test_paths)}"
    )

    total_images = (
        len(train_paths)
        +
        len(val_paths)
        +
        len(test_paths)
    )

    print(
        f"Total      : {total_images}"
    )

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    print()
    print(
        "Class distribution:"
    )

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        a = np.sum(
            train_labels == class_index
        )

        b = np.sum(
            val_labels == class_index
        )

        c = np.sum(
            test_labels == class_index
        )

        print(
            f"    {class_name:<10} "
            f"Train={a:<6} "
            f"Val={b:<6} "
            f"Test={c:<6}"
        )

    # --------------------------------------------------------
    # Load images
    # --------------------------------------------------------

    print()
    print(
        f"Loading {fruit_name} training images..."
    )

    X_train, y_train = load_images(
        train_paths,
        train_labels
    )

    print(
        f"Loading {fruit_name} validation images..."
    )

    X_val, y_val = load_images(
        val_paths,
        val_labels
    )

    print(
        f"Loading {fruit_name} testing images..."
    )

    X_test, y_test = load_images(
        test_paths,
        test_labels
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    X_train = (
        X_train
        /
        255.0
    )

    X_val = (
        X_val
        /
        255.0
    )

    X_test = (
        X_test
        /
        255.0
    )

    # --------------------------------------------------------
    # Build Model
    # --------------------------------------------------------

    print()
    print(
        f"Building RCCNet for {fruit_name}..."
    )

    model = build_rccnet()

    model.compile(

        optimizer=Adam(
            learning_rate=1e-3
        ),

        loss="sparse_categorical_crossentropy",

        metrics=[
            "accuracy"
        ]
    )

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    best_model_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Best.keras"
    )

    final_model_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Final.keras"
    )

    history_csv_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_History.csv"
    )

    complete_csv_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Complete_History.csv"
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    callbacks = [

        ModelCheckpoint(

            filepath=best_model_path,

            monitor="val_accuracy",

            mode="max",

            save_best_only=True,

            verbose=1
        ),

        ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.2,

            patience=3,

            min_lr=1e-6,

            verbose=1
        ),

        EarlyStopping(

            monitor="val_loss",

            patience=7,

            restore_best_weights=True,

            verbose=1
        ),

        CSVLogger(

            filename=history_csv_path,

            append=False
        )
    ]

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print()
    print(
        "=" * 80
    )

    print(
        f"TRAINING RCCNet - {fruit_name.upper()}"
    )

    print(
        "DATA AUGMENTATION = TRUE"
    )

    print(
        "=" * 80
    )

    fruit_training_start = (
        time.time()
    )

    history = model.fit(

        X_train,

        y_train,

        validation_data=(
            X_val,
            y_val
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        shuffle=True,

        callbacks=callbacks,

        verbose=1
    )

    fruit_training_time = (
        time.time()
        -
        fruit_training_start
    )

    # --------------------------------------------------------
    # Load best model
    # --------------------------------------------------------

    model = tf.keras.models.load_model(
        best_model_path
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    val_loss, val_accuracy = (
        model.evaluate(
            X_val,
            y_val,
            verbose=0
        )
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_loss, test_accuracy = (
        model.evaluate(
            X_test,
            y_test,
            verbose=0
        )
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    probabilities = model.predict(

        X_test,

        batch_size=BATCH_SIZE,

        verbose=0
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    y_true = y_test

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=np.arange(
            NUM_CLASSES
        )
    )

    cm_accuracy = (
        np.trace(cm)
        /
        np.sum(cm)
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(

        y_true,

        y_pred,

        labels=np.arange(
            NUM_CLASSES
        ),

        target_names=CLASS_NAMES,

        digits=4,

        zero_division=0
    )

    # --------------------------------------------------------
    # Best epoch values
    # --------------------------------------------------------

    best_train_accuracy = max(
        history.history[
            "accuracy"
        ]
    )

    best_val_accuracy = max(
        history.history[
            "val_accuracy"
        ]
    )

    best_train_loss = min(
        history.history[
            "loss"
        ]
    )

    best_val_loss = min(
        history.history[
            "val_loss"
        ]
    )

    best_val_epoch = (
        int(
            np.argmax(
                history.history[
                    "val_accuracy"
                ]
            )
        )
        + 1
    )

    epoch_numbers = np.arange(
        1,
        len(
            history.history[
                "accuracy"
            ]
        ) + 1
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    history_df = pd.DataFrame(

        {

            "epoch":
                epoch_numbers,

            "accuracy":
                history.history[
                    "accuracy"
                ],

            "val_accuracy":
                history.history[
                    "val_accuracy"
                ],

            "loss":
                history.history[
                    "loss"
                ],

            "val_loss":
                history.history[
                    "val_loss"
                ]

        }
    )

    history_df.to_csv(

        complete_csv_path,

        index=False
    )

    # --------------------------------------------------------
    # Accuracy graph
    # --------------------------------------------------------

    accuracy_png = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Accuracy.png"
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.plot(

        epoch_numbers,

        history.history[
            "accuracy"
        ],

        marker="o",

        label="Training Accuracy"
    )

    plt.plot(

        epoch_numbers,

        history.history[
            "val_accuracy"
        ],

        marker="o",

        label="Validation Accuracy"
    )

    plt.title(

        f"Banana Ripeness - RCCNet\n"
        f"{fruit_name} - Accuracy With Data Augmentation",

        fontsize=16
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        accuracy_png,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Loss graph
    # --------------------------------------------------------

    loss_png = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Loss.png"
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.plot(

        epoch_numbers,

        history.history[
            "loss"
        ],

        marker="o",

        label="Training Loss"
    )

    plt.plot(

        epoch_numbers,

        history.history[
            "val_loss"
        ],

        marker="o",

        label="Validation Loss"
    )

    plt.title(

        f"Banana Ripeness - RCCNet\n"
        f"{fruit_name} - Loss With Data Augmentation",

        fontsize=16
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        loss_png,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm_png = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Confusion_Matrix.png"
    )

    plt.figure(
        figsize=(9, 8)
    )

    plt.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title(

        f"{fruit_name} - RCCNet\n"
        f"Confusion Matrix With Data Augmentation",

        fontsize=16
    )

    plt.colorbar()

    ticks = np.arange(
        NUM_CLASSES
    )

    plt.xticks(
        ticks,
        CLASS_NAMES,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        ticks,
        CLASS_NAMES
    )

    threshold = cm.max() / 2.0

    for i in range(
        NUM_CLASSES
    ):

        for j in range(
            NUM_CLASSES
        ):

            plt.text(

                j,

                i,

                str(
                    cm[i, j]
                ),

                ha="center",

                va="center",

                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                ),

                fontsize=12
            )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.tight_layout()

    plt.savefig(

        cm_png,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Classification_Report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"RCCNet - {fruit_name}\n"
        )

        file.write(
            "WITH DATA AUGMENTATION\n\n"
        )

        file.write(
            report
        )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Final_Metrics.txt"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"RCCNet - {fruit_name}\n"
        )

        file.write(
            "DATA AUGMENTATION EXPERIMENT\n"
        )

        file.write(
            "=" * 60 + "\n\n"
        )

        file.write(
            f"Fruit: {fruit_name}\n"
        )

        file.write(
            "Technology: RCCNet\n"
        )

        file.write(
            "Mode: DA\n\n"
        )

        file.write(
            f"Training Images: "
            f"{len(train_paths)}\n"
        )

        file.write(
            f"Validation Images: "
            f"{len(val_paths)}\n"
        )

        file.write(
            f"Test Images: "
            f"{len(test_paths)}\n"
        )

        file.write(
            f"Total Images: "
            f"{total_images}\n\n"
        )

        file.write(
            f"Test Loss: "
            f"{test_loss:.6f}\n"
        )

        file.write(
            f"Test Accuracy: "
            f"{test_accuracy * 100:.4f}%\n"
        )

        file.write(
            f"Precision: "
            f"{precision * 100:.4f}%\n"
        )

        file.write(
            f"Recall: "
            f"{recall * 100:.4f}%\n"
        )

        file.write(
            f"F1 Score: "
            f"{f1 * 100:.4f}%\n"
        )

        file.write(
            f"Confusion Matrix Accuracy: "
            f"{cm_accuracy * 100:.4f}%\n\n"
        )

        file.write(
            f"Best Training Accuracy: "
            f"{best_train_accuracy * 100:.4f}%\n"
        )

        file.write(
            f"Best Validation Accuracy: "
            f"{best_val_accuracy * 100:.4f}%\n"
        )

        file.write(
            f"Best Training Loss: "
            f"{best_train_loss:.6f}\n"
        )

        file.write(
            f"Best Validation Loss: "
            f"{best_val_loss:.6f}\n"
        )

        file.write(
            f"Best Validation Epoch: "
            f"{best_val_epoch}\n\n"
        )

        file.write(
            "Augmentation:\n"
        )

        file.write(
            "Horizontal Flip\n"
        )

        file.write(
            "Random Rotation\n"
        )

        file.write(
            "Random Zoom\n"
        )

        file.write(
            "Random Translation\n"
        )

        file.write(
            "Random Contrast\n"
        )

    # --------------------------------------------------------
    # Run information
    # --------------------------------------------------------

    run_info_path = (
        fruit_results
        / f"RCCNet_DA_{fruit_name}_Run_Information.txt"
    )

    with open(
        run_info_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"Fruit: {fruit_name}\n"
        )

        file.write(
            "Technology: RCCNet\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(
            f"Dataset: {fruit_dir}\n"
        )

        file.write(
            f"Detected layout: {layout}\n\n"
        )

        file.write(
            f"Original Train Images: "
            f"{len(original_train_paths)}\n"
        )

        file.write(
            f"Training Images: "
            f"{len(train_paths)}\n"
        )

        file.write(
            f"Validation Images: "
            f"{len(val_paths)}\n"
        )

        file.write(
            f"Test Images: "
            f"{len(test_paths)}\n"
        )

        file.write(
            f"Total Images: "
            f"{total_images}\n"
        )

        file.write(
            f"Epochs Configured: "
            f"{EPOCHS}\n"
        )

        file.write(
            f"Epochs Completed: "
            f"{len(epoch_numbers)}\n"
        )

        file.write(
            f"Training Time Minutes: "
            f"{fruit_training_time / 60:.2f}\n"
        )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    model.save(
        final_model_path
    )

    # --------------------------------------------------------
    # Fruit summary
    # --------------------------------------------------------

    print()
    print(
        "=" * 80
    )

    print(
        f"{fruit_name.upper()} COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Training   : {len(train_paths)}"
    )

    print(
        f"Validation : {len(val_paths)}"
    )

    print(
        f"Testing    : {len(test_paths)}"
    )

    print(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    print(
        f"Test Loss: "
        f"{test_loss:.6f}"
    )

    print(
        f"Precision: "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Recall: "
        f"{recall * 100:.2f}%"
    )

    print(
        f"F1 Score: "
        f"{f1 * 100:.2f}%"
    )

    print()
    print(
        "Results saved to:"
    )

    print(
        fruit_results.resolve()
    )

    print(
        "=" * 80
    )

    return {

        "fruit":
            fruit_name,

        "status":
            "COMPLETED",

        "train_images":
            len(train_paths),

        "validation_images":
            len(val_paths),

        "test_images":
            len(test_paths),

        "test_accuracy":
            test_accuracy,

        "test_loss":
            test_loss,

        "precision":
            precision,

        "recall":
            recall,

        "f1_score":
            f1,

        "best_val_accuracy":
            best_val_accuracy,

        "best_val_epoch":
            best_val_epoch
    }


# ============================================================
# 9. RUN ALL FIVE FRUITS
# ============================================================

print()
print("#" * 90)
print("# RCCNet DATA AUGMENTATION - ALL 5 FRUITS")
print("#" * 90)

print()

print(
    "Fruits scheduled:"
)

for number, fruit in enumerate(
    FRUITS,
    start=1
):

    print(
        f"    {number}. {fruit}"
    )


# ============================================================
# 10. EXECUTE
# ============================================================

all_results = []

overall_start = time.time()

for fruit_name in FRUITS:

    result = run_one_fruit(
        fruit_name
    )

    all_results.append(
        result
    )


# ============================================================
# 11. OVERALL SUMMARY
# ============================================================

overall_time = (
    time.time()
    -
    overall_start
)


summary_df = pd.DataFrame(
    all_results
)


summary_path = (
    RESULTS_ROOT
    /
    "RCCNet_DA_All_Fruits_Summary.csv"
)


summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 12. FINAL SUMMARY TXT
# ============================================================

summary_txt = (
    RESULTS_ROOT
    /
    "RCCNet_DA_All_Fruits_Summary.txt"
)


with open(
    summary_txt,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "RCCNet - DATA AUGMENTATION\n"
    )

    file.write(
        "ALL FIVE FRUITS\n"
    )

    file.write(
        "=" * 80 + "\n\n"
    )

    file.write(
        f"Dataset Root:\n"
        f"{DATASET_ROOT}\n\n"
    )

    file.write(
        "Fruits:\n"
    )

    for fruit in FRUITS:

        file.write(
            f"  - {fruit}\n"
        )

    file.write(
        "\n"
    )

    file.write(
        f"Total Experiment Time: "
        f"{overall_time / 60:.2f} minutes\n\n"
    )

    for result in all_results:

        file.write(
            "-" * 60 + "\n"
        )

        file.write(
            f"Fruit: "
            f"{result['fruit']}\n"
        )

        file.write(
            f"Status: "
            f"{result['status']}\n"
        )

        if result["status"] == "COMPLETED":

            file.write(
                f"Train: "
                f"{result['train_images']}\n"
            )

            file.write(
                f"Validation: "
                f"{result['validation_images']}\n"
            )

            file.write(
                f"Test: "
                f"{result['test_images']}\n"
            )

            file.write(
                f"Test Accuracy: "
                f"{result['test_accuracy'] * 100:.4f}%\n"
            )

            file.write(
                f"Test Loss: "
                f"{result['test_loss']:.6f}\n"
            )

            file.write(
                f"Precision: "
                f"{result['precision'] * 100:.4f}%\n"
            )

            file.write(
                f"Recall: "
                f"{result['recall'] * 100:.4f}%\n"
            )

            file.write(
                f"F1 Score: "
                f"{result['f1_score'] * 100:.4f}%\n"
            )

            file.write(
                f"Best Validation Accuracy: "
                f"{result['best_val_accuracy'] * 100:.4f}%\n"
            )

            file.write(
                f"Best Validation Epoch: "
                f"{result['best_val_epoch']}\n"
            )

        file.write(
            "\n"
        )


# ============================================================
# 13. FINAL CONSOLE SUMMARY
# ============================================================

print()
print()
print("#" * 90)
print("# ALL FIVE FRUIT EXPERIMENTS FINISHED")
print("#" * 90)

print()

print(
    "Results root:"
)

print(
    RESULTS_ROOT.resolve()
)

print()

for result in all_results:

    if result["status"] == "COMPLETED":

        print(
            f"{result['fruit']:<15} "
            f"Accuracy="
            f"{result['test_accuracy'] * 100:.2f}% "
            f"Loss="
            f"{result['test_loss']:.6f}"
        )

    else:

        print(
            f"{result['fruit']:<15} "
            f"STATUS={result['status']}"
        )

print()

print(
    "Overall time:",
    f"{overall_time / 60:.2f} minutes"
)

print()

print(
    "Master summary:"
)

print(
    summary_path.resolve()
)

print()

print(
    summary_txt.resolve()
)

print()

print("#" * 90)
print("# DONE")
print("#" * 90)