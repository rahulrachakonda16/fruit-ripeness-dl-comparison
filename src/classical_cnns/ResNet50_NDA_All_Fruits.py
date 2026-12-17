# ============================================================
# PHASE 2
# RESNET50 - ALL 5 FRUITS
# WITHOUT DATA AUGMENTATION (NDA)
#
# Fruits:
#   Banana
#   Orange
#   Green Apple
#   Red Apple
#   Strawberry
#
# Classes:
#   Ripe
#   Unripe
#   Rotten
#
# Framework:
#   TensorFlow / Keras
#
# ORIGINAL DATA:
#   80% Train
#   20% Test
#
# VALIDATION:
#   10% of the Train portion
#
# EFFECTIVE:
#   72% Training
#    8% Validation
#   20% Testing
#
# ONLY DIFFERENCE FROM RESNET50 DA:
#   DATA AUGMENTATION = DISABLED
#
# OUTPUT PER FRUIT:
#   Accuracy.png
#   Loss.png
#   Confusion_Matrix.png
#   History.csv
#   Complete_History.csv
#   Classification_Report.txt
#   Final_Metrics.txt
#   Run_Information.txt
#   Best_Model.keras
#   Final_Model.keras
# ============================================================

import os

# Must be before TensorFlow import
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization
)

from tensorflow.keras.applications.resnet50 import (
    ResNet50,
    preprocess_input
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
# 1. SETTINGS
# ============================================================

DATASET_ROOT = Path(
    r"C:\Users\E028.6\Downloads\Fruit"
)

FRUITS = [
    "Banana",
    "Orange",
    "Green Apple",
    "Red Apple",
    "Strawberry"
]

CLASS_NAMES = [
    "Ripe",
    "Unripe",
    "Rotten"
]

NUM_CLASSES = 3

# ResNet50 standard input size
IMG_HEIGHT = 224
IMG_WIDTH = 224

BATCH_SIZE = 32

EPOCHS = 30

RANDOM_STATE = 42

# 10% of the existing Train set becomes validation
VALIDATION_FROM_TRAIN = 0.10

# Used only if class-only folders are found
TEST_SIZE = 0.20

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 2. RESULTS ROOT
# ============================================================

RESULTS_ROOT = (
    DATASET_ROOT.parent
    / "Fruit_Research_Results"
    / "Phase_2"
    / "ResNet50"
    / "NDA"
)

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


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

GPUS = tf.config.list_physical_devices("GPU")

if GPUS:

    print()
    print("GPU detected:")

    for gpu in GPUS:
        print("   ", gpu)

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
        "Training will use CPU."
    )

print("=" * 90)


# ============================================================
# 5. HEADER
# ============================================================

print()
print("#" * 90)
print("# RESNET50 - ALL 5 FRUITS")
print("# DATA AUGMENTATION = FALSE")
print("#" * 90)

print()
print("Fruits scheduled:")

for number, fruit in enumerate(
    FRUITS,
    start=1
):

    print(
        f"    {number}. {fruit}"
    )

print()

print(
    "Dataset root:",
    DATASET_ROOT
)

print(
    "Classes:",
    CLASS_NAMES
)

print(
    "Image size:",
    f"{IMG_WIDTH} x {IMG_HEIGHT}"
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Maximum epochs:",
    EPOCHS
)

print(
    "Data augmentation: FALSE"
)

print(
    "Results root:",
    RESULTS_ROOT
)

print("#" * 90)


# ============================================================
# 6. IMAGE FILE HELPER
# ============================================================

def get_image_files(folder):

    if not folder.exists():
        return []

    return sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


# ============================================================
# 7. DATASET LAYOUT DETECTION
# ============================================================

def detect_layout(fruit_dir):

    # --------------------------------------------------------
    # Layout A:
    # class -> Train / Test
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
    # Layout B:
    # Train / Test -> class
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
    # Layout C:
    # class folders only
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


# ============================================================
# 8. CLASS -> TRAIN/TEST
# ============================================================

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
            f"    {class_name:<10}"
            f"Train={len(train_files):<6}"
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
        np.array(train_labels, dtype=np.int64),
        np.array(test_paths),
        np.array(test_labels, dtype=np.int64)
    )


# ============================================================
# 9. TRAIN/TEST -> CLASS
# ============================================================

def collect_split_then_class(
    fruit_dir
):

    train_paths = []
    train_labels = []

    test_paths = []
    test_labels = []

    train_root = fruit_dir / "Train"
    test_root = fruit_dir / "Test"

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
            f"    {class_name:<10}"
            f"Train={len(train_files):<6}"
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
        np.array(train_labels, dtype=np.int64),
        np.array(test_paths),
        np.array(test_labels, dtype=np.int64)
    )


# ============================================================
# 10. CLASS-ONLY -> 80:20
# ============================================================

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
            f"    {class_name:<10}"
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


# ============================================================
# 11. TF.DATA LOADER
# ============================================================

def load_and_preprocess(
    path,
    label
):

    image = tf.io.read_file(
        path
    )

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape(
        [None, None, 3]
    )

    image = tf.image.resize(
        image,
        [
            IMG_HEIGHT,
            IMG_WIDTH
        ]
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


def create_dataset(
    paths,
    labels,
    training=False
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            paths,
            labels
        )
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# 12. BUILD RESNET50 - NDA
# ============================================================

def build_resnet50():

    inputs = Input(
        shape=(
            IMG_HEIGHT,
            IMG_WIDTH,
            3
        ),
        name="ResNet50_Input"
    )

    # --------------------------------------------------------
    # NO DATA AUGMENTATION
    #
    # Input goes directly to preprocessing.
    # --------------------------------------------------------

    x = layers.Lambda(
        preprocess_input,
        name="ResNet50_Preprocess"
    )(inputs)

    # --------------------------------------------------------
    # PRETRAINED RESNET50 BASE
    # --------------------------------------------------------

    base_model = ResNet50(

        weights="imagenet",

        include_top=False,

        input_shape=(
            IMG_HEIGHT,
            IMG_WIDTH,
            3
        )
    )

    base_model.trainable = False

    x = base_model(
        x,
        training=False
    )

    # --------------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------------

    x = GlobalAveragePooling2D(
        name="Global_Average_Pooling"
    )(x)

    x = Dense(
        512,
        activation="relu",
        name="Dense_512"
    )(x)

    x = BatchNormalization(
        name="Batch_Normalization"
    )(x)

    x = Dropout(
        0.5,
        name="Dropout"
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="Predictions"
    )(x)

    model = Model(
        inputs,
        outputs,
        name="ResNet50_NDA"
    )

    return model, base_model


# ============================================================
# 13. RUN ONE FRUIT
# ============================================================

def run_one_fruit(
    fruit_name
):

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

    print()
    print()
    print("#" * 90)
    print(
        f"# STARTING RESNET50 NDA: {fruit_name.upper()}"
    )
    print("#" * 90)

    # --------------------------------------------------------
    # Check fruit
    # --------------------------------------------------------

    if not fruit_dir.exists():

        print(
            "ERROR: Fruit folder not found:"
        )

        print(
            fruit_dir
        )

        return {
            "fruit": fruit_name,
            "status": "MISSING"
        }

    # --------------------------------------------------------
    # Detect layout
    # --------------------------------------------------------

    layout = detect_layout(
        fruit_dir
    )

    print()
    print(
        "Detected layout:",
        layout
    )

    if layout == "UNKNOWN":

        print(
            "ERROR: Invalid dataset structure."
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
    # Validation split
    # --------------------------------------------------------

    train_paths, val_paths, \
        train_labels, val_labels = (
            train_test_split(

                original_train_paths,

                original_train_labels,

                test_size=VALIDATION_FROM_TRAIN,

                random_state=RANDOM_STATE,

                stratify=original_train_labels
            )
        )

    total_images = (
        len(train_paths)
        +
        len(val_paths)
        +
        len(test_paths)
    )

    # --------------------------------------------------------
    # Final counts
    # --------------------------------------------------------

    print()
    print("=" * 80)

    print(
        f"{fruit_name} FINAL SPLIT"
    )

    print("=" * 80)

    print(
        "Training   :",
        len(train_paths)
    )

    print(
        "Validation :",
        len(val_paths)
    )

    print(
        "Testing    :",
        len(test_paths)
    )

    print(
        "Total      :",
        total_images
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

        train_count = np.sum(
            train_labels == class_index
        )

        val_count = np.sum(
            val_labels == class_index
        )

        test_count = np.sum(
            test_labels == class_index
        )

        print(
            f"{class_name:<10}"
            f"Train={train_count:<6}"
            f"Val={val_count:<6}"
            f"Test={test_count:<6}"
        )

    # --------------------------------------------------------
    # TensorFlow datasets
    # --------------------------------------------------------

    train_dataset = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_dataset = create_dataset(
        val_paths,
        val_labels,
        training=False
    )

    test_dataset = create_dataset(
        test_paths,
        test_labels,
        training=False
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    print()
    print(
        f"BUILDING RESNET50 - {fruit_name.upper()}"
    )

    model, base_model = (
        build_resnet50()
    )

    model.summary()

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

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
        / f"ResNet50_NDA_{fruit_name}_Best.keras"
    )

    final_model_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Final.keras"
    )

    history_csv_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_History.csv"
    )

    complete_csv_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Complete_History.csv"
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    callbacks = [

        ModelCheckpoint(

            best_model_path,

            monitor="val_accuracy",

            mode="max",

            save_best_only=True,

            verbose=1
        ),

        ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.2,

            patience=3,

            min_lr=1e-7,

            verbose=1
        ),

        EarlyStopping(

            monitor="val_accuracy",

            patience=6,

            mode="max",

            restore_best_weights=True,

            verbose=1
        ),

        CSVLogger(

            history_csv_path,

            append=False
        )
    ]

    # ========================================================
    # STAGE 1 - FROZEN RESNET50
    # ========================================================

    print()
    print("=" * 80)

    print(
        f"STAGE 1 - RESNET50 NDA - "
        f"{fruit_name.upper()}"
    )

    print(
        "DATA AUGMENTATION = FALSE"
    )

    print("=" * 80)

    stage1_start = time.time()

    history1 = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=10,

        callbacks=callbacks,

        verbose=1
    )

    stage1_time = (
        time.time()
        -
        stage1_start
    )

    # ========================================================
    # STAGE 2 - FINE TUNING
    # ========================================================

    print()
    print("=" * 80)

    print(
        f"STAGE 2 - RESNET50 FINE TUNING - "
        f"{fruit_name.upper()}"
    )

    print("=" * 80)

    base_model.trainable = True

    # Freeze all except final 30 layers
    for layer in base_model.layers[:-30]:

        layer.trainable = False

    # Keep BatchNorm layers frozen
    for layer in base_model.layers:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):

            layer.trainable = False

    model.compile(

        optimizer=Adam(
            learning_rate=1e-5
        ),

        loss="sparse_categorical_crossentropy",

        metrics=[
            "accuracy"
        ]
    )

    stage2_start = time.time()

    history2 = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=20,

        callbacks=callbacks,

        verbose=1
    )

    stage2_time = (
        time.time()
        -
        stage2_start
    )

    total_training_time = (
        stage1_time
        +
        stage2_time
    )

    # ========================================================
    # COMBINE HISTORY
    # ========================================================

    accuracy_values = (
        history1.history[
            "accuracy"
        ]
        +
        history2.history[
            "accuracy"
        ]
    )

    val_accuracy_values = (
        history1.history[
            "val_accuracy"
        ]
        +
        history2.history[
            "val_accuracy"
        ]
    )

    loss_values = (
        history1.history[
            "loss"
        ]
        +
        history2.history[
            "loss"
        ]
    )

    val_loss_values = (
        history1.history[
            "val_loss"
        ]
        +
        history2.history[
            "val_loss"
        ]
    )

    epochs_completed = len(
        accuracy_values
    )

    epoch_numbers = np.arange(
        1,
        epochs_completed + 1
    )

    # --------------------------------------------------------
    # Complete history CSV
    # --------------------------------------------------------

    history_df = pd.DataFrame(

        {

            "epoch":
                epoch_numbers,

            "accuracy":
                accuracy_values,

            "val_accuracy":
                val_accuracy_values,

            "loss":
                loss_values,

            "val_loss":
                val_loss_values
        }
    )

    history_df.to_csv(

        complete_csv_path,

        index=False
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
            val_dataset,
            verbose=0
        )
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_loss, test_accuracy = (
        model.evaluate(
            test_dataset,
            verbose=0
        )
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    probability_list = []
    true_list = []

    for images, labels_batch in test_dataset:

        predictions = model.predict(
            images,
            verbose=0
        )

        probability_list.append(
            predictions
        )

        true_list.append(
            labels_batch.numpy()
        )

    probabilities = np.concatenate(
        probability_list,
        axis=0
    )

    y_true = np.concatenate(
        true_list,
        axis=0
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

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
    # Confusion Matrix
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
    # Best history values
    # --------------------------------------------------------

    best_train_accuracy = max(
        accuracy_values
    )

    best_val_accuracy = max(
        val_accuracy_values
    )

    best_train_loss = min(
        loss_values
    )

    best_val_loss = min(
        val_loss_values
    )

    best_val_epoch = (
        int(
            np.argmax(
                val_accuracy_values
            )
        )
        + 1
    )

    # ========================================================
    # ACCURACY GRAPH
    # ========================================================

    accuracy_png = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Accuracy.png"
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.plot(
        epoch_numbers,
        accuracy_values,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epoch_numbers,
        val_accuracy_values,
        marker="o",
        label="Validation Accuracy"
    )

    plt.title(

        f"Banana Ripeness - ResNet50\n"
        f"{fruit_name} - Accuracy Without Data Augmentation",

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

    # ========================================================
    # LOSS GRAPH
    # ========================================================

    loss_png = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Loss.png"
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.plot(
        epoch_numbers,
        loss_values,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epoch_numbers,
        val_loss_values,
        marker="o",
        label="Validation Loss"
    )

    plt.title(

        f"Banana Ripeness - ResNet50\n"
        f"{fruit_name} - Loss Without Data Augmentation",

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

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm_png = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Confusion_Matrix.png"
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

        f"{fruit_name} - ResNet50\n"
        f"Confusion Matrix Without Data Augmentation",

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

    threshold = (
        cm.max()
        /
        2.0
    )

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

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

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

    report_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Classification_Report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"ResNet50 - {fruit_name}\n"
        )

        file.write(
            "WITHOUT DATA AUGMENTATION\n\n"
        )

        file.write(
            report
        )

    # ========================================================
    # FINAL METRICS
    # ========================================================

    metrics_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Final_Metrics.txt"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"ResNet50 - {fruit_name}\n"
        )

        file.write(
            "WITHOUT DATA AUGMENTATION\n"
        )

        file.write(
            "=" * 60 + "\n\n"
        )

        file.write(
            f"Fruit: {fruit_name}\n"
        )

        file.write(
            "Technology: ResNet50\n"
        )

        file.write(
            "Mode: NDA\n\n"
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
            f"Validation Loss: "
            f"{val_loss:.6f}\n"
        )

        file.write(
            f"Validation Accuracy: "
            f"{val_accuracy * 100:.4f}%\n\n"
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
            f"{best_val_epoch}\n"
        )

        file.write(
            f"Configured Epochs: "
            f"{EPOCHS}\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(
            f"Stage 1 Time: "
            f"{stage1_time / 60:.2f} minutes\n"
        )

        file.write(
            f"Stage 2 Time: "
            f"{stage2_time / 60:.2f} minutes\n"
        )

        file.write(
            f"Total Training Time: "
            f"{total_training_time / 60:.2f} minutes\n\n"
        )

        file.write(
            "Data Augmentation: FALSE\n"
        )

    # ========================================================
    # RUN INFORMATION
    # ========================================================

    run_info_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Run_Information.txt"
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
            "Technology: ResNet50\n"
        )

        file.write(
            "Mode: NDA\n"
        )

        file.write(
            "Data Augmentation: FALSE\n"
        )

        file.write(
            f"Dataset: {fruit_dir}\n"
        )

        file.write(
            f"Detected Layout: {layout}\n\n"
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
            f"Image Size: "
            f"{IMG_WIDTH}x{IMG_HEIGHT}\n"
        )

        file.write(
            f"Batch Size: "
            f"{BATCH_SIZE}\n"
        )

        file.write(
            f"Configured Epochs: "
            f"{EPOCHS}\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(
            f"Data Augmentation: FALSE\n"
        )

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    final_model_path = (
        fruit_results
        / f"ResNet50_NDA_{fruit_name}_Final.keras"
    )

    model.save(
        final_model_path
    )

    # ========================================================
    # FRUIT RESULT
    # ========================================================

    print()
    print("=" * 80)

    print(
        f"{fruit_name.upper()} RESNET50 NDA COMPLETE"
    )

    print("=" * 80)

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
        "Saved to:"
    )

    print(
        fruit_results.resolve()
    )

    return {

        "fruit": fruit_name,

        "status": "COMPLETED",

        "train_images": len(train_paths),

        "validation_images": len(val_paths),

        "test_images": len(test_paths),

        "test_accuracy": test_accuracy,

        "test_loss": test_loss,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "best_val_accuracy": best_val_accuracy,

        "best_val_epoch": best_val_epoch,

        "epochs_completed": epochs_completed
    }


# ============================================================
# 14. RUN ALL FIVE FRUITS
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
# 15. MASTER SUMMARY CSV
# ============================================================

overall_time = (
    time.time()
    -
    overall_start
)

summary_df = pd.DataFrame(
    all_results
)

summary_csv = (
    RESULTS_ROOT
    / "ResNet50_NDA_All_Fruits_Summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)


# ============================================================
# 16. MASTER SUMMARY TXT
# ============================================================

summary_txt = (
    RESULTS_ROOT
    / "ResNet50_NDA_All_Fruits_Summary.txt"
)

with open(
    summary_txt,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ResNet50 - WITHOUT DATA AUGMENTATION\n"
    )

    file.write(
        "ALL FIVE FRUITS\n"
    )

    file.write(
        "=" * 90 + "\n\n"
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
        f"Total experiment time: "
        f"{overall_time / 60:.2f} minutes\n\n"
    )

    for result in all_results:

        file.write(
            "-" * 70 + "\n"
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
                f"Training Images: "
                f"{result['train_images']}\n"
            )

            file.write(
                f"Validation Images: "
                f"{result['validation_images']}\n"
            )

            file.write(
                f"Test Images: "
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
                f"Completed Epochs: "
                f"{result['epochs_completed']}\n"
            )

        file.write(
            "\n"
        )


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print()
print()
print("#" * 90)
print("# RESNET50 NDA - ALL FIVE FRUITS COMPLETE")
print("#" * 90)

print()

for result in all_results:

    if result["status"] == "COMPLETED":

        print(
            f"{result['fruit']:<15}"
            f"Accuracy="
            f"{result['test_accuracy'] * 100:.2f}% "
            f"Loss="
            f"{result['test_loss']:.6f}"
        )

    else:

        print(
            f"{result['fruit']:<15}"
            f"STATUS={result['status']}"
        )

print()

print(
    "Results root:"
)

print(
    RESULTS_ROOT.resolve()
)

print()

print(
    "Master CSV:"
)

print(
    summary_csv.resolve()
)

print()

print(
    "Master summary:"
)

print(
    summary_txt.resolve()
)

print()

print(
    "Total time:",
    f"{overall_time / 60:.2f} minutes"
)

print()

print("#" * 90)
print("# DONE")
print("#" * 90)