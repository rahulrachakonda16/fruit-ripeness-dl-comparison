# ============================================================
# PHASE 2
# ALEXNET - ALL 5 FRUITS
# WITH DATA AUGMENTATION (DA)
#
# STANDARD RESEARCH VERSION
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
# TRAINING:
#   Maximum 30 epochs
#   EarlyStopping = ON
#   ReduceLROnPlateau = ON
#
# DATA AUGMENTATION:
#   ON
#
# OUTPUT PER FRUIT:
#   Accuracy PNG
#   Loss PNG
#   Confusion Matrix PNG
#   History CSV
#   Complete History CSV
#   Classification Report
#   Final Metrics
#   Run Information
#   Best Model
#   Final Model
#
# ============================================================

import os

# Must be set before TensorFlow import
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import random
from pathlib import Path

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
# 1. DATASET SETTINGS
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


# ============================================================
# 2. MODEL SETTINGS
# ============================================================

IMG_HEIGHT = 128
IMG_WIDTH = 128

BATCH_SIZE = 32

# Maximum = 30
EPOCHS = 30

RANDOM_STATE = 42

# Validation = 10% of training portion
VALIDATION_FROM_TRAIN = 0.10

# Used only for class-only layouts
TEST_SIZE = 0.20

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 3. RESULTS ROOT
# ============================================================

RESULTS_ROOT = (
    DATASET_ROOT.parent
    / "Fruit_Research_Results"
    / "Phase_2"
    / "AlexNet"
    / "DA"
)

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 4. REPRODUCIBILITY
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
# 5. GPU CHECK
# ============================================================

print()
print("=" * 90)
print("ALEXNET DA - GPU CHECK")
print("=" * 90)

print(
    "TensorFlow:",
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
            "GPU configuration warning:"
        )

        print(
            error
        )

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
# 6. HEADER
# ============================================================

print()
print("#" * 90)
print("# ALEXNET - ALL 5 FRUITS")
print("# WITH DATA AUGMENTATION")
print("# STANDARD VERSION")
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
    "EarlyStopping: ON"
)

print(
    "Data augmentation: TRUE"
)

print(
    "Results root:",
    RESULTS_ROOT
)

print("#" * 90)


# ============================================================
# 7. FIND IMAGE FILES
# ============================================================

def get_image_files(folder):

    if not folder.exists():

        return []

    return sorted(
        [
            path

            for path in folder.rglob("*")

            if path.is_file()

            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )


# ============================================================
# 8. DATASET LAYOUT DETECTION
# ============================================================

def detect_layout(fruit_dir):

    # --------------------------------------------------------
    # Layout A:
    #
    # Fruit/
    #   Ripe/
    #      Train/
    #      Test/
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
    #
    # Fruit/
    #   Train/
    #      Ripe/
    #      Unripe/
    #      Rotten/
    #
    #   Test/
    #      Ripe/
    #      Unripe/
    #      Rotten/
    # --------------------------------------------------------

    layout_b = True

    for class_name in CLASS_NAMES:

        train_dir = (
            fruit_dir
            / "Train"
            / class_name
        )

        test_dir = (
            fruit_dir
            / "Test"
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
    #
    # Fruit/
    #   Ripe/
    #   Unripe/
    #   Rotten/
    #
    # Automatically split 80:20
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

        if len(
            get_image_files(class_dir)
        ) == 0:

            layout_c = False
            break

    if layout_c:

        return "CLASS_ONLY"


    return "UNKNOWN"


# ============================================================
# 9. COLLECT CLASS -> TRAIN / TEST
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
            f"Train={len(train_files):<8}"
            f"Test={len(test_files):<8}"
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


# ============================================================
# 10. COLLECT TRAIN / TEST -> CLASS
# ============================================================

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
            f"    {class_name:<10}"
            f"Train={len(train_files):<8}"
            f"Test={len(test_files):<8}"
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


# ============================================================
# 11. CLASS-ONLY -> 80:20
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

    (
        train_paths,
        test_paths,
        train_labels,
        test_labels
    ) = train_test_split(

        all_paths,

        all_labels,

        test_size=
            TEST_SIZE,

        random_state=
            RANDOM_STATE,

        stratify=
            all_labels
    )

    return (

        train_paths,

        train_labels,

        test_paths,

        test_labels
    )


# ============================================================
# 12. IMAGE LOADER
# ============================================================

def load_image(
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

    return (
        image,
        label
    )


def create_dataset(
    paths,
    labels,
    training=False
):

    dataset = (

        tf.data.Dataset

        .from_tensor_slices(
            (
                paths,
                labels
            )
        )
    )

    if training:

        dataset = dataset.shuffle(

            buffer_size=len(paths),

            seed=RANDOM_STATE,

            reshuffle_each_iteration=True
        )

    dataset = dataset.map(

        load_image,

        num_parallel_calls=
            tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# 13. DATA AUGMENTATION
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

            height_factor=
                0.05,

            width_factor=
                0.05
        ),

        layers.RandomContrast(
            0.10
        )

    ],

    name=
        "AlexNet_Data_Augmentation"
)


# ============================================================
# 14. BUILD ALEXNET
# ============================================================

def build_alexnet():

    inputs = Input(

        shape=(

            IMG_HEIGHT,
            IMG_WIDTH,
            3
        ),

        name=
            "AlexNet_Input"
    )


    # --------------------------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------------------------

    x = data_augmentation(
        inputs
    )


    # ========================================================
    # ALEXNET BLOCK 1
    # ========================================================

    x = Conv2D(

        96,

        (11, 11),

        strides=(4, 4),

        padding="same",

        activation="relu",

        name=
            "conv1"
    )(x)

    x = BatchNormalization(
        name=
            "bn1"
    )(x)

    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        name=
            "pool1"
    )(x)


    # ========================================================
    # BLOCK 2
    # ========================================================

    x = Conv2D(

        256,

        (5, 5),

        padding="same",

        activation="relu",

        name=
            "conv2"
    )(x)

    x = BatchNormalization(
        name=
            "bn2"
    )(x)

    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        name=
            "pool2"
    )(x)


    # ========================================================
    # BLOCK 3
    # ========================================================

    x = Conv2D(

        384,

        (3, 3),

        padding="same",

        activation="relu",

        name=
            "conv3"
    )(x)

    x = BatchNormalization(
        name=
            "bn3"
    )(x)


    # ========================================================
    # BLOCK 4
    # ========================================================

    x = Conv2D(

        384,

        (3, 3),

        padding="same",

        activation="relu",

        name=
            "conv4"
    )(x)

    x = BatchNormalization(
        name=
            "bn4"
    )(x)


    # ========================================================
    # BLOCK 5
    # ========================================================

    x = Conv2D(

        256,

        (3, 3),

        padding="same",

        activation="relu",

        name=
            "conv5"
    )(x)

    x = BatchNormalization(
        name=
            "bn5"
    )(x)

    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        name=
            "pool5"
    )(x)


    # ========================================================
    # CLASSIFIER
    # ========================================================

    x = Flatten(
        name=
            "flatten"
    )(x)

    x = Dense(

        512,

        activation="relu",

        name=
            "fc1"
    )(x)

    x = BatchNormalization(
        name=
            "fc1_bn"
    )(x)

    x = Dropout(

        0.5,

        name=
            "dropout1"
    )(x)

    x = Dense(

        512,

        activation="relu",

        name=
            "fc2"
    )(x)

    x = BatchNormalization(
        name=
            "fc2_bn"
    )(x)

    x = Dropout(

        0.5,

        name=
            "dropout2"
    )(x)

    outputs = Dense(

        NUM_CLASSES,

        activation=
            "softmax",

        name=
            "predictions"
    )(x)


    return Model(

        inputs=
            inputs,

        outputs=
            outputs,

        name=
            "AlexNet_DA"
    )


# ============================================================
# 15. RUN ONE FRUIT
# ============================================================

def run_one_fruit(
    fruit_name
):

    fruit_dir = (

        DATASET_ROOT
        /
        fruit_name
    )

    fruit_results = (

        RESULTS_ROOT
        /
        fruit_name
    )

    fruit_results.mkdir(

        parents=True,

        exist_ok=True
    )


    # ========================================================
    # HEADER
    # ========================================================

    print()
    print()
    print(
        "#" * 90
    )

    print(

        f"# STARTING ALEXNET DA: "
        f"{fruit_name.upper()}"
    )

    print(
        "#" * 90
    )


    # ========================================================
    # CHECK
    # ========================================================

    if not fruit_dir.exists():

        print(
            "ERROR: Fruit folder not found:"
        )

        print(
            fruit_dir
        )

        return {

            "fruit":
                fruit_name,

            "status":
                "MISSING"
        }


    # ========================================================
    # DETECT LAYOUT
    # ========================================================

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

            "fruit":
                fruit_name,

            "status":
                "INVALID_STRUCTURE"
        }


    # ========================================================
    # COLLECT DATA
    # ========================================================

    print()

    print(
        "Dataset counts:"
    )

    if layout == "CLASS_THEN_SPLIT":

        (
            original_train_paths,
            original_train_labels,
            test_paths,
            test_labels
        ) = collect_class_then_split(

            fruit_dir
        )

    elif layout == "SPLIT_THEN_CLASS":

        (
            original_train_paths,
            original_train_labels,
            test_paths,
            test_labels
        ) = collect_split_then_class(

            fruit_dir
        )

    else:

        (
            original_train_paths,
            original_train_labels,
            test_paths,
            test_labels
        ) = collect_class_only(

            fruit_dir
        )


    # ========================================================
    # VALIDATION SPLIT
    # ========================================================

    (
        train_paths,
        val_paths,
        train_labels,
        val_labels
    ) = train_test_split(

        original_train_paths,

        original_train_labels,

        test_size=
            VALIDATION_FROM_TRAIN,

        random_state=
            RANDOM_STATE,

        stratify=
            original_train_labels
    )


    # ========================================================
    # TOTAL
    # ========================================================

    total_images = (

        len(train_paths)

        +

        len(val_paths)

        +

        len(test_paths)
    )


    # ========================================================
    # FINAL SPLIT
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        f"{fruit_name} FINAL SPLIT"
    )

    print(
        "=" * 80
    )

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


    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    print()
    print(
        "Class distribution:"
    )

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        train_count = np.sum(

            train_labels
            ==
            class_index
        )

        val_count = np.sum(

            val_labels
            ==
            class_index
        )

        test_count = np.sum(

            test_labels
            ==
            class_index
        )

        print(

            f"{class_name:<10}"

            f"Train={train_count:<8}"

            f"Val={val_count:<8}"

            f"Test={test_count:<8}"
        )


    # ========================================================
    # CREATE TF DATASETS
    # ========================================================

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


    # ========================================================
    # BUILD MODEL
    # ========================================================

    print()
    print(
        "Building AlexNet..."
    )

    model = build_alexnet()

    model.summary()


    # ========================================================
    # COMPILE
    # ========================================================

    model.compile(

        optimizer=
            Adam(

                learning_rate=
                    1e-3
            ),

        loss=
            "sparse_categorical_crossentropy",

        metrics=[
            "accuracy"
        ]
    )


    # ========================================================
    # OUTPUT FILES
    # ========================================================

    best_model_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Best.keras"
    )

    final_model_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Final.keras"
    )

    history_csv_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_History.csv"
    )

    complete_csv_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Complete_History.csv"
    )


    # ========================================================
    # CALLBACKS
    # ========================================================

    callbacks = [

        ModelCheckpoint(

            best_model_path,

            monitor=
                "val_accuracy",

            mode=
                "max",

            save_best_only=
                True,

            verbose=
                1
        ),

        ReduceLROnPlateau(

            monitor=
                "val_loss",

            factor=
                0.2,

            patience=
                3,

            min_lr=
                1e-6,

            verbose=
                1
        ),

        EarlyStopping(

            monitor=
                "val_accuracy",

            mode=
                "max",

            patience=
                6,

            restore_best_weights=
                True,

            verbose=
                1
        ),

        CSVLogger(

            history_csv_path,

            append=
                False
        )
    ]


    # ========================================================
    # TRAINING
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(

        f"TRAINING ALEXNET DA - "
        f"{fruit_name.upper()}"
    )

    print(
        "DATA AUGMENTATION = TRUE"
    )

    print(
        "MAXIMUM EPOCHS = 30"
    )

    print(
        "EARLY STOPPING = ON"
    )

    print(
        "=" * 80
    )


    training_start = time.time()


    history = model.fit(

        train_dataset,

        validation_data=
            val_dataset,

        epochs=
            EPOCHS,

        callbacks=
            callbacks,

        verbose=
            1
    )


    training_time = (

        time.time()

        -
        training_start
    )


    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    print()
    print(
        "Loading best model..."
    )

    try:

        model = tf.keras.models.load_model(

            best_model_path
        )

    except Exception as error:

        print(
            "Best model loading failed:"
        )

        print(
            error
        )

        print(
            "Using current model."
        )


    # ========================================================
    # VALIDATION
    # ========================================================

    val_loss, val_accuracy = (

        model.evaluate(

            val_dataset,

            verbose=
                0
        )
    )


    # ========================================================
    # TEST
    # ========================================================

    test_loss, test_accuracy = (

        model.evaluate(

            test_dataset,

            verbose=
                0
        )
    )


    # ========================================================
    # PREDICTIONS
    # ========================================================

    probabilities = model.predict(

        test_dataset,

        verbose=
            0
    )


    y_pred = np.argmax(

        probabilities,

        axis=
            1
    )

    y_true = test_labels


    # ========================================================
    # METRICS
    # ========================================================

    accuracy = accuracy_score(

        y_true,

        y_pred
    )

    precision = precision_score(

        y_true,

        y_pred,

        average=
            "weighted",

        zero_division=
            0
    )

    recall = recall_score(

        y_true,

        y_pred,

        average=
            "weighted",

        zero_division=
            0
    )

    f1 = f1_score(

        y_true,

        y_pred,

        average=
            "weighted",

        zero_division=
            0
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=
            np.arange(
                NUM_CLASSES
            )
    )


    cm_accuracy = (

        np.trace(cm)

        /

        np.sum(cm)
    )


    # ========================================================
    # HISTORY
    # ========================================================

    epochs_completed = len(

        history.history[
            "accuracy"
        ]
    )

    epoch_numbers = np.arange(

        1,

        epochs_completed + 1
    )


    accuracy_values = (

        history.history[
            "accuracy"
        ]
    )

    val_accuracy_values = (

        history.history[
            "val_accuracy"
        ]
    )

    loss_values = (

        history.history[
            "loss"
        ]
    )

    val_loss_values = (

        history.history[
            "val_loss"
        ]
    )


    # ========================================================
    # BEST VALUES
    # ========================================================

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

        +

        1
    )


    # ========================================================
    # COMPLETE HISTORY CSV
    # ========================================================

    history_df = pd.DataFrame({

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
    })


    history_df.to_csv(

        complete_csv_path,

        index=
            False
    )


    # ========================================================
    # ACCURACY PNG
    # ========================================================

    accuracy_png = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Accuracy.png"
    )


    plt.figure(

        figsize=(12, 7)
    )


    plt.plot(

        epoch_numbers,

        accuracy_values,

        marker=
            "o",

        label=
            "Training Accuracy"
    )


    plt.plot(

        epoch_numbers,

        val_accuracy_values,

        marker=
            "o",

        label=
            "Validation Accuracy"
    )


    plt.title(

        f"{fruit_name} Ripeness - AlexNet\n"
        f"Accuracy With Data Augmentation",

        fontsize=
            16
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

        alpha=
            0.3
    )


    plt.tight_layout()


    plt.savefig(

        accuracy_png,

        dpi=
            300,

        bbox_inches=
            "tight"
    )


    plt.close()


    # ========================================================
    # LOSS PNG
    # ========================================================

    loss_png = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Loss.png"
    )


    plt.figure(

        figsize=(12, 7)
    )


    plt.plot(

        epoch_numbers,

        loss_values,

        marker=
            "o",

        label=
            "Training Loss"
    )


    plt.plot(

        epoch_numbers,

        val_loss_values,

        marker=
            "o",

        label=
            "Validation Loss"
    )


    plt.title(

        f"{fruit_name} Ripeness - AlexNet\n"
        f"Loss With Data Augmentation",

        fontsize=
            16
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

        alpha=
            0.3
    )


    plt.tight_layout()


    plt.savefig(

        loss_png,

        dpi=
            300,

        bbox_inches=
            "tight"
    )


    plt.close()


    # ========================================================
    # CONFUSION MATRIX PNG
    # ========================================================

    cm_png = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Confusion_Matrix.png"
    )


    plt.figure(

        figsize=(9, 8)
    )


    plt.imshow(

        cm,

        interpolation=
            "nearest",

        cmap=
            "Blues"
    )


    plt.title(

        f"{fruit_name} - AlexNet\n"
        f"Confusion Matrix With Data Augmentation",

        fontsize=
            16
    )


    plt.colorbar()


    ticks = np.arange(
        NUM_CLASSES
    )


    plt.xticks(

        ticks,

        CLASS_NAMES,

        rotation=
            45,

        ha=
            "right"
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

                ha=
                    "center",

                va=
                    "center",

                color=(

                    "white"

                    if cm[i, j]
                    >
                    threshold

                    else
                    "black"
                ),

                fontsize=
                    12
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

        dpi=
            300,

        bbox_inches=
            "tight"
    )


    plt.close()


    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(

        y_true,

        y_pred,

        labels=
            np.arange(
                NUM_CLASSES
            ),

        target_names=
            CLASS_NAMES,

        digits=
            4,

        zero_division=
            0
    )


    report_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Classification_Report.txt"
    )


    with open(

        report_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"AlexNet - "
            f"{fruit_name}\n"
        )

        file.write(

            "WITH DATA AUGMENTATION\n\n"
        )

        file.write(
            report
        )


    # ========================================================
    # FINAL METRICS
    # ========================================================

    metrics_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Final_Metrics.txt"
    )


    with open(

        metrics_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"AlexNet - "
            f"{fruit_name}\n"
        )

        file.write(
            "WITH DATA AUGMENTATION\n"
        )

        file.write(
            "=" * 60
            +
            "\n\n"
        )

        file.write(

            f"Fruit: "
            f"{fruit_name}\n"
        )

        file.write(
            "Technology: AlexNet\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Image Size: 128x128\n"
        )

        file.write(
            "Batch Size: 32\n"
        )

        file.write(
            "Maximum Epochs: 30\n"
        )

        file.write(
            "EarlyStopping: ON\n\n"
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

            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(

            f"Training Time: "
            f"{training_time / 60:.2f} minutes\n\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(
            "Horizontal Flip\n"
        )

        file.write(
            "Random Rotation 0.08\n"
        )

        file.write(
            "Random Zoom 0.10\n"
        )

        file.write(
            "Random Translation 0.05\n"
        )

        file.write(
            "Random Contrast 0.10\n"
        )


    # ========================================================
    # RUN INFORMATION
    # ========================================================

    run_info_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Run_Information.txt"
    )


    with open(

        run_info_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"Fruit: "
            f"{fruit_name}\n"
        )

        file.write(
            "Technology: AlexNet\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(

            f"Dataset: "
            f"{fruit_dir}\n"
        )

        file.write(

            f"Detected Layout: "
            f"{layout}\n\n"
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
            "Image Size: 128x128\n"
        )

        file.write(
            "Batch Size: 32\n"
        )

        file.write(
            "Maximum Epochs: 30\n"
        )

        file.write(
            "EarlyStopping: ON\n"
        )

        file.write(

            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )


    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    final_model_path = (

        fruit_results
        /
        f"AlexNet_DA_"
        f"{fruit_name}_Final.keras"
    )


    model.save(
        final_model_path
    )


    # ========================================================
    # RESULT
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        f"{fruit_name.upper()} "
        f"ALEXNET DA COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Training   : "
        f"{len(train_paths)}"
    )

    print(
        f"Validation : "
        f"{len(val_paths)}"
    )

    print(
        f"Testing    : "
        f"{len(test_paths)}"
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

    print(
        f"Completed Epochs: "
        f"{epochs_completed}"
    )

    print()
    print(
        "Saved to:"
    )

    print(
        fruit_results.resolve()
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
            best_val_epoch,

        "epochs_completed":
            epochs_completed
    }


# ============================================================
# 16. RUN ALL FIVE FRUITS
# ============================================================

all_results = []

overall_start = time.time()


for fruit_name in FRUITS:

    try:

        result = run_one_fruit(
            fruit_name
        )

    except Exception as error:

        print()
        print(
            "#" * 90
        )

        print(
            f"ERROR WHILE PROCESSING "
            f"{fruit_name.upper()}"
        )

        print(
            "#" * 90
        )

        print(
            repr(error)
        )

        print(
            "The next fruit will be attempted."
        )

        result = {

            "fruit":
                fruit_name,

            "status":
                "FAILED"
        }

    all_results.append(
        result
    )


# ============================================================
# 17. MASTER SUMMARY CSV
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
    /
    "AlexNet_DA_All_Fruits_Summary.csv"
)


summary_df.to_csv(

    summary_csv,

    index=False
)


# ============================================================
# 18. MASTER SUMMARY TXT
# ============================================================

summary_txt = (

    RESULTS_ROOT
    /
    "AlexNet_DA_All_Fruits_Summary.txt"
)


with open(

    summary_txt,

    "w",

    encoding=
        "utf-8"

) as file:

    file.write(
        "ALEXNET - DATA AUGMENTATION\n"
    )

    file.write(
        "STANDARD RESEARCH VERSION\n"
    )

    file.write(
        "=" * 90
        +
        "\n\n"
    )

    file.write(

        f"Dataset Root:\n"
        f"{DATASET_ROOT}\n\n"
    )

    file.write(
        "Technology: AlexNet\n"
    )

    file.write(
        "Mode: DA\n"
    )

    file.write(
        "Image Size: 128x128\n"
    )

    file.write(
        "Batch Size: 32\n"
    )

    file.write(
        "Maximum Epochs: 30\n"
    )

    file.write(
        "EarlyStopping: ON\n\n"
    )


    for result in all_results:

        file.write(

            "-" * 70
            +
            "\n"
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
# 19. FINAL SUMMARY
# ============================================================

print()
print()

print(
    "#" * 90
)

print(
    "# ALEXNET DA - ALL FIVE FRUITS COMPLETE"
)

print(
    "#" * 90
)

print()


for result in all_results:

    if result["status"] == "COMPLETED":

        print(

            f"{result['fruit']:<15}"

            f"Accuracy="

            f"{result['test_accuracy'] * 100:.2f}% "

            f"Loss="

            f"{result['test_loss']:.6f} "

            f"Epochs="

            f"{result['epochs_completed']}"
        )

    else:

        print(

            f"{result['fruit']:<15}"

            f"STATUS="

            f"{result['status']}"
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

print(
    "#" * 90
)

print(
    "# DONE"
)

print(
    "#" * 90
)