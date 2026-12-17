# ============================================================
# PHASE 2
# GoogLeNet - ALL 5 FRUITS
# WITH DATA AUGMENTATION (DA)
#
# STANDARD FAST VERSION
#
# Technology              = GoogLeNet
# Input                   = 128 x 128
# Data Augmentation       = ON
# Epochs                  = EXACTLY 30
# EarlyStopping           = OFF
# Batch Size              = 64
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
# Output per fruit:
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
# ============================================================

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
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
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    Concatenate
)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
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

IMG_HEIGHT = 128
IMG_WIDTH = 128

BATCH_SIZE = 64

EPOCHS = 30

RANDOM_STATE = 42

VALIDATION_FROM_TRAIN = 0.10

TEST_SIZE = 0.20

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 2. RESULTS DIRECTORY
# ============================================================

RESULTS_ROOT = (
    DATASET_ROOT.parent
    / "Fruit_Research_Results"
    / "Phase_2"
    / "GoogLeNet"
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
print("GOOGLENET DA - GPU CHECK")
print("=" * 90)

print(
    "TensorFlow:",
    tf.__version__
)

GPUS = tf.config.list_physical_devices(
    "GPU"
)

if GPUS:

    print(
        "GPU detected:"
    )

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

    except RuntimeError as error:

        print(
            "GPU configuration warning:"
        )

        print(
            error
        )

else:

    print(
        "WARNING: GPU not detected."
    )

    print(
        "Training will use CPU."
    )

print("=" * 90)


# ============================================================
# 5. EXPERIMENT HEADER
# ============================================================

print()
print("#" * 90)
print("# GOOGLENET - ALL 5 FRUITS")
print("# DATA AUGMENTATION = TRUE")
print("# EXACTLY 30 EPOCHS")
print("# EARLYSTOPPING = OFF")
print("#" * 90)

print()

for number, fruit in enumerate(
    FRUITS,
    start=1
):

    print(
        f"    {number}. {fruit}"
    )

print()

print(
    "Dataset:",
    DATASET_ROOT
)

print(
    "Classes:",
    CLASS_NAMES
)

print(
    "Input:",
    f"{IMG_WIDTH} x {IMG_HEIGHT}"
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Epochs:",
    EPOCHS
)

print(
    "Data augmentation:",
    "TRUE"
)

print(
    "EarlyStopping:",
    "OFF"
)

print(
    "Results:",
    RESULTS_ROOT
)

print("#" * 90)


# ============================================================
# 6. IMAGE FILE HELPER
# ============================================================

def get_image_files(
    folder
):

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
# 7. DATASET LAYOUT DETECTION
# ============================================================

def detect_layout(
    fruit_dir
):

    # --------------------------------------------------------
    # Layout A:
    #
    # Fruit/
    #   Ripe/
    #       Train/
    #       Test/
    # --------------------------------------------------------

    valid = True

    for class_name in CLASS_NAMES:

        if not (
            fruit_dir
            / class_name
            / "Train"
        ).exists():

            valid = False
            break

        if not (
            fruit_dir
            / class_name
            / "Test"
        ).exists():

            valid = False
            break

    if valid:

        return "CLASS_THEN_SPLIT"


    # --------------------------------------------------------
    # Layout B:
    #
    # Fruit/
    #   Train/
    #       Ripe/
    #       Unripe/
    #       Rotten/
    #
    #   Test/
    #       Ripe/
    #       Unripe/
    #       Rotten/
    # --------------------------------------------------------

    valid = True

    for class_name in CLASS_NAMES:

        if not (
            fruit_dir
            / "Train"
            / class_name
        ).exists():

            valid = False
            break

        if not (
            fruit_dir
            / "Test"
            / class_name
        ).exists():

            valid = False
            break

    if valid:

        return "SPLIT_THEN_CLASS"


    # --------------------------------------------------------
    # Layout C:
    #
    # Fruit/
    #   Ripe/
    #   Unripe/
    #   Rotten/
    #
    # Automatically split 80:20.
    # --------------------------------------------------------

    valid = True

    for class_name in CLASS_NAMES:

        folder = (
            fruit_dir
            / class_name
        )

        if not folder.exists():

            valid = False
            break

        if len(
            get_image_files(
                folder
            )
        ) == 0:

            valid = False
            break

    if valid:

        return "CLASS_ONLY"


    return "UNKNOWN"


# ============================================================
# 8. COLLECT DATA
# ============================================================

def collect_data(
    fruit_dir
):

    layout = detect_layout(
        fruit_dir
    )

    train_paths = []
    train_labels = []

    test_paths = []
    test_labels = []


    # --------------------------------------------------------
    # Layout A
    # --------------------------------------------------------

    if layout == "CLASS_THEN_SPLIT":

        for class_index, class_name in enumerate(
            CLASS_NAMES
        ):

            train_files = get_image_files(

                fruit_dir
                / class_name
                / "Train"
            )

            test_files = get_image_files(

                fruit_dir
                / class_name
                / "Test"
            )

            print(

                f"{class_name:<10}"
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


    # --------------------------------------------------------
    # Layout B
    # --------------------------------------------------------

    elif layout == "SPLIT_THEN_CLASS":

        for class_index, class_name in enumerate(
            CLASS_NAMES
        ):

            train_files = get_image_files(

                fruit_dir
                / "Train"
                / class_name
            )

            test_files = get_image_files(

                fruit_dir
                / "Test"
                / class_name
            )

            print(

                f"{class_name:<10}"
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


    # --------------------------------------------------------
    # Layout C
    # --------------------------------------------------------

    elif layout == "CLASS_ONLY":

        all_paths = []
        all_labels = []

        for class_index, class_name in enumerate(
            CLASS_NAMES
        ):

            files = get_image_files(

                fruit_dir
                / class_name
            )

            print(

                f"{class_name:<10}"
                f"Total={len(files)}"
            )

            for path in files:

                all_paths.append(
                    str(path)
                )

                all_labels.append(
                    class_index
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


    else:

        raise ValueError(

            f"Unknown dataset structure: "
            f"{fruit_dir}"
        )


    # --------------------------------------------------------
    # Convert arrays
    # --------------------------------------------------------

    train_paths = np.array(
        train_paths
    )

    train_labels = np.array(
        train_labels,
        dtype=np.int32
    )

    test_paths = np.array(
        test_paths
    )

    test_labels = np.array(
        test_labels,
        dtype=np.int32
    )


    # --------------------------------------------------------
    # Validation split
    # --------------------------------------------------------

    (
        train_paths,
        val_paths,
        train_labels,
        val_labels
    ) = train_test_split(

        train_paths,

        train_labels,

        test_size=
            VALIDATION_FROM_TRAIN,

        random_state=
            RANDOM_STATE,

        stratify=
            train_labels
    )


    return (

        train_paths,
        train_labels,

        val_paths,
        val_labels,

        test_paths,
        test_labels
    )


# ============================================================
# 9. IMAGE LOADER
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

            buffer_size=
                len(paths),

            seed=
                RANDOM_STATE,

            reshuffle_each_iteration=
                True
        )


    dataset = dataset.map(

        load_image,

        num_parallel_calls=
            tf.data.AUTOTUNE
    )


    dataset = dataset.batch(

        BATCH_SIZE,

        drop_remainder=False
    )


    dataset = dataset.prefetch(

        tf.data.AUTOTUNE
    )


    return dataset


# ============================================================
# 10. DATA AUGMENTATION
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
        "GoogLeNet_Data_Augmentation"
)


# ============================================================
# 11. INCEPTION MODULE
# ============================================================

def inception_module(

    x,

    filters_1x1,

    filters_3x3_reduce,

    filters_3x3,

    filters_5x5_reduce,

    filters_5x5,

    filters_pool_proj

):

    # --------------------------------------------------------
    # 1x1 branch
    # --------------------------------------------------------

    branch1 = Conv2D(

        filters_1x1,

        (1, 1),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    branch1 = BatchNormalization()(
        branch1
    )


    # --------------------------------------------------------
    # 3x3 branch
    # --------------------------------------------------------

    branch2 = Conv2D(

        filters_3x3_reduce,

        (1, 1),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    branch2 = BatchNormalization()(
        branch2
    )

    branch2 = Conv2D(

        filters_3x3,

        (3, 3),

        padding=
            "same",

        activation=
            "relu"
    )(branch2)

    branch2 = BatchNormalization()(
        branch2
    )


    # --------------------------------------------------------
    # 5x5 branch
    # --------------------------------------------------------

    branch3 = Conv2D(

        filters_5x5_reduce,

        (1, 1),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    branch3 = BatchNormalization()(
        branch3
    )

    branch3 = Conv2D(

        filters_5x5,

        (5, 5),

        padding=
            "same",

        activation=
            "relu"
    )(branch3)

    branch3 = BatchNormalization()(
        branch3
    )


    # --------------------------------------------------------
    # Pooling branch
    # --------------------------------------------------------

    branch4 = MaxPooling2D(

        (3, 3),

        strides=(1, 1),

        padding=
            "same"
    )(x)

    branch4 = Conv2D(

        filters_pool_proj,

        (1, 1),

        padding=
            "same",

        activation=
            "relu"
    )(branch4)

    branch4 = BatchNormalization()(
        branch4
    )


    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    return Concatenate(
        axis=-1
    )(

        [
            branch1,
            branch2,
            branch3,
            branch4
        ]
    )


# ============================================================
# 12. BUILD GOOGLENET
# ============================================================

def build_googlenet():

    inputs = Input(

        shape=(

            IMG_HEIGHT,
            IMG_WIDTH,
            3
        ),

        name=
            "GoogLeNet_Input"
    )


    # ========================================================
    # DATA AUGMENTATION
    # ========================================================

    x = data_augmentation(

        inputs,

        training=True
    )


    # ========================================================
    # INITIAL LAYERS
    # ========================================================

    x = Conv2D(

        64,

        (7, 7),

        strides=(2, 2),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    x = BatchNormalization()(
        x
    )


    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        padding=
            "same"
    )(x)


    x = Conv2D(

        64,

        (1, 1),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    x = BatchNormalization()(
        x
    )


    x = Conv2D(

        192,

        (3, 3),

        padding=
            "same",

        activation=
            "relu"
    )(x)

    x = BatchNormalization()(
        x
    )


    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        padding=
            "same"
    )(x)


    # ========================================================
    # INCEPTION 3
    # ========================================================

    x = inception_module(

        x,

        64,

        96,

        128,

        16,

        32,

        32
    )


    x = inception_module(

        x,

        128,

        128,

        192,

        32,

        96,

        64
    )


    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        padding=
            "same"
    )(x)


    # ========================================================
    # INCEPTION 4
    # ========================================================

    x = inception_module(

        x,

        192,

        96,

        208,

        16,

        48,

        64
    )


    x = inception_module(

        x,

        160,

        112,

        224,

        24,

        64,

        64
    )


    x = inception_module(

        x,

        128,

        128,

        256,

        24,

        64,

        64
    )


    x = inception_module(

        x,

        112,

        144,

        288,

        32,

        64,

        64
    )


    x = inception_module(

        x,

        256,

        160,

        320,

        32,

        128,

        128
    )


    x = MaxPooling2D(

        (3, 3),

        strides=(2, 2),

        padding=
            "same"
    )(x)


    # ========================================================
    # INCEPTION 5
    # ========================================================

    x = inception_module(

        x,

        256,

        160,

        320,

        32,

        128,

        128
    )


    x = inception_module(

        x,

        384,

        192,

        384,

        48,

        128,

        128
    )


    # ========================================================
    # CLASSIFIER
    # ========================================================

    x = GlobalAveragePooling2D(

        name=
            "Global_Average_Pooling"
    )(x)


    x = Dropout(

        0.4

    )(x)


    x = Dense(

        256,

        activation=
            "relu"
    )(x)


    x = BatchNormalization()(
        x
    )


    x = Dropout(

        0.4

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
            "GoogLeNet_DA"
    )


# ============================================================
# 13. RUN ONE FRUIT
# ============================================================

def run_one_fruit(
    fruit_name
):

    print()
    print()
    print(
        "#" * 90
    )

    print(

        f"# STARTING GOOGLENET DA: "
        f"{fruit_name.upper()}"
    )

    print(
        "#" * 90
    )


    fruit_dir = (

        DATASET_ROOT
        /
        fruit_name
    )


    result_dir = (

        RESULTS_ROOT
        /
        fruit_name
    )


    result_dir.mkdir(

        parents=True,

        exist_ok=True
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
    # DATA
    # ========================================================

    (
        train_paths,
        train_labels,

        val_paths,
        val_labels,

        test_paths,
        test_labels

    ) = collect_data(

        fruit_dir
    )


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
    # DATASETS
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
    # MODEL
    # ========================================================

    print()
    print(
        "Building GoogLeNet..."
    )

    model = build_googlenet()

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
        ],

        steps_per_execution=
            8
    )


    # ========================================================
    # OUTPUT FILES
    # ========================================================

    best_model_path = (

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Best.keras"
    )


    final_model_path = (

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Final.keras"
    )


    history_csv_path = (

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_History.csv"
    )


    complete_csv_path = (

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Complete_History.csv"
    )


    # ========================================================
    # CALLBACKS
    # ========================================================

    callbacks = [

        ModelCheckpoint(

            filepath=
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


        CSVLogger(

            filename=
                history_csv_path,

            append=
                False
        )
    ]


    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("=" * 90)

    print(

        f"TRAINING GOOGLENET DA: "
        f"{fruit_name.upper()}"
    )

    print(
        "Data Augmentation: TRUE"
    )

    print(
        "Epochs: EXACTLY 30"
    )

    print(
        "EarlyStopping: OFF"
    )

    print("=" * 90)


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
    # EVALUATION
    # ========================================================

    val_loss, val_accuracy = (

        model.evaluate(

            val_dataset,

            verbose=
                0
        )
    )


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

    probabilities_list = []

    labels_list = []


    for images, labels in test_dataset:

        batch_probabilities = model.predict(

            images,

            verbose=
                0
        )

        probabilities_list.append(

            batch_probabilities
        )

        labels_list.append(

            labels.numpy()
        )


    probabilities = np.concatenate(

        probabilities_list,

        axis=
            0
    )


    y_true = np.concatenate(

        labels_list,

        axis=
            0
    )


    y_pred = np.argmax(

        probabilities,

        axis=
            1
    )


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

        f"{fruit_name} Ripeness - GoogLeNet\n"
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

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Accuracy.png",

        dpi=
            300,

        bbox_inches=
            "tight"
    )


    plt.close()


    # ========================================================
    # LOSS PNG
    # ========================================================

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

        f"{fruit_name} Ripeness - GoogLeNet\n"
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

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Loss.png",

        dpi=
            300,

        bbox_inches=
            "tight"
    )


    plt.close()


    # ========================================================
    # CONFUSION MATRIX PNG
    # ========================================================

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

        f"{fruit_name} - GoogLeNet\n"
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

                    if cm[i, j] > threshold

                    else "black"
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

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Confusion_Matrix.png",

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

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Classification_Report.txt"
    )


    with open(

        report_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"GoogLeNet - "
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

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Final_Metrics.txt"
    )


    with open(

        metrics_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"GoogLeNet - "
            f"{fruit_name}\n"
        )

        file.write(
            "WITH DATA AUGMENTATION\n"
        )

        file.write(
            "=" * 70
            +
            "\n\n"
        )

        file.write(
            f"Technology: GoogLeNet\n"
        )

        file.write(
            f"Mode: DA\n"
        )

        file.write(
            f"Input Size: 128x128\n"
        )

        file.write(
            f"Batch Size: 64\n"
        )

        file.write(
            f"Data Augmentation: TRUE\n"
        )

        file.write(
            f"Configured Epochs: 30\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(
            f"EarlyStopping: OFF\n\n"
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
            f"Validation Accuracy: "
            f"{val_accuracy * 100:.4f}%\n"
        )

        file.write(
            f"Validation Loss: "
            f"{val_loss:.6f}\n\n"
        )

        file.write(
            f"Test Accuracy: "
            f"{accuracy * 100:.4f}%\n"
        )

        file.write(
            f"Test Loss: "
            f"{test_loss:.6f}\n"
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
            f"{f1 * 100:.4f}%\n\n"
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
            f"Training Time: "
            f"{training_time / 60:.2f} minutes\n"
        )


    # ========================================================
    # RUN INFORMATION
    # ========================================================

    run_info_path = (

        result_dir
        /
        f"GoogLeNet_DA_"
        f"{fruit_name}_Run_Information.txt"
    )


    with open(

        run_info_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(
            f"Fruit: {fruit_name}\n"
        )

        file.write(
            "Technology: GoogLeNet\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(
            f"Dataset Root: "
            f"{DATASET_ROOT}\n"
        )

        file.write(
            f"Fruit Folder: "
            f"{fruit_dir}\n"
        )

        file.write(
            f"Dataset Layout: "
            f"{detect_layout(fruit_dir)}\n"
        )

        file.write(
            "Input Size: 128x128\n"
        )

        file.write(
            "Batch Size: 64\n"
        )

        file.write(
            "Configured Epochs: 30\n"
        )

        file.write(
            "EarlyStopping: OFF\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(
            "\nAugmentation:\n"
        )

        file.write(
            "Horizontal Flip\n"
        )

        file.write(
            "Random Rotation: 0.08\n"
        )

        file.write(
            "Random Zoom: 0.10\n"
        )

        file.write(
            "Random Translation: 0.05\n"
        )

        file.write(
            "Random Contrast: 0.10\n"
        )

        file.write(
            "\nDataset Counts:\n"
        )

        file.write(
            f"Training: {len(train_paths)}\n"
        )

        file.write(
            f"Validation: {len(val_paths)}\n"
        )

        file.write(
            f"Testing: {len(test_paths)}\n"
        )

        file.write(
            f"Total: {total_images}\n"
        )


    # ========================================================
    # FINAL MODEL
    # ========================================================

    model.save(

        final_model_path
    )


    # ========================================================
    # RESULT
    # ========================================================

    print()
    print("=" * 90)

    print(
        f"{fruit_name.upper()} GOOGLENET DA COMPLETE"
    )

    print("=" * 90)

    print(
        f"Test Accuracy : "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Test Loss     : "
        f"{test_loss:.6f}"
    )

    print(
        f"Precision     : "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Recall        : "
        f"{recall * 100:.2f}%"
    )

    print(
        f"F1 Score      : "
        f"{f1 * 100:.2f}%"
    )

    print(
        f"Epochs        : "
        f"{epochs_completed}"
    )

    print(
        f"Time          : "
        f"{training_time / 60:.2f} minutes"
    )

    print()

    print(
        "Results:"
    )

    print(
        result_dir.resolve()
    )


    # Cleanup

    del model
    del train_dataset
    del val_dataset
    del test_dataset

    gc.collect()

    tf.keras.backend.clear_session()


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

        "total_images":
            total_images,

        "test_accuracy":
            accuracy,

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
            epochs_completed,

        "training_minutes":
            training_time / 60
    }


# ============================================================
# 14. RUN ALL FIVE FRUITS
# ============================================================

all_results = []

overall_start = time.time()


for fruit in FRUITS:

    try:

        result = run_one_fruit(
            fruit
        )

    except Exception as error:

        print()
        print(
            "#" * 90
        )

        print(
            f"ERROR WHILE PROCESSING "
            f"{fruit.upper()}"
        )

        print(
            repr(error)
        )

        print(
            "#" * 90
        )

        result = {

            "fruit":
                fruit,

            "status":
                "FAILED",

            "error":
                str(error)
        }

    all_results.append(
        result
    )


# ============================================================
# 15. MASTER SUMMARY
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
    "GoogLeNet_DA_All_Fruits_Summary.csv"
)


summary_df.to_csv(

    summary_csv,

    index=False
)


# ============================================================
# 16. MASTER TXT
# ============================================================

summary_txt = (

    RESULTS_ROOT
    /
    "GoogLeNet_DA_All_Fruits_Summary.txt"
)


with open(

    summary_txt,

    "w",

    encoding=
        "utf-8"

) as file:

    file.write(
        "GOOGLENET - DATA AUGMENTATION\n"
    )

    file.write(
        "STANDARD VERSION\n"
    )

    file.write(
        "=" * 90
        +
        "\n\n"
    )

    file.write(
        f"Dataset Root: "
        f"{DATASET_ROOT}\n"
    )

    file.write(
        "Input Size: 128x128\n"
    )

    file.write(
        "Batch Size: 64\n"
    )

    file.write(
        "Epochs: EXACTLY 30\n"
    )

    file.write(
        "EarlyStopping: OFF\n"
    )

    file.write(
        "Data Augmentation: TRUE\n\n"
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

                f"Completed Epochs: "
                f"{result['epochs_completed']}\n"
            )

            file.write(

                f"Training Minutes: "
                f"{result['training_minutes']:.2f}\n"
            )

        else:

            file.write(

                f"Error: "
                f"{result.get('error', '')}\n"
            )

        file.write(
            "\n"
        )


# ============================================================
# 17. FINAL CONSOLE
# ============================================================

print()
print()

print(
    "#" * 90
)

print(
    "# GOOGLENET DA - ALL FIVE FRUITS COMPLETE"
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
    "Total time:"
)

print(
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