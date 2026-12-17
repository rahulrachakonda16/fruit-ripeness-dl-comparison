# ============================================================
# PHASE 2
# VGG16 - ALL 5 FRUITS
# WITH DATA AUGMENTATION (DA)
#
# STANDARD FAST TRANSFER-LEARNING VERSION
#
# Technology:
#   VGG16
#
# Configuration:
#   Input Size              = 128 x 128
#   Pretrained ImageNet     = YES
#   VGG16 Backbone          = FROZEN
#   Classifier Head         = TRAINED
#   Data Augmentation       = ON
#   Epochs                  = EXACTLY 30
#   EarlyStopping           = OFF
#   Batch Size              = 64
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
#
# ============================================================

import os

# Must be set before TensorFlow import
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
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
    Rescaling
)

from tensorflow.keras.applications.vgg16 import (
    VGG16,
    preprocess_input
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

BATCH_SIZE = 64

# EXACTLY 30 EPOCHS
EPOCHS = 30

RANDOM_STATE = 42

# 10% of the existing training portion
# becomes validation data.
VALIDATION_FROM_TRAIN = 0.10

# Used only if class-only folders are found.
TEST_SIZE = 0.20

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 3. RESULTS DIRECTORY
# ============================================================

RESULTS_ROOT = (
    DATASET_ROOT.parent
    / "Fruit_Research_Results"
    / "Phase_2"
    / "VGG16"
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
print("VGG16 DA - GPU CHECK")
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

    print(
        "WARNING: GPU not detected."
    )

    print(
        "Training will use CPU."
    )

print("=" * 90)


# ============================================================
# 6. EXPERIMENT HEADER
# ============================================================

print()
print("#" * 90)
print("# VGG16 - ALL 5 FRUITS")
print("# DATA AUGMENTATION = TRUE")
print("# PRETRAINED IMAGE-NET VGG16")
print("# FROZEN VGG16 BACKBONE")
print("# EXACTLY 30 EPOCHS")
print("# EARLYSTOPPING = OFF")
print("#" * 90)

print()

print(
    "Fruits:"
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
    "Pretrained ImageNet:",
    "YES"
)

print(
    "VGG16 backbone:",
    "FROZEN"
)

print(
    "Classifier:",
    "TRAINED"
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
# 7. IMAGE FILE HELPER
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
# 8. DATASET LAYOUT DETECTION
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
            or
            not test_dir.exists()
        ):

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
            or
            not test_dir.exists()
        ):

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
    # Automatically creates 80:20.
    # --------------------------------------------------------

    valid = True

    for class_name in CLASS_NAMES:

        class_dir = (
            fruit_dir
            / class_name
        )

        if not class_dir.exists():

            valid = False

            break

        if len(
            get_image_files(
                class_dir
            )
        ) == 0:

            valid = False

            break

    if valid:

        return "CLASS_ONLY"


    return "UNKNOWN"


# ============================================================
# 9. COLLECT DATA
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
# 10. IMAGE LOADER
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


# ============================================================
# 11. CREATE DATASET
# ============================================================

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
# 12. DATA AUGMENTATION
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
        "VGG16_Data_Augmentation"
)


# ============================================================
# 13. BUILD PRETRAINED VGG16
# ============================================================

def build_vgg16():

    inputs = Input(

        shape=(

            IMG_HEIGHT,

            IMG_WIDTH,

            3
        ),

        name=
            "VGG16_Input"
    )


    # --------------------------------------------------------
    # Data augmentation
    # --------------------------------------------------------

    x = data_augmentation(

        inputs,

        training=True
    )


    # --------------------------------------------------------
    # VGG16 preprocessing
    #
    # VGG16 preprocess_input:
    # RGB -> BGR and mean subtraction.
    #
    # Implemented directly with TensorFlow operations rather
    # than Lambda, which keeps .keras saving/loading simple.
    # --------------------------------------------------------

    x = x[..., ::-1]

    mean = tf.constant(

        [
            103.939,
            116.779,
            123.68
        ],

        dtype=tf.float32
    )

    x = x - mean


    # --------------------------------------------------------
    # Pretrained ImageNet VGG16
    # --------------------------------------------------------

    base_model = VGG16(

        weights=
            "imagenet",

        include_top=
            False,

        input_shape=(

            IMG_HEIGHT,

            IMG_WIDTH,

            3
        ),

        name=
            "VGG16_ImageNet"
    )


    # --------------------------------------------------------
    # IMPORTANT:
    # Backbone remains frozen for the entire experiment.
    # --------------------------------------------------------

    base_model.trainable = False


    x = base_model(

        x,

        training=False
    )


    # --------------------------------------------------------
    # Classifier head
    # --------------------------------------------------------

    x = GlobalAveragePooling2D(

        name=
            "Global_Average_Pooling"
    )(x)


    x = Dense(

        256,

        activation=
            "relu",

        name=
            "Dense_256"
    )(x)


    x = BatchNormalization(

        name=
            "Batch_Normalization"
    )(x)


    x = Dropout(

        0.5,

        name=
            "Dropout"
    )(x)


    outputs = Dense(

        NUM_CLASSES,

        activation=
            "softmax",

        name=
            "predictions"
    )(x)


    model = Model(

        inputs=
            inputs,

        outputs=
            outputs,

        name=
            "VGG16_DA"
    )


    return model


# ============================================================
# 14. RUN ONE FRUIT
# ============================================================

def run_one_fruit(
    fruit_name
):

    print()
    print()
    print("#" * 90)

    print(
        f"# STARTING VGG16 DA: "
        f"{fruit_name.upper()}"
    )

    print("#" * 90)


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


    # --------------------------------------------------------
    # Check fruit
    # --------------------------------------------------------

    if not fruit_dir.exists():

        print(
            "ERROR: Fruit folder does not exist:"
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
    # COLLECT DATA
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
    # FINAL COUNTS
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
    # CLASS COUNTS
    # ========================================================

    print()
    print(
        "Training class distribution:"
    )

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        count = int(

            np.sum(

                train_labels
                ==
                class_index
            )
        )

        print(

            f"    {class_name:<10}"
            f"{count}"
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
    # BUILD MODEL
    # ========================================================

    print()
    print(
        "Building pretrained ImageNet VGG16..."
    )

    model = build_vgg16()

    model.summary()


    # ========================================================
    # VERIFY FROZEN BACKBONE
    # ========================================================

    trainable_params = (

        np.sum(

            [
                np.prod(
                    variable.shape
                )

                for variable
                in model.trainable_weights
            ]
        )
    )


    non_trainable_params = (

        np.sum(

            [
                np.prod(
                    variable.shape
                )

                for variable
                in model.non_trainable_weights
            ]
        )
    )


    print()
    print(
        "VGG16 backbone: FROZEN"
    )

    print(
        "Trainable parameters:",
        int(trainable_params)
    )

    print(
        "Non-trainable parameters:",
        int(non_trainable_params)
    )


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

        fruit_results
        /
        f"VGG16_DA_"
        f"{fruit_name}_Best.keras"
    )


    final_model_path = (

        fruit_results
        /
        f"VGG16_DA_"
        f"{fruit_name}_Final.keras"
    )


    history_csv_path = (

        fruit_results
        /
        f"VGG16_DA_"
        f"{fruit_name}_History.csv"
    )


    complete_csv_path = (

        fruit_results
        /
        f"VGG16_DA_"
        f"{fruit_name}_Complete_History.csv"
    )


    # ========================================================
    # CALLBACKS
    #
    # IMPORTANT:
    # No EarlyStopping.
    #
    # Exactly 30 epochs will run.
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
    # TRAIN EXACTLY 30 EPOCHS
    # ========================================================

    print()
    print("=" * 90)

    print(
        f"TRAINING VGG16 DA - "
        f"{fruit_name.upper()}"
    )

    print(
        "Pretrained ImageNet VGG16 : YES"
    )

    print(
        "VGG16 Backbone            : FROZEN"
    )

    print(
        "Classifier Head           : TRAINED"
    )

    print(
        "Data Augmentation         : ON"
    )

    print(
        "Epochs                    : EXACTLY 30"
    )

    print(
        "EarlyStopping             : OFF"
    )

    print("=" * 90)


    start_time = time.time()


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
        start_time
    )


    # ========================================================
    # BEST MODEL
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
            "Current model will be used."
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

    probability_batches = []

    label_batches = []


    for images, labels in test_dataset:

        predictions = model.predict(

            images,

            verbose=
                0
        )

        probability_batches.append(
            predictions
        )

        label_batches.append(
            labels.numpy()
        )


    probabilities = np.concatenate(

        probability_batches,

        axis=
            0
    )


    y_true = np.concatenate(

        label_batches,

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


    # There should be exactly 30 because
    # EarlyStopping is intentionally OFF.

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
        f"VGG16_DA_"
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

        f"{fruit_name} Ripeness - VGG16\n"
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
        f"VGG16_DA_"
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

        f"{fruit_name} Ripeness - VGG16\n"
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
        f"VGG16_DA_"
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

        f"{fruit_name} - VGG16\n"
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
        f"VGG16_DA_"
        f"{fruit_name}_Classification_Report.txt"
    )


    with open(

        report_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"VGG16 - "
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
        f"VGG16_DA_"
        f"{fruit_name}_Final_Metrics.txt"
    )


    with open(

        metrics_path,

        "w",

        encoding=
            "utf-8"

    ) as file:

        file.write(

            f"VGG16 - "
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
            f"Fruit: {fruit_name}\n"
        )

        file.write(
            "Technology: VGG16\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Input Size: 128x128\n"
        )

        file.write(
            "Pretrained ImageNet: YES\n"
        )

        file.write(
            "VGG16 Backbone: FROZEN\n"
        )

        file.write(
            "Classifier Head: TRAINED\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(
            "EarlyStopping: OFF\n"
        )

        file.write(
            f"Configured Epochs: "
            f"{EPOCHS}\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n\n"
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
            f"{accuracy * 100:.4f}%\n"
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

        fruit_results
        /
        f"VGG16_DA_"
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
            "Technology: VGG16\n"
        )

        file.write(
            "Mode: DA\n"
        )

        file.write(
            "Dataset Root: "
            f"{DATASET_ROOT}\n"
        )

        file.write(
            f"Dataset Fruit Folder: "
            f"{fruit_dir}\n"
        )

        file.write(
            f"Dataset Layout: "
            f"{detect_layout(fruit_dir)}\n\n"
        )

        file.write(
            "Input Size: 128x128\n"
        )

        file.write(
            "Pretrained ImageNet: YES\n"
        )

        file.write(
            "VGG16 Backbone: FROZEN\n"
        )

        file.write(
            "Classifier Head: TRAINED\n"
        )

        file.write(
            "Data Augmentation: TRUE\n"
        )

        file.write(
            "EarlyStopping: OFF\n"
        )

        file.write(
            "Batch Size: 64\n"
        )

        file.write(
            "Configured Epochs: 30\n"
        )

        file.write(
            f"Completed Epochs: "
            f"{epochs_completed}\n"
        )

        file.write(
            "\nData Augmentation Settings:\n"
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
    # SAVE FINAL MODEL
    # ========================================================

    model.save(

        final_model_path
    )


    # ========================================================
    # FINAL CONSOLE RESULT
    # ========================================================

    print()
    print("=" * 90)

    print(
        f"{fruit_name.upper()} VGG16 DA COMPLETE"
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
        f"Precision      : "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Recall         : "
        f"{recall * 100:.2f}%"
    )

    print(
        f"F1 Score       : "
        f"{f1 * 100:.2f}%"
    )

    print(
        f"Epochs         : "
        f"{epochs_completed}"
    )

    print(
        f"Training Time  : "
        f"{training_time / 60:.2f} minutes"
    )

    print()

    print(
        "Results:"
    )

    print(
        fruit_results.resolve()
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
# 15. RUN ALL FIVE FRUITS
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
            f"FAILED: {fruit}"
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
# 16. MASTER SUMMARY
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
    "VGG16_DA_All_Fruits_Summary.csv"
)


summary_df.to_csv(

    summary_csv,

    index=False
)


# ============================================================
# 17. MASTER SUMMARY TXT
# ============================================================

summary_txt = (

    RESULTS_ROOT
    /
    "VGG16_DA_All_Fruits_Summary.txt"
)


with open(

    summary_txt,

    "w",

    encoding=
        "utf-8"

) as file:

    file.write(
        "VGG16 - DATA AUGMENTATION\n"
    )

    file.write(
        "STANDARD FAST TRANSFER LEARNING VERSION\n"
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
        "Technology: VGG16\n"
    )

    file.write(
        "Mode: DA\n"
    )

    file.write(
        "Input Size: 128x128\n"
    )

    file.write(
        "Pretrained ImageNet: YES\n"
    )

    file.write(
        "VGG16 Backbone: FROZEN\n"
    )

    file.write(
        "Classifier Head: TRAINED\n"
    )

    file.write(
        "Data Augmentation: TRUE\n"
    )

    file.write(
        "Batch Size: 64\n"
    )

    file.write(
        "Epochs: EXACTLY 30\n"
    )

    file.write(
        "EarlyStopping: OFF\n\n"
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

                f"Total Images: "
                f"{result['total_images']}\n"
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

                f"Epochs Completed: "
                f"{result['epochs_completed']}\n"
            )

            file.write(

                f"Training Time: "
                f"{result['training_minutes']:.2f} minutes\n"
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
# 18. FINAL CONSOLE
# ============================================================

print()
print()

print(
    "#" * 90
)

print(
    "# VGG16 DA - ALL FIVE FRUITS COMPLETE"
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
    "Total experiment time:"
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