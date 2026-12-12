"""Train a lightweight MobileNetV3 model for PlantDisease classification.

Supports either:
  1. Single directory with automatic 80/20 train/val split:
       python ml/train_disease_mobilenetv3.py --data-dir data/plantdisease/PlantVillage/PlantVillage
  2. Pre-split --train-dir and --val-dir directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent

# Maps Kaggle emmarex/plantdisease folder names to canonical disease_dic / supplement_info keys
FOLDER_TO_CANONICAL = {
    "Pepper__bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "Pepper__bell___healthy": "Pepper,_bell___healthy",
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___healthy",
    "Tomato_Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_Early_blight": "Tomato___Early_blight",
    "Tomato_Late_blight": "Tomato___Late_blight",
    "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato__Target_Spot": "Tomato___Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_healthy": "Tomato___healthy",
}


def build_mobilenetv3(
    num_classes: int,
    img_size: int = 224,
    variant: str = "small",
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV3 classifier expecting [0, 1] float32 RGB inputs."""
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="image_input")
    # Keep [0, 1] input contract consistent with base CNN; MobileNetV3 rescales [0, 255] internally.
    x = tf.keras.layers.Rescaling(255.0, name="scale_to_255")(inputs)

    backbone_cls = (
        tf.keras.applications.MobileNetV3Small
        if variant == "small"
        else tf.keras.applications.MobileNetV3Large
    )
    backbone = backbone_cls(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights=weights,
        include_preprocessing=True,
    )
    backbone.trainable = False

    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"mobilenetv3_{variant}_disease"), backbone


def load_datasets(args: argparse.Namespace) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    if args.data_dir:
        train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
            args.data_dir,
            validation_split=args.val_split,
            subset="both",
            seed=args.seed,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            label_mode="categorical",
        )
        raw_classes = list(train_ds.class_names)
    elif args.train_dir and args.val_dir:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            args.train_dir,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            label_mode="categorical",
            shuffle=True,
            seed=args.seed,
        )
        raw_classes = list(train_ds.class_names)
        val_ds = tf.keras.utils.image_dataset_from_directory(
            args.val_dir,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            label_mode="categorical",
            class_names=raw_classes,
            shuffle=False,
        )
    else:
        raise SystemExit("Provide --data-dir (or both --train-dir and --val-dir).")

    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ]
    )
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (augment(rescale(x), training=True), y), num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=autotune).prefetch(autotune)
    return train_ds, val_ds, raw_classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3 for PlantDisease detection.")
    parser.add_argument("--data-dir", type=Path, help="Single dataset folder (split via --val-split)")
    parser.add_argument("--train-dir", type=Path, help="Pre-split train directory")
    parser.add_argument("--val-dir", type=Path, help="Pre-split val directory")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--variant", choices=["small", "large"], default="small")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--fine-tune-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "saved_model")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, raw_classes = load_datasets(args)
    canonical_classes = [FOLDER_TO_CANONICAL.get(c, c) for c in raw_classes]

    model, backbone = build_mobilenetv3(
        num_classes=len(canonical_classes),
        img_size=args.img_size,
        variant=args.variant,
        weights="imagenet",
    )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1, min_lr=1e-6),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    ]

    # Stage 1: Train classification head
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print(f"Stage 1: Training MobileNetV3-{args.variant} head on {len(canonical_classes)} classes...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Stage 2: Fine-tune top 30% of backbone
    if args.fine_tune_epochs > 0:
        backbone.trainable = True
        freeze_until = int(len(backbone.layers) * 0.7)
        for layer in backbone.layers[:freeze_until]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(f"Stage 2: Fine-tuning top 30% of MobileNetV3-{args.variant} backbone...")
        model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    out_path = args.out_dir / "mobilenetv3_disease.keras"
    model.save(out_path)

    meta = {
        "model_name": f"MobileNetV3-{args.variant.capitalize()}",
        "trained_on_plantvillage": True,
        "val_loss": round(float(val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "input_size": [args.img_size, args.img_size, 3],
        "input_range": [0.0, 1.0],
        "num_classes": len(canonical_classes),
        "raw_folder_names": raw_classes,
        "class_names": canonical_classes,
    }
    meta_path = args.out_dir / "mobilenetv3_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\nSaved trained model -> {out_path} (val_loss={val_loss:.4f}, val_acc={val_acc:.4f})")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
