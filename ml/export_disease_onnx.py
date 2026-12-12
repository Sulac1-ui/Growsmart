"""Export a Keras (.h5 / .keras) disease detection model to ONNX and verify output parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx


def export_keras_to_onnx(
    keras_path: Path,
    onnx_path: Path,
    height: int = 224,
    width: int = 224,
    opset: int = 13,
) -> float:
    tf.config.set_visible_devices([], "GPU")

    model = tf.keras.models.load_model(keras_path, compile=False)
    input_spec = (tf.TensorSpec((None, height, width, 3), tf.float32, name="image_input"),)

    # Wrap in a tf.function for reliable conversion across Keras 2 (.h5) and Keras 3 (.keras)
    @tf.function(input_signature=input_spec)
    def serving_fn(x):
        return model(x, training=False)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_function(
        serving_fn,
        input_signature=input_spec,
        opset=opset,
        output_path=str(onnx_path),
    )

    # Verify numerical parity on deterministic random [0, 1] input
    rng = np.random.default_rng(42)
    sample = rng.random((1, height, width, 3), dtype=np.float32)

    tf_out = model(sample, training=False).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {input_name: sample})[0]

    max_diff = float(np.max(np.abs(tf_out - onnx_out)))
    keras_mb = keras_path.stat().st_size / (1024 * 1024)
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported {keras_path.name} ({keras_mb:.2f} MB) -> {onnx_path.name} ({onnx_mb:.2f} MB)")
    print(f"Max abs diff (TF vs ONNX): {max_diff:.3e}")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Keras disease model to ONNX.")
    parser.add_argument("--keras-model", type=Path, required=True)
    parser.add_argument("--onnx-model", type=Path, required=True)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    export_keras_to_onnx(
        keras_path=args.keras_model,
        onnx_path=args.onnx_model,
        height=args.height,
        width=args.width,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
