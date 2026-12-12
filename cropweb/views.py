import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from django import template
from django.core.files.storage import FileSystemStorage
from django.http import HttpResponseRedirect
from django.shortcuts import render
from django.utils.safestring import mark_safe
from PIL import Image

from extra.disease import disease_dic

register = template.Library()

BASE_DIR = Path(__file__).resolve().parent.parent
SAVED_MODEL_DIR = BASE_DIR / "saved_model"

# Load winning crop recommendation model once at startup
_crop_bundle = joblib.load(SAVED_MODEL_DIR / "best_crop_model.joblib")
crop_model = _crop_bundle["model"]
crop_label_encoder = _crop_bundle["label_encoder"]
crop_feature_names = _crop_bundle["feature_names"]

# Load trained MobileNetV3 ONNX model once at startup (falls back to base CNN ONNX if absent)
_mobilenet_onnx = SAVED_MODEL_DIR / "mobilenetv3_disease.onnx"
_mobilenet_meta = SAVED_MODEL_DIR / "mobilenetv3_metadata.json"
_use_mobilenet = _mobilenet_onnx.exists() and _mobilenet_meta.exists()
_disease_onnx_path = _mobilenet_onnx if _use_mobilenet else SAVED_MODEL_DIR / "detect_using_cnn.onnx"

_ort_opts = ort.SessionOptions()
_ort_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
disease_session = ort.InferenceSession(
    str(_disease_onnx_path),
    sess_options=_ort_opts,
    providers=["CPUExecutionProvider"],
)
_disease_input_name = disease_session.get_inputs()[0].name

_BASE_38_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

class_names = (
    json.loads(_mobilenet_meta.read_text())["class_names"]
    if _use_mobilenet
    else _BASE_38_CLASSES
)

supplement_info = pd.read_csv(BASE_DIR / "supplement_info.csv", encoding="cp1252")
disease_info = pd.read_csv(BASE_DIR / "disease_info.csv", encoding="cp1252")
_supplement_by_disease = supplement_info.set_index("disease_name").to_dict("index")


def index(request):
    return render(request, "index.html")


def crop_predict(request):
    if request.method == "POST":
        values = [
            float(request.POST["nitrogen"]),
            float(request.POST["phosphorous"]),
            float(request.POST["pottasium"]),
            float(request.POST["Temperature"]),
            float(request.POST["humidity"]),
            float(request.POST["ph"]),
            float(request.POST["rainfall"]),
        ]
        data = pd.DataFrame([values], columns=crop_feature_names)
        pred_idx = crop_model.predict(data)[0]
        final_prediction = crop_label_encoder.inverse_transform([pred_idx])[0]
        return render(request, "crop-result.html", context={"final": final_prediction})

    return render(request, "crop.html")


def crop_recommend(request):
    return render(request, "crop_recom.html")


def geo_coming(request):
    return render(request, "coming_soon.html")


def predict_image(path):
    with Image.open(path) as img:
        image = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    img_array = np.expand_dims(image, axis=0)
    return disease_session.run(None, {_disease_input_name: img_array})[0]


def disease_detect(request):
    if request.method == "POST":
        if "image" not in request.FILES:
            return HttpResponseRedirect(request.path_info)
        file = request.FILES["image"]
        fs = FileSystemStorage()
        saved_name = fs.save(file.name, file)
        file_path = fs.path(saved_name)
        media_url = fs.url(saved_name)

        pred = predict_image(file_path)
        predc = int(np.argmax(pred[0]))
        predicted_class = class_names[predc]
        prediction = mark_safe(str(disease_dic[predicted_class]))
        supp = _supplement_by_disease.get(predicted_class) or supplement_info.iloc[predc]

        context = {
            "prediction": prediction,
            "MOD": media_url,
            "supplement_name": supp["supplement name"],
            "supplement_image_url": supp["supplement image"],
            "supplement_buy_link": supp["buy link"],
        }
        return render(request, "disease-result.html", context)
    return render(request, "disease.html")


def fertstore(request):
    context = {
        "supplement_image": list(supplement_info["supplement image"]),
        "supplement_name": list(supplement_info["supplement name"]),
        "lengt": list(supplement_info["index"]),
        "disease": list(disease_info["disease_name"]),
        "buy": list(supplement_info["buy link"]),
    }
    return render(request, "store.html", context)
