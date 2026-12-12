import io
import shutil
import sys
import tempfile

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image

from cropweb import views
from extra.disease import disease_dic


class GrowsmartMLTests(TestCase):
    def setUp(self):
        self._tmp_media = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp_media, ignore_errors=True)

    def test_no_tensorflow_loaded_in_serving(self):
        self.assertNotIn("tensorflow", sys.modules)

    def test_mobilenetv3_onnx_is_active_with_15_classes(self):
        self.assertEqual(views._disease_onnx_path.name, "mobilenetv3_disease.onnx")
        self.assertEqual(len(views.class_names), 15)

    def test_all_disease_classes_exist_in_dictionary_and_supplements(self):
        missing_dic = [c for c in views.class_names if c not in disease_dic]
        missing_supp = [c for c in views.class_names if c not in views._supplement_by_disease]
        self.assertEqual(missing_dic, [])
        self.assertEqual(missing_supp, [])

    def test_crop_predict_endpoint(self):
        resp = self.client.post(
            "/recomdata",
            {
                "nitrogen": 90,
                "phosphorous": 42,
                "pottasium": 43,
                "Temperature": 21.0,
                "humidity": 82.0,
                "ph": 6.5,
                "rainfall": 203.0,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.context["final"], "rice")

    def test_disease_detect_endpoint_onnx(self):
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), color=(34, 139, 34)).save(buf, format="JPEG")
        upload = SimpleUploadedFile("leaf.jpg", buf.getvalue(), content_type="image/jpeg")
        with override_settings(MEDIA_ROOT=self._tmp_media):
            resp = self.client.post("/detect", {"image": upload})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("prediction", resp.context)
        self.assertTrue(resp.context["supplement_name"])
