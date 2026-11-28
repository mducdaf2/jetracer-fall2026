"""ONNX Runtime inference with automatic execution-provider fallback.

Tries TensorRT -> CUDA -> CPU by default (configurable). If a preferred
provider is not compiled into the installed onnxruntime build, it is skipped.
"""
from common.preprocess import preprocess_for_inference


class OnnxRunner(object):
    def __init__(self, onnx_path, providers=None, image_size=224, bgr_to_rgb=False):
        import onnxruntime as ort

        requested = list(providers or ["TensorrtExecutionProvider",
                                       "TensorRTExecutionProvider",
                                       "CUDAExecutionProvider",
                                       "CPUExecutionProvider"])
        available = set(ort.get_available_providers())
        self.providers = [p for p in requested if p in available]
        if not self.providers:
            self.providers = ["CPUExecutionProvider"]

        try:
            self.session = ort.InferenceSession(str(onnx_path), providers=self.providers)
        except TypeError:  # very old onnxruntime builds
            self.session = ort.InferenceSession(str(onnx_path), ort.SessionOptions())
            self.providers = self.session.get_providers()

        self.image_size = int(image_size)
        self.bgr_to_rgb = bool(bgr_to_rgb)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_raw(self, image):
        """BGR frame -> raw model output as a numpy array."""
        tensor = preprocess_for_inference(image, self.image_size, self.bgr_to_rgb)
        return self.session.run([self.output_name],
                                {self.input_name: tensor.cpu().numpy()})[0]

    def predict(self, image):
        """BGR frame -> (x, y) normalised in [-1, 1] for the first category."""
        output = self.predict_raw(image).reshape(-1)
        return float(output[0]), float(output[1])
