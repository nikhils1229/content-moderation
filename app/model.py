"""
Toxicity classifier used by the API.

It loads a DistilBERT model that we fine-tuned on the Jigsaw toxic comment data
(see train.py). For fast inference the model is exported to ONNX and quantized to
int8 the first time it is needed. Each input text gets six independent scores,
one per toxicity label.

There is no fake/random output here. If the fine-tuned model is missing, the
class raises a clear error telling you to run train.py first.
"""

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

APP_DIR = Path(__file__).resolve().parent

# The six Jigsaw toxicity labels, in the same order train.py uses.
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


class ToxicityClassifier:
    def __init__(self, model_dir=None):
        # Folder holding the fine-tuned model (created by train.py).
        self.model_dir = Path(model_dir) if model_dir else (APP_DIR / "model")
        self.onnx_path = str(APP_DIR / "model.onnx")
        self.quant_onnx_path = str(APP_DIR / "model_quant.onnx")
        self.labels = LABELS

        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"No fine-tuned model found in {self.model_dir}. "
                f"Run train.py to create it before starting the API."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        # Build the quantized ONNX model once, then reuse it.
        if not os.path.exists(self.quant_onnx_path):
            if not os.path.exists(self.onnx_path):
                self._export_to_onnx()
            self._quantize_onnx()

        self.session = ort.InferenceSession(self.quant_onnx_path)

    def _export_to_onnx(self):
        """Convert the fine-tuned PyTorch model to ONNX so ONNX Runtime can use it."""
        import torch
        from transformers import AutoModelForSequenceClassification

        print(f"Exporting model from {self.model_dir} to ONNX...")
        model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), attn_implementation="eager")
        model.eval()

        dummy = self.tokenizer("dummy text", return_tensors="pt")
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            self.onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
        )
        print("ONNX export done.")

    def _quantize_onnx(self):
        """Shrink the ONNX model to int8 weights so it runs faster and lighter."""
        print(f"Quantizing ONNX model to {self.quant_onnx_path}...")
        import onnx
        from onnxruntime.quantization import quantize_dynamic, QuantType

        model = onnx.load(self.onnx_path)

        # Drop initializer entries from value_info and input. Without this the
        # quantizer can throw a shape inference error on some opsets.
        init_names = {init.name for init in model.graph.initializer}
        keep_value_info = [vi for vi in model.graph.value_info if vi.name not in init_names]
        model.graph.ClearField("value_info")
        model.graph.value_info.extend(keep_value_info)
        keep_input = [inp for inp in model.graph.input if inp.name not in init_names]
        model.graph.ClearField("input")
        model.graph.input.extend(keep_input)

        cleaned_path = self.onnx_path.replace(".onnx", "_cleaned.onnx")
        onnx.save(model, cleaned_path)

        quantize_dynamic(
            model_input=cleaned_path,
            model_output=self.quant_onnx_path,
            weight_type=QuantType.QInt8,
        )
        print("Quantization done.")

        if os.path.exists(cleaned_path):
            os.remove(cleaned_path)

    def predict(self, text):
        """Return a toxicity score (0 to 1) for each of the six labels plus latency."""
        inputs = self.tokenizer(text, return_tensors="np", padding=True, truncation=True)
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }

        start = time.time()
        outputs = self.session.run(None, ort_inputs)
        latency_ms = (time.time() - start) * 1000

        logits = outputs[0][0]
        # Multi-label setup: each label is independent, so sigmoid each logit.
        scores = 1 / (1 + np.exp(-logits))

        result = {label: float(scores[i]) for i, label in enumerate(self.labels)}
        result["latency_ms"] = latency_ms
        return result


if __name__ == "__main__":
    classifier = ToxicityClassifier()
    print(classifier.predict("I love this project!"))
