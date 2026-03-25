from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


@dataclass
class VLMResult:
    answer: str
    detects_fire_or_smoke: bool


class SmolVLM:
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        yes_tokens: list[str] | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if dtype == "float16":
            torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        else:
            torch_dtype = torch.float32

        self.torch_dtype = torch_dtype
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": 512}
        self.processor.image_processor.max_image_size = {"longest_edge": 512}
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()
        self.yes_tokens = [s.lower() for s in (yes_tokens or ["yes", "fire", "smoke"])]

    @staticmethod
    def _detect_binary_answer(answer: str) -> bool:
        tokens = re.findall(r"\b[a-z]+\b", answer.lower())
        if not tokens:
            return False
        if tokens[0] == "yes":
            return True
        if tokens[0] == "no":
            return False
        if "yes" in tokens and "no" not in tokens:
            return True
        if "no" in tokens and "yes" not in tokens:
            return False
        return any(tok in {"fire", "smoke"} for tok in tokens)

    def infer_fire_or_smoke(self, frame_bgr: np.ndarray, prompt: str) -> VLMResult:
        image = Image.fromarray(frame_bgr[:, :, ::-1])
        prompt_text = f"<image>{prompt}"
        inputs = self.processor(
            text=prompt_text,
            images=[[image]],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None and pixel_values.dtype != self.torch_dtype:
            inputs["pixel_values"] = pixel_values.to(dtype=self.torch_dtype)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[1]
        trimmed_ids = generated_ids[:, prompt_len:]
        answer = self.processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0].strip()
        detected = self._detect_binary_answer(answer)
        return VLMResult(answer=answer, detects_fire_or_smoke=detected)
