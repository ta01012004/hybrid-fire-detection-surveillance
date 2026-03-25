from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


@dataclass
class VLMResult:
    answer: str
    detects_fire_or_smoke: bool


class FlorenceVLM:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "float16",
        yes_tokens: list[str] | None = None,
        local_files_only: bool = False,
    ):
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
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()
        self.yes_tokens = [s.lower() for s in (yes_tokens or ["yes", "fire", "smoke"])]
        self.task_prompt = "<MORE_DETAILED_CAPTION>"

    @staticmethod
    def _normalize_answer(answer: str, prompt: str) -> str:
        text = " ".join(answer.strip().lower().split())
        prompt_norm = " ".join(prompt.strip().lower().split())
        if text.startswith(prompt_norm):
            text = text[len(prompt_norm) :].strip(" :,-")
        return text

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

        return False

    def infer_fire_or_smoke(self, frame_bgr: np.ndarray, prompt: str) -> VLMResult:
        image = Image.fromarray(frame_bgr[:, :, ::-1])
        inputs = self.processor(
            text=self.task_prompt,
            images=image,
            return_tensors="pt",
        ).to(self.device)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None and pixel_values.dtype != self.torch_dtype:
            pixel_values = pixel_values.to(dtype=self.torch_dtype)

        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs.get("input_ids"),
                pixel_values=pixel_values,
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=8,
                num_beams=2,
                do_sample=False,
            )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = self.processor.post_process_generation(
            generated_text,
            task=self.task_prompt,
            image_size=(image.width, image.height),
        )
        answer = str(parsed_answer.get(self.task_prompt, "")).strip()
        normalized_answer = self._normalize_answer(answer, prompt)
        tokens = set(re.findall(r"\b[a-z]+\b", normalized_answer.lower()))
        detected = any(token in tokens for token in self.yes_tokens)
        return VLMResult(answer=answer, detects_fire_or_smoke=detected)
