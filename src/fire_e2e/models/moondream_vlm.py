from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class VLMResult:
    answer: str
    detects_fire_or_smoke: bool


class MoondreamVLM:
    """Moondream2 VLM – lightweight (<2B params) alternative to Florence2.

    Fully compatible drop-in replacement for FlorenceVLM:
    - Same ``infer_fire_or_smoke(frame_bgr, prompt) -> VLMResult`` signature.
    - Runs comfortably in 4 GB VRAM alongside YOLOv8s.

    Recommended model id: "vikhyatk/moondream2"
    """

    # Moondream2 uses a tokenizer + causal LM instead of a vision processor.
    _DEFAULT_REVISION = "2024-08-26"  # stable, no pyvips dependency

    def __init__(
        self,
        model_name: str = "vikhyatk/moondream2",
        device: str = "cuda",
        dtype: str = "float16",
        yes_tokens: list[str] | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        if dtype == "float16":
            torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        else:
            torch_dtype = torch.float32

        self.torch_dtype = torch_dtype
        _revision = revision or self._DEFAULT_REVISION

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=_revision,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=_revision,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

        self.yes_tokens = [s.lower() for s in (yes_tokens or ["yes", "fire", "smoke"])]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_binary_answer(answer: str) -> bool:
        """Return True when the model answer signals fire/smoke is present."""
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

    # ------------------------------------------------------------------
    # Public API (same as FlorenceVLM)
    # ------------------------------------------------------------------

    def infer_fire_or_smoke(self, frame_bgr: np.ndarray, prompt: str) -> VLMResult:
        """Run VQA on a BGR frame and return a VLMResult."""
        image = Image.fromarray(frame_bgr[:, :, ::-1])  # BGR -> RGB

        # Moondream2 2024-08-26 API: encode_image then answer_question
        enc = self.model.encode_image(image)
        answer_raw: str = self.model.answer_question(enc, prompt, self.tokenizer)

        answer = answer_raw.strip()
        detected = self._detect_binary_answer(answer)
        return VLMResult(answer=answer, detects_fire_or_smoke=detected)

