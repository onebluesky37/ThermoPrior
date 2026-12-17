"""ESM-2 650M utilities: layer-30 feature extraction, frozen upper layers, and frozen LM head."""

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from .pdb_utils import AA20

DEFAULT_ESM2_MODEL = os.environ.get("ESM2_MODEL_NAME", "facebook/esm2_t33_650M_UR50D")
VALID_AA20 = set(AA20)


def clean_seq_for_esm(seq: str) -> str:
    """Replace non-standard amino acid characters with 'X' for ESM-2 tokenization."""
    return "".join(ch if ch in VALID_AA20 else "X" for ch in seq)


class FrozenEsmLMHead(nn.Module):
    """Frozen pretrained ESM-2 650M language-model head projecting hidden states to 20-AA zero-sum priors."""

    def __init__(self, lm_head_state: Dict[str, object]):
        super().__init__()
        self.register_buffer("dense_w", lm_head_state["dense_w"].float())
        self.register_buffer("dense_b", lm_head_state["dense_b"].float())
        self.register_buffer("ln_w", lm_head_state["ln_w"].float())
        self.register_buffer("ln_b", lm_head_state["ln_b"].float())
        self.ln_eps = float(lm_head_state["ln_eps"])
        self.register_buffer("dec_w", lm_head_state["dec_w"].float())
        self.register_buffer("dec_b", lm_head_state["dec_b"].float())

    @classmethod
    def from_file(cls, lm_head_path: str) -> "FrozenEsmLMHead":
        st = torch.load(lm_head_path, map_location="cpu", weights_only=False)
        return cls(st)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute zero-sum centered negative log-probabilities ``[L, 20]`` from ``x`` of shape ``[L, 1280]``."""
        h = F.gelu(F.linear(x, self.dense_w, self.dense_b))
        h = F.layer_norm(h, (h.shape[-1],), self.ln_w, self.ln_b, self.ln_eps)
        logits20 = F.linear(h, self.dec_w, self.dec_b)
        logp20 = F.log_softmax(logits20, dim=-1)
        return -(logp20 - logp20.mean(dim=-1, keepdim=True))


def extract_esm2_components(
    model_name_or_path: str = DEFAULT_ESM2_MODEL,
    local_files_only: bool = False,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Extract frozen upper transformer layers (25..32) and 20-AA LM head from ESM-2 650M.

    Returns:
        ``(tail_state, lm_head_state)`` dictionaries ready for ``torch.save`` or direct model init.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    mlm_model = AutoModelForMaskedLM.from_pretrained(
        model_name_or_path, local_files_only=local_files_only, torch_dtype=torch.float32
    )
    mlm_model.eval()

    esm_encoder = mlm_model.esm.encoder
    tail_state = {
        "config": mlm_model.config.to_dict(),
        "start_layer": 25,
        "layers": {
            idx: {k: v.detach().float().cpu() for k, v in esm_encoder.layer[idx].state_dict().items()}
            for idx in range(25, 33)
        },
        "emb_layer_norm_after": {
            k: v.detach().float().cpu() for k, v in esm_encoder.emb_layer_norm_after.state_dict().items()
        },
    }

    aa20_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AA20]
    lm_head = mlm_model.lm_head
    lm_head_state = {
        "dense_w": lm_head.dense.weight.detach().float().cpu(),
        "dense_b": lm_head.dense.bias.detach().float().cpu(),
        "ln_w": lm_head.layer_norm.weight.detach().float().cpu(),
        "ln_b": lm_head.layer_norm.bias.detach().float().cpu(),
        "ln_eps": float(lm_head.layer_norm.eps),
        "dec_w": lm_head.decoder.weight.detach().float().cpu()[aa20_ids],
        "dec_b": lm_head.bias.detach().float().cpu()[aa20_ids],
    }
    return tail_state, lm_head_state


class Esm2Encoder:
    """Wrapper around frozen ESM-2 650M to compute layer-30 representations on demand."""

    def __init__(
        self,
        device: torch.device,
        model_name_or_path: str = DEFAULT_ESM2_MODEL,
        local_files_only: bool = False,
        max_cache_size: int = 2000,
    ):
        self.device = device
        self.max_cache_size = max_cache_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=local_files_only
        )
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            model_name_or_path, local_files_only=local_files_only, torch_dtype=dtype
        ).to(device).eval()
        self.cache_l30: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_l30(self, seq_raw: str) -> torch.Tensor:
        """Return ESM-2 layer-30 hidden states ``[L+2, 1280]`` (including BOS/EOS tokens)."""
        seq = clean_seq_for_esm(seq_raw)
        if seq in self.cache_l30:
            return self.cache_l30[seq].to(self.device)
        enc = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        out = self.model(
            input_ids=enc["input_ids"].to(self.device),
            attention_mask=enc["attention_mask"].to(self.device),
            output_hidden_states=True,
        )
        hs = out.hidden_states[31][0].float()
        if len(self.cache_l30) < self.max_cache_size:
            self.cache_l30[seq] = hs.to(torch.float16).cpu()
        return hs

    @torch.no_grad()
    def encode_batch_l30(self, seqs: List[str], batch_size: int = 32) -> List[torch.Tensor]:
        """Batch-encode sequences to fp16 CPU layer-30 tensors ``[L+2, 1280]``."""
        results = []
        for i in range(0, len(seqs), batch_size):
            chunk = [clean_seq_for_esm(s) for s in seqs[i : i + batch_size]]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
            out = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                output_hidden_states=True,
            )
            hs30 = out.hidden_states[31]
            for j, seq in enumerate(chunk):
                L = len(seq)
                results.append(hs30[j, : L + 2].to(torch.float16).cpu())
        return results
