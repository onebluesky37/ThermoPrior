"""ThermoPrior: Evolution-Decoupled Boltzmann-Prior Residual Fields (EDDS + BPRF).

Implements the two-stage ThermoPrior architecture described in the paper:
  - Stage 1 (EDDS): A three-branch Sequence-Structure Stream (one SeqStruct-WT
    branch and two target-masked SeqStruct-Context branches) paired with a
    three-branch PLM-free Structural Stream (Struct-Only), initialized from
    ProteinMPNN checkpoints pretrained at coordinate noise scales of 0.10, 0.20,
    and 0.30 A.
  - Stage 2 (BPRF): Zero-sum centered amino acid priors from frozen ESM-2 and
    ProteinMPNN output heads combined with trainable zero-sum residual MLPs.
    Averaging across all six branches produces the site-wise potential matrix
    h in R^{L x 20}, scoring all 19L single substitutions in one forward pass
    via state differences: ddG(i, w -> m) = h[i, m] - h[i, w].
"""

import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.esm.modeling_esm import (
    EsmConfig,
    EsmLayer,
    EsmRotaryEmbedding,
    apply_rotary_pos_emb,
)

from .esm_utils import FrozenEsmLMHead
from .geometry import compute_backbone_geometry
from .mpnn_core import ProteinMPNN, cat_neighbors_nodes, gather_nodes

DEFAULT_BRANCHES: Tuple[str, ...] = (
    "evo",         # SeqStruct-WT (0.20 A)
    "blind",       # SeqStruct-Context (0.20 A)
    "blind_030",   # SeqStruct-Context (0.30 A)
    "struct_010",  # Struct-Only (0.10 A)
    "struct",      # Struct-Only (0.20 A)
    "struct_030",  # Struct-Only (0.30 A)
)

SEQ_STRUCT_BRANCHES: Tuple[str, ...] = (
    "evo", "evo_010", "blind", "blind_030",
    "evo_r1", "evo_r2", "evo_r3", "evo_r4", "evo_r5", "evo_r6",
)

STRUCT_ONLY_BRANCHES: Tuple[str, ...] = (
    "struct_002", "struct_010", "struct", "struct_030",
)

# Maps internal branch IDs to paper nomenclature for display / logging
BRANCH_DISPLAY_NAMES: Dict[str, str] = {
    "evo": "SeqStruct-WT (0.20A)",
    "blind": "SeqStruct-Context (0.20A)",
    "blind_030": "SeqStruct-Context (0.30A)",
    "struct_010": "Struct-Only (0.10A)",
    "struct": "Struct-Only (0.20A)",
    "struct_030": "Struct-Only (0.30A)",
}


def resolve_branch_mpnn_paths(
    mpnn_dir: str,
    uniform_020: bool = False,
) -> Tuple[str, Dict[str, str]]:
    """Resolve default and per-branch ProteinMPNN checkpoint paths."""
    default_020 = os.path.join(mpnn_dir, "v_48_020.pt")
    if uniform_020:
        return default_020, {}
    branch_paths = {
        "struct_002": os.path.join(mpnn_dir, "v_48_002.pt"),
        "struct_010": os.path.join(mpnn_dir, "v_48_010.pt"),
        "evo_010": os.path.join(mpnn_dir, "v_48_010.pt"),
        "struct_030": os.path.join(mpnn_dir, "v_48_030.pt"),
        "blind_030": os.path.join(mpnn_dir, "v_48_030.pt"),
    }
    return default_020, branch_paths


class RichProteinMPNNBackbone(nn.Module):
    """Trainable ProteinMPNN backbone with target-masked bidirectional decoding and frozen LM head.

    Exposes:
      - ``z_blind``: target-masked neighborhood context + encoder state ``[B, L, 256]``
      - ``z_hs``: target-masked context + native wild-type residue embedding ``[B, L, 256]``
      - ``z_multi``: multi-layer structural hierarchy ``[h_V, dec0, dec1, dec2]`` ``[B, L, 512]``
      - ``boltz_h``: zero-sum centered negative log-probabilities from frozen ``W_out`` ``[B, L, 20]``
    """

    def __init__(self, weights_path: Optional[str] = None, k_neighbors: int = 48):
        super().__init__()
        self.mpnn = ProteinMPNN(
            ca_only=False,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=k_neighbors,
            augment_eps=0.0,
        )
        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            self.mpnn.load_state_dict(ckpt["model_state_dict"])

        self.register_buffer("_anchor_dummy", torch.zeros(1))
        self.register_buffer("w_out_init_w", self.mpnn.W_out.weight.detach().clone()[:20])
        self.register_buffer("w_out_init_b", self.mpnn.W_out.bias.detach().clone()[:20])
        self._init_params = {
            name: p.detach().clone()
            for name, p in self.mpnn.named_parameters()
            if p.requires_grad
        }

    def anchor_l2_loss(self) -> torch.Tensor:
        """Mean squared parameter drift from pretrained ProteinMPNN initialization."""
        loss = torch.tensor(0.0, device=self._anchor_dummy.device)
        n_params = 0
        for name, p in self.mpnn.named_parameters():
            if name in self._init_params:
                init_p = self._init_params[name].to(p.device)
                loss = loss + ((p - init_p) ** 2).sum()
                n_params += p.numel()
        return loss / max(n_params, 1)

    def forward_rich(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = X.device
        E, E_idx = self.mpnn.features(X, mask, residue_idx, chain_encoding_all)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
        h_E = self.mpnn.W_e(E)

        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in self.mpnn.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)

        h_S = self.mpnn.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

        mask_size = E_idx.shape[1]
        batch_size = E_idx.shape[0]
        diagonal_matrix = torch.eye(mask_size, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        order_mask_backward = 1.0 - diagonal_matrix

        mask_attend_dec = torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)
        mask_1D = mask.view(batch_size, mask_size, 1, 1)
        mask_bw = mask_1D * mask_attend_dec
        mask_fw = mask_1D * (1.0 - mask_attend_dec)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        all_hidden = []
        h_V_dec = h_V
        for layer in self.mpnn.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V_dec, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V_dec = layer(h_V_dec, h_ESV, mask)
            all_hidden.append(h_V_dec)

        z_blind = torch.cat([all_hidden[2], h_V], dim=-1)  # [B, L, 256]
        z_hs = torch.cat([all_hidden[2], h_S], dim=-1)     # [B, L, 256]
        z_multi = torch.cat([h_V, all_hidden[0], all_hidden[1], all_hidden[2]], dim=-1)  # [B, L, 512]

        # Frozen pretrained ProteinMPNN output head -> zero-sum centered negative log-prob
        logits20 = F.linear(all_hidden[2], self.w_out_init_w, self.w_out_init_b)
        logp20 = F.log_softmax(logits20, dim=-1)
        boltz_h = -(logp20 - logp20.mean(dim=-1, keepdim=True))
        return z_blind, z_hs, z_multi, boltz_h


class StructuralRewiringAdapter(nn.Module):
    """RoPE-aligned cross-attention adapter injecting ProteinMPNN features into frozen ESM-2."""

    def __init__(
        self,
        embed_dim: int = 1280,
        struct_dim: int = 256,
        num_heads: int = 20,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout

        self.ln_q = nn.LayerNorm(embed_dim)
        self.ln_kv = nn.LayerNorm(struct_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(struct_dim, embed_dim)
        self.v_proj = nn.Linear(struct_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.drop1 = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x_esm: torch.Tensor,
        z_s_padded: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        B, T, D = x_esm.shape
        cos, sin = position_embeddings

        q = self.q_proj(self.ln_q(x_esm)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(self.ln_kv(z_s_padded)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(self.ln_kv(z_s_padded)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=(self.dropout_p if self.training else 0.0)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        h1 = x_esm + self.drop1(self.out_proj(attn_out))
        return h1 + self.ffn(self.ln_ffn(h1))


def _make_residual_mlp(d_in: int, dropout: float = 0.15, hidden_dim: int = 512) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden_dim),
        nn.Dropout(dropout),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Dropout(dropout),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Dropout(dropout),
        nn.GELU(),
        nn.Linear(hidden_dim, 20),
    )


class ThermoPriorModel(nn.Module):
    """ThermoPrior model for single-pass protein stability prediction.

    Args:
        mpnn_weights_path: Path to default ProteinMPNN checkpoint (``v_48_020.pt``).
            May be ``None`` when loading a full trained ThermoPrior checkpoint.
        esm_tail_state_or_path: Path to ``esm2_tail_layers25_32.pt`` (or preloaded dict).
        branches: Tuple of branch identifiers defining the dual-stream architecture.
        branch_mpnn_paths: Optional per-branch ProteinMPNN checkpoint paths for
            multi-scale noise initialization (0.10, 0.20, 0.30 A).
        flat_dim: Bottleneck width projecting upper ESM-2 states before concatenation.
        adapter_dropout: Dropout rate inside each rewiring adapter.
        head_dropout: Dropout rate inside each residual MLP.
        head_hidden: Hidden width of each residual MLP.
        use_geo_all: Whether to include the 38-dimensional backbone geometry encoder.
        use_boltz_readout: Whether to add frozen-head Boltzmann priors (BPRF).
        esm_lm_head_state_or_path: Path to ``esm2_lm_head.pt`` (or preloaded dict).
        fix_branch_weights: If ``True``, average all branches uniformly (default in paper).
    """

    def __init__(
        self,
        mpnn_weights_path: Optional[str] = None,
        esm_tail_state_or_path: Optional[object] = None,
        branches: Tuple[str, ...] = DEFAULT_BRANCHES,
        branch_mpnn_paths: Optional[Dict[str, str]] = None,
        flat_dim: int = 128,
        adapter_dropout: float = 0.5,
        head_dropout: float = 0.15,
        head_hidden: int = 512,
        use_geo_all: bool = True,
        use_boltz_readout: bool = True,
        esm_lm_head_state_or_path: Optional[object] = None,
        fix_branch_weights: bool = True,
    ):
        super().__init__()
        self.branches = tuple(branches)
        self.use_geo_all = use_geo_all
        self.use_boltz_readout = use_boltz_readout
        self.fix_branch_weights = fix_branch_weights

        paths = branch_mpnn_paths or {}
        self.mpnn_backbones = nn.ModuleDict({
            b: RichProteinMPNNBackbone(paths.get(b, mpnn_weights_path), k_neighbors=48)
            for b in self.branches
        })

        need_esm = any(b in self.branches for b in SEQ_STRUCT_BRANCHES)
        if need_esm:
            if esm_tail_state_or_path is None:
                raise ValueError("esm_tail_state_or_path is required when sequence-structure branches are enabled.")
            tail_ckpt = (
                torch.load(esm_tail_state_or_path, map_location="cpu", weights_only=False)
                if isinstance(esm_tail_state_or_path, (str, os.PathLike))
                else esm_tail_state_or_path
            )
            esm_cfg = EsmConfig(**tail_ckpt["config"])
            esm_cfg._attn_implementation = "sdpa"
            self.esm_rotary = EsmRotaryEmbedding(esm_cfg)
            self.esm_layers_25_32 = nn.ModuleList([EsmLayer(esm_cfg) for _ in range(8)])
            for i, layer_idx in enumerate(range(25, 33)):
                self.esm_layers_25_32[i].load_state_dict(tail_ckpt["layers"][layer_idx])
            self.esm_ln_after = nn.LayerNorm(esm_cfg.hidden_size, eps=esm_cfg.layer_norm_eps)
            self.esm_ln_after.load_state_dict(tail_ckpt["emb_layer_norm_after"])
            for mod in (self.esm_rotary, self.esm_layers_25_32, self.esm_ln_after):
                mod.eval()
                for p in mod.parameters():
                    p.requires_grad = False
        else:
            self.esm_rotary = None
            self.esm_layers_25_32 = None
            self.esm_ln_after = None

        self.geo_dim = 64 if use_geo_all else 0
        self.geo_encoder = nn.Sequential(
            nn.LayerNorm(38),
            nn.Linear(38, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )

        if use_boltz_readout and need_esm and esm_lm_head_state_or_path is not None:
            if isinstance(esm_lm_head_state_or_path, (str, os.PathLike)):
                self.esm_lm_head = FrozenEsmLMHead.from_file(str(esm_lm_head_state_or_path))
            else:
                self.esm_lm_head = FrozenEsmLMHead(esm_lm_head_state_or_path)
        else:
            self.esm_lm_head = None

        d_node = flat_dim + 256 + self.geo_dim
        self.d_node = d_node

        # Sequence-Structure Stream branches
        for b in SEQ_STRUCT_BRANCHES:
            if b in self.branches:
                setattr(self, f"{b}_adapter", StructuralRewiringAdapter(1280, 256, 20, adapter_dropout))
                setattr(self, f"{b}_flat", nn.Sequential(nn.Linear(1280, flat_dim), nn.Dropout(head_dropout), nn.GELU()))
                setattr(self, f"{b}_norm", nn.LayerNorm(d_node))
                setattr(self, f"{b}_head", _make_residual_mlp(d_node, head_dropout, head_hidden))
                if use_boltz_readout:
                    setattr(self, f"{b}_tau_esm", nn.Parameter(torch.tensor(0.10)))
                    setattr(self, f"{b}_tau_mpnn", nn.Parameter(torch.tensor(0.15)))

        # Structural Stream (PLM-free) branches
        for b in STRUCT_ONLY_BRANCHES:
            if b in self.branches:
                d_str_in = 512 + self.geo_dim
                setattr(self, f"{b}_proj", nn.Sequential(
                    nn.LayerNorm(d_str_in),
                    nn.Linear(d_str_in, d_node),
                    nn.Dropout(head_dropout),
                    nn.GELU(),
                    nn.LayerNorm(d_node),
                ))
                setattr(self, f"{b}_head", _make_residual_mlp(d_node, head_dropout, head_hidden))
                setattr(self, f"{b}_boltz_tau", nn.Parameter(torch.tensor(0.15), requires_grad=use_boltz_readout))

        self.branch_logits = nn.Parameter(torch.zeros(len(self.branches)))

    def train(self, mode: bool = True):
        super().train(mode)
        for mod in (self.esm_rotary, self.esm_layers_25_32, self.esm_ln_after):
            if mod is not None:
                mod.eval()
        return self

    def mpnn_parameters(self):
        return [p for m in self.mpnn_backbones.values() for p in m.parameters() if p.requires_grad]

    def mpnn_anchor_l2_loss(self) -> torch.Tensor:
        return sum(m.anchor_l2_loss() for m in self.mpnn_backbones.values()) / float(len(self.mpnn_backbones))

    def _run_esm_upper(self, x: torch.Tensor, pe: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Pass adapter output through frozen ESM-2 layers 31-32 and final LayerNorm."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for layer in self.esm_layers_25_32[6:]:
                x = layer(x, attention_mask=None, position_embeddings=pe)
            x = self.esm_ln_after(x)
        return x.float()

    def forward(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        esm_l30: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Compute the site-wise potential matrix ``h`` of shape ``[L, 20]`` in one forward pass."""
        device = X.device
        mpnn_outs = {
            b: self.mpnn_backbones[b].forward_rich(X, S, mask, chain_M, residue_idx, chain_encoding_all)
            for b in self.branches
        }

        geo_raw = compute_backbone_geometry(X[0], mask[0])
        geo_emb = self.geo_encoder(geo_raw)

        # Target-masked branches use z_blind; wild-type-conditioned branches use z_hs
        target_masked_branches = {"evo_010", "blind", "blind_030"}

        branch_h: Dict[str, torch.Tensor] = {}
        for b in self.branches:
            z_blind, z_hs, z_multi, boltz_h = mpnn_outs[b]
            if b in SEQ_STRUCT_BRANCHES:
                if esm_l30 is None:
                    raise ValueError(f"esm_l30 representation is required for sequence-structure branch '{b}'.")
                x_e = esm_l30.float()
                if x_e.ndim == 2:
                    x_e = x_e.unsqueeze(0)
                pos_ids = torch.arange(x_e.shape[1], device=device).unsqueeze(0)
                pe = self.esm_rotary(x_e, pos_ids)

                z_s_in = z_blind if (b in target_masked_branches) else z_hs
                adapter = getattr(self, f"{b}_adapter")
                flat = getattr(self, f"{b}_flat")
                norm = getattr(self, f"{b}_norm")
                head = getattr(self, f"{b}_head")

                x = adapter(x_e, F.pad(z_s_in, (0, 0, 1, 1)), position_embeddings=pe)
                x = self._run_esm_upper(x, pe)
                x_res = x[0, 1:-1, :]

                parts = [flat(x_res), z_s_in[0]]
                if self.use_geo_all:
                    parts.append(geo_emb)
                z_o = norm(torch.cat(parts, dim=-1))
                h_raw = head(z_o)
                h_b = h_raw - h_raw.mean(dim=-1, keepdim=True)

                if self.use_boltz_readout:
                    tau_e = getattr(self, f"{b}_tau_esm")
                    tau_m = getattr(self, f"{b}_tau_mpnn")
                    h_b = h_b + tau_m * boltz_h[0]
                    if self.esm_lm_head is not None:
                        h_b = h_b + tau_e * self.esm_lm_head(x_res)
                branch_h[b] = h_b

            elif b in STRUCT_ONLY_BRANCHES:
                proj = getattr(self, f"{b}_proj")
                head = getattr(self, f"{b}_head")
                tau = getattr(self, f"{b}_boltz_tau")
                str_in = torch.cat([z_multi[0], geo_emb], dim=-1) if self.use_geo_all else z_multi[0]
                z_o = proj(str_in)
                h_raw = head(z_o)
                h_res = h_raw - h_raw.mean(dim=-1, keepdim=True)
                branch_h[b] = (h_res + tau * boltz_h[0]) if self.use_boltz_readout else h_res

        if self.fix_branch_weights:
            w = torch.full((len(self.branches),), 1.0 / len(self.branches), device=device)
        else:
            w = F.softmax(self.branch_logits, dim=0)

        h = sum(w[i] * branch_h[b] for i, b in enumerate(self.branches))
        return {
            "h": h,
            "branch_h": branch_h,
            "branch_w": w.detach(),
        }

    @staticmethod
    def predict_ddg_matrix(h: torch.Tensor, S_seq: torch.Tensor) -> torch.Tensor:
        """Score all 19L single mutations via state differences: ddG(i, w -> m) = h[i, m] - h[i, w]."""
        wt_idx = S_seq.clamp(0, 19).unsqueeze(1)
        return h - h.gather(1, wt_idx)


def load_thermoprior_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    esm_tail_state_or_path: Optional[object] = None,
    esm_lm_head_state_or_path: Optional[object] = None,
    esm_model_name_or_path: Optional[str] = None,
    local_files_only: bool = False,
) -> Tuple[ThermoPriorModel, dict]:
    """Load a trained ThermoPrior checkpoint with backward-compatible state dict validation.

    If ``esm_tail_state_or_path`` or ``esm_lm_head_state_or_path`` are omitted and
    sequence-structure branches are active, they are automatically extracted from
    ``esm_model_name_or_path`` (defaults to ``facebook/esm2_t33_650M_UR50D``).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    raw_branches = args.get("branches", ",".join(DEFAULT_BRANCHES))
    branches = tuple(b.strip() for b in raw_branches.split(",") if b.strip()) if isinstance(raw_branches, str) else tuple(raw_branches)

    need_esm = any(b in branches for b in SEQ_STRUCT_BRANCHES)
    use_boltz = bool(args.get("use_boltz_readout", True))

    if need_esm and (esm_tail_state_or_path is None or (use_boltz and esm_lm_head_state_or_path is None)):
        from .esm_utils import DEFAULT_ESM2_MODEL, extract_esm2_components

        tail_st, lm_st = extract_esm2_components(
            esm_model_name_or_path or DEFAULT_ESM2_MODEL,
            local_files_only=local_files_only,
        )
        if esm_tail_state_or_path is None:
            esm_tail_state_or_path = tail_st
        if use_boltz and esm_lm_head_state_or_path is None:
            esm_lm_head_state_or_path = lm_st

    model = ThermoPriorModel(
        mpnn_weights_path=None,
        esm_tail_state_or_path=esm_tail_state_or_path,
        branches=branches,
        flat_dim=int(args.get("flat_dim", 128)),
        adapter_dropout=float(args.get("adapter_dropout", 0.5)),
        head_dropout=float(args.get("head_dropout", 0.15)),
        head_hidden=int(args.get("head_hidden", 512)),
        use_geo_all=not bool(args.get("no_geo_all", False)),
        use_boltz_readout=use_boltz,
        esm_lm_head_state_or_path=esm_lm_head_state_or_path if use_boltz else None,
        fix_branch_weights=bool(args.get("fix_branch_weights", True)),
    )

    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f"Missing keys when loading ThermoPrior checkpoint: {incompatible.missing_keys}")
    model = model.to(device).eval()
    return model, ckpt
