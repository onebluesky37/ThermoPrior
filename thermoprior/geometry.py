"""Sequence-independent local 3D backbone geometric descriptors.

Computes a 38-dimensional per-residue geometric feature vector from the
(N, CA, C, O) backbone coordinates:
  - Backbone torsion angles (phi, psi, omega) sin/cos + validity masks (9d)
  - Virtual CA bend and pseudo-dihedral harmonics (4d)
  - Multi-radius half-sphere exposure at r in {6, 8, 10, 12, 14} A (15d)
  - Backbone N-O hydrogen-bond indicators for helix/sheet contacts (8d)
  - Chain-terminal proximity indicators (2d)
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_virtual_cb_and_frames(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute virtual C_beta coordinates and local orthonormal N-CA-C frames.

    Args:
        X: Backbone coordinates of shape ``[L, 4, 3]`` ordered as (N, CA, C, O).

    Returns:
        Tuple of ``(cb, R)`` with shapes ``[L, 3]`` and ``[L, 3, 3]``.
    """
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    b = CA - N
    c = C - CA
    a = torch.cross(b, c, dim=-1)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA

    e1 = F.normalize(c, dim=-1, eps=1e-6)
    u2 = b - (b * e1).sum(dim=-1, keepdim=True) * e1
    e2 = F.normalize(u2, dim=-1, eps=1e-6)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)
    return cb, R


def _dihedral(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v = b0 - (b0 * b1).sum(dim=-1, keepdim=True) * b1
    w = b2 - (b2 * b1).sum(dim=-1, keepdim=True) * b1
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


def compute_backbone_geometry(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute the 38-dimensional sequence-independent local backbone geometry descriptor.

    Args:
        X: Backbone coordinates ``[L, 4, 3]`` for (N, CA, C, O) atoms.
        mask: Binary residue validity mask ``[L]``.

    Returns:
        Geometric feature tensor of shape ``[L, 38]``.
    """
    L = X.shape[0]
    device = X.device
    dtype = X.dtype
    N, CA, C, O = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    cb, _ = compute_virtual_cb_and_frames(X)

    # 1. Peptide torsion angles (phi, psi, omega) + validity masks (9d)
    phi = torch.zeros(L, device=device, dtype=dtype)
    psi = torch.zeros(L, device=device, dtype=dtype)
    omg = torch.zeros(L, device=device, dtype=dtype)
    v_phi = torch.zeros(L, device=device, dtype=dtype)
    v_psi = torch.zeros(L, device=device, dtype=dtype)
    v_omg = torch.zeros(L, device=device, dtype=dtype)
    if L >= 2:
        phi[1:] = _dihedral(C[:-1], N[1:], CA[1:], C[1:])
        v_phi[1:] = mask[:-1] * mask[1:]
        psi[:-1] = _dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
        v_psi[:-1] = mask[:-1] * mask[1:]
        omg[1:] = _dihedral(CA[:-1], C[:-1], N[1:], CA[1:])
        v_omg[1:] = mask[:-1] * mask[1:]
    dih_feats = torch.stack([
        torch.sin(phi) * v_phi, torch.cos(phi) * v_phi, v_phi,
        torch.sin(psi) * v_psi, torch.cos(psi) * v_psi, v_psi,
        torch.sin(omg) * v_omg, torch.cos(omg) * v_omg, v_omg,
    ], dim=-1)

    # 2. Virtual CA curvature harmonics (4d)
    ca_bend = torch.zeros(L, device=device, dtype=dtype)
    v_bend = torch.zeros(L, device=device, dtype=dtype)
    if L >= 3:
        u1 = CA[:-2] - CA[1:-1]
        u2 = CA[2:] - CA[1:-1]
        cos_a = (u1 * u2).sum(-1) / (u1.norm(dim=-1) * u2.norm(dim=-1)).clamp(min=1e-6)
        ca_bend[1:-1] = torch.acos(cos_a.clamp(-0.9999, 0.9999))
        v_bend[1:-1] = mask[:-2] * mask[1:-1] * mask[2:]
    ca_tau = torch.zeros(L, device=device, dtype=dtype)
    v_tau = torch.zeros(L, device=device, dtype=dtype)
    if L >= 4:
        ca_tau[1:-2] = _dihedral(CA[:-3], CA[1:-2], CA[2:-1], CA[3:])
        v_tau[1:-2] = mask[:-3] * mask[1:-2] * mask[2:-1] * mask[3:]
    ca_feats = torch.stack([
        torch.sin(ca_bend) * v_bend, torch.cos(ca_bend) * v_bend,
        torch.sin(ca_tau) * v_tau, torch.cos(ca_tau) * v_tau,
    ], dim=-1)

    # 3. Multi-radius half-sphere exposure along CA->CB vector (15d)
    cb_vec = cb - CA
    cb_unit = cb_vec / cb_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    diff = cb.unsqueeze(0) - cb.unsqueeze(1)
    dist = diff.norm(dim=-1)
    proj = (diff * cb_unit.unsqueeze(1)).sum(dim=-1)
    valid_pair = (mask.unsqueeze(0) * mask.unsqueeze(1)) > 0.5
    eye = torch.eye(L, device=device, dtype=torch.bool)
    valid_pair = valid_pair & (~eye)

    hse_list = []
    for r, norm_c in [(6.0, 8.0), (8.0, 14.0), (10.0, 22.0), (12.0, 32.0), (14.0, 44.0)]:
        in_r = valid_pair & (dist < r)
        up = (in_r & (proj >= 0.0)).float().sum(dim=-1) / norm_c
        dn = (in_r & (proj < 0.0)).float().sum(dim=-1) / norm_c
        tot = in_r.float().sum(dim=-1) / (1.5 * norm_c)
        hse_list.extend([up, dn, tot])
    hse_feats = torch.stack(hse_list, dim=-1)

    # 4. Backbone N-O hydrogen-bond indicators (8d)
    d_ON = torch.cdist(O, N)
    hb_score = torch.exp(-0.5 * ((d_ON - 2.95) / 0.55) ** 2) * valid_pair.float()

    def _shift_diag(mat: torch.Tensor, k: int) -> torch.Tensor:
        out = torch.zeros(L, device=device, dtype=dtype)
        if k < 0:
            s = -k
            if s < L:
                idx = torch.arange(s, L, device=device)
                out[idx] = mat[idx - s, idx]
        else:
            if k < L:
                idx = torch.arange(0, L - k, device=device)
                out[idx] = mat[idx + k, idx]
        return out

    hb_m4_in = _shift_diag(hb_score, -4)
    hb_p4_out = _shift_diag(hb_score.T, 4)
    hb_m3_in = _shift_diag(hb_score, -3)
    hb_p3_out = _shift_diag(hb_score.T, 3)

    idx_ar = torch.arange(L, device=device)
    nonlocal_m = (idx_ar.unsqueeze(0) - idx_ar.unsqueeze(1)).abs() >= 5
    hb_nl = hb_score * nonlocal_m.float()
    beta_in_max = hb_nl.max(dim=0).values
    beta_out_max = hb_nl.max(dim=1).values
    beta_in_sum = (hb_nl.sum(dim=0) / 2.0).clamp(max=2.0)
    beta_out_sum = (hb_nl.sum(dim=1) / 2.0).clamp(max=2.0)

    # 5. Chain-terminal proximity (2d)
    n_prox = (idx_ar.float() / 10.0).clamp(max=1.0)
    c_prox = ((L - 1 - idx_ar).float() / 10.0).clamp(max=1.0)

    hb_term_feats = torch.stack([
        hb_m4_in, hb_p4_out, hb_m3_in, hb_p3_out,
        beta_in_max, beta_out_max, beta_in_sum, beta_out_sum,
        n_prox, c_prox,
    ], dim=-1)

    return torch.cat([dih_feats, ca_feats, hse_feats, hb_term_feats], dim=-1)
