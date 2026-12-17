"""Lightweight standalone PDB backbone parser for ThermoPrior inference.

Extracts (N, CA, C, O) coordinates and wild-type amino acid sequences for a
specified chain directly from a PDB file without external structural biology
packages. Adapted from ProteinMPNN's coordinate parsing convention.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(ALPHABET)}

_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def parse_pdb_chain(
    pdb_path: str,
    chain: Optional[str] = None,
) -> Dict[str, object]:
    """Parse a single chain from a PDB file into ThermoPrior input tensors.

    Args:
        pdb_path: Path to a ``.pdb`` structure file.
        chain: Chain identifier (e.g., ``"A"``). If ``None``, the first
            protein chain encountered in the file is used.

    Returns:
        Dictionary containing:
          - ``seq`` (str): Wild-type amino acid sequence of length ``L``.
          - ``chain`` (str): Selected chain identifier.
          - ``resnums`` (list[str]): PDB residue numbering strings of length ``L``.
          - ``X`` (Tensor): Backbone coordinates ``[1, L, 4, 3]`` for (N, CA, C, O).
          - ``S`` (Tensor): Residue index tensor ``[1, L]``.
          - ``mask`` (Tensor): Residue validity mask ``[1, L]``.
          - ``chain_M`` (Tensor): Chain mask ``[1, L]``.
          - ``residue_idx`` (Tensor): Sequential residue indices ``[1, L]``.
          - ``chain_encoding_all`` (Tensor): Chain encoding tensor ``[1, L]``.
    """
    atoms_target = ("N", "CA", "C", "O")
    residues: Dict[Tuple[int, str], Dict[str, object]] = {}
    selected_chain = chain

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "ENDMDL":
                break
            if rec == "HETATM" and line[17:20].strip() == "MSE":
                rec = "ATOM"
            if rec != "ATOM":
                continue

            altloc = line[16:17]
            if altloc not in (" ", "A", "1"):
                continue

            ch = line[21:22].strip() or "A"
            if selected_chain is None:
                selected_chain = ch
            if ch != selected_chain:
                continue

            atom_name = line[12:16].strip()
            if atom_name not in atoms_target:
                continue

            resname = line[17:20].strip()
            resseq_str = line[22:26].strip()
            icode = line[26:27].strip()
            try:
                resseq = int(resseq_str)
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            key = (resseq, icode)
            if key not in residues:
                residues[key] = {
                    "aa": _AA3_TO_1.get(resname, "X"),
                    "resnum": f"{resseq}{icode}",
                    "coords": {},
                }
            if atom_name not in residues[key]["coords"]:
                residues[key]["coords"][atom_name] = np.array([x, y, z], dtype=np.float32)

    if not residues:
        raise ValueError(f"No valid protein backbone atoms found in {pdb_path} (chain={chain}).")

    ordered_keys = sorted(residues.keys())
    seq_chars = []
    resnums = []
    coords_list = []
    for key in ordered_keys:
        entry = residues[key]
        seq_chars.append(entry["aa"])
        resnums.append(entry["resnum"])
        cdict = entry["coords"]
        res_xyz = []
        for a in atoms_target:
            if a in cdict:
                res_xyz.append(cdict[a])
            else:
                res_xyz.append(np.full(3, np.nan, dtype=np.float32))
        coords_list.append(np.stack(res_xyz, axis=0))

    wt_seq = "".join(seq_chars)
    x_chain = np.stack(coords_list, axis=0).astype(np.float32)  # [L, 4, 3]
    L = len(wt_seq)

    isnan = np.isnan(x_chain)
    mask = np.isfinite(np.sum(x_chain, axis=(1, 2))).astype(np.float32)
    x_chain[isnan] = 0.0

    S = np.array([AA_TO_IDX.get(a, 20) for a in wt_seq], dtype=np.int64)
    residue_idx = np.arange(L, dtype=np.int64)
    chain_M = np.ones(L, dtype=np.float32)
    chain_encoding_all = np.ones(L, dtype=np.int64)

    return {
        "seq": wt_seq,
        "chain": selected_chain,
        "resnums": resnums,
        "X": torch.from_numpy(x_chain).unsqueeze(0),
        "S": torch.from_numpy(S).unsqueeze(0),
        "mask": torch.from_numpy(mask).unsqueeze(0),
        "chain_M": torch.from_numpy(chain_M).unsqueeze(0),
        "residue_idx": torch.from_numpy(residue_idx).unsqueeze(0),
        "chain_encoding_all": torch.from_numpy(chain_encoding_all).unsqueeze(0),
    }
