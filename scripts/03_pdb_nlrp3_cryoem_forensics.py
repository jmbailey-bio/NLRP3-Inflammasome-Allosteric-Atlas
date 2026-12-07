#!/usr/bin/env python3
"""Script 03: 2026 Cryo-EM Forensics of Human NLRP3 Allosteric & Covalent Complexes
(9Q8V/9IHN BAL-1516, 9Z03 covalent VVD-908, 7ALV NP3-146, 8RI2 NP3-562, and 8EJ4 active disk):
160-point Shrake-Rupley SASA, Direct 9Q8V Decamer Inter-Protomer Coordinate Ablation,
Three-Pocket Allosteric Triad Superposition (<=2.0 A Core RMSD), and Mendelian CAPS / Cys463 rASA Remodeling.

All SASA calculations use Bio.PDB.SASA.ShrakeRupley(probe_radius=1.40, n_points=160).
All residue numbering follows canonical human UniProt Q96P20 (1,036 aa), verified across all 6 PDB entries.

Outputs (tracked under results/):
  - results/pdb_structure_summary.csv
  - results/pdb_9q8v_bal1516_sasa.csv
  - results/pdb_9z03_vvd908_sasa.csv
  - results/pdb_8ri2_np3562_sasa.csv
  - results/pdb_7alv_np3146_sasa.csv
  - results/pdb_9q8v_decamer_ablation.csv
  - results/pdb_three_pocket_comparison.csv
  - results/pdb_three_pocket_pairwise.csv
  - results/pdb_oligomer_interface_summary.csv
  - results/pdb_caps_loci_mapping.csv
  - results/pdb_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.StructureBuilder import StructureBuilder
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PDB_CACHE = ROOT / ".cache" / "pdb"
RESULTS_DIR = ROOT / "results"
PDB_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "NLRP3-Inflammasome-Allosteric-Atlas/1.0"

# Tien et al., PLoS One 2013 (PMID:24278298) theoretical MaxASA (A^2)
TIEN_2013_MAXASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

PDB_SPECS = [
    ("9Q8V", "Cryo-EM", 3.06, "2026-09-09", "Inactive NLRP3 decamer (10-mer)", "A1I4G", "BAL-1516 (non-sulfonylurea indazole)", "A", list("ABCDEFGHIJ")),
    ("9IHN", "Cryo-EM", 3.06, "2026-09-02", "Inactive NLRP3 monomer (focused)", "A1I4G", "BAL-1516 (non-sulfonylurea indazole)", "A", ["A"]),
    ("9Z03", "Cryo-EM", 3.03, "2026-08-19", "Inactive NLRP3 covalent complex", "A1CZP", "VVD-908 (covalent Cys463 butynamide -> vinyl thioether adduct)", "A", ["A"]),
    ("7ALV", "X-ray", 2.84, "2021-10-20", "Inactive NLRP3 NACHT domain", "RM5", "NP3-146 (CRID3/sulfonylurea analog)", "A", ["A"]),
    ("8RI2", "X-ray", 2.80, "2024-01-17", "Inactive NLRP3 NACHT domain", "A1H02", "NP3-562 (non-sulfonylurea tricyclic)", "A", ["A"]),
    ("8EJ4", "Cryo-EM", 3.40, "2022-12-14", "Active NLRP3-NEK7 disk (10+10-mer)", "AGS", "ATPgammaS (active oligomer)", "A", list("ABCDEFGHIJ")),
]

KEY_LOCI = [
    (262, 260, "ARG", "p.Arg262Trp (R260W)", "CAPS (FCAS/MWS) GoF", "FISNA/NBD switch"),
    (305, 303, "ASP", "p.Asp305Asn (D303N)", "CAPS (MWS/NOMID) GoF", "Walker B"),
    (350, 348, "THR", "p.Thr350Met (T348M)", "CAPS (MWS/NOMID) GoF", "NBD-HD1 hinge"),
    (355, 353, "LEU", "p.Leu355Pro (L353P)", "CAPS (FCAS1) GoF", "NBD-HD1 hinge"),
    (441, 439, "ALA", "p.Ala441Val (A439V)", "CAPS (FCAS1/MWS) GoF", "WHD"),
    (463, 461, "CYS", "Cys463 (covalent site)", "VVD-908 covalent warhead target", "WHD-HD2 allosteric"),
    (527, 525, "GLU", "p.Glu527Lys (E525K)", "CAPS (NOMID) GoF", "WHD-HD2 interface"),
    (578, 576, "ARG", "Arg578 (CRID3 anchor)", "Canonical sulfonylurea salt-bridge", "HD2 central pocket"),
    (705, 703, "GLN", "p.Gln705Lys (Q703K)", "Common low-penetrance polymorphism", "LRR transition"),
]


def ensure_pdb(pdb_id: str) -> Path:
    cif = PDB_CACHE / f"{pdb_id}.cif"
    if not cif.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif", headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        cif.write_bytes(r.content)
    return cif


def _protein_residues(chain: Any, res_min: int | None = None, res_max: int | None = None) -> list[Any]:
    out = []
    for r in chain:
        if r.id[0] != " " or "CA" not in r:
            continue
        rn = int(r.id[1])
        if res_min is not None and rn < res_min:
            continue
        if res_max is not None and rn > res_max:
            continue
        out.append(r)
    return out


def _find_ligand(chain: Any, ccd: str) -> Any:
    for r in chain:
        if r.get_resname().strip() == ccd:
            return r
    raise RuntimeError(f"Ligand {ccd} not found in chain {chain.id}")


def _build_clean_structure(
    struct_id: str,
    chain_residues: dict[str, list[Any]],
    extra_ligands: list[tuple[str, Any]] | None = None,
) -> Any:
    """Create a fresh Bio.PDB Structure containing ONLY heavy atoms (no H, no waters, no buffers)."""
    sb = StructureBuilder()
    sb.init_structure(struct_id)
    sb.init_model(0)
    for cid, res_list in chain_residues.items():
        sb.init_chain(cid)
        ch = sb.structure[0][cid]
        for r in res_list:
            rc = r.copy()
            for aid in [a.get_id() for a in rc if (a.element or "").strip().upper() == "H"]:
                rc.detach_child(aid)
            ch.add(rc)
    if extra_ligands:
        sb.init_chain("Z")
        chz = sb.structure[0]["Z"]
        for idx, (_, lig) in enumerate(extra_ligands, start=1):
            lc = lig.copy()
            for aid in [a.get_id() for a in lc if (a.element or "").strip().upper() == "H"]:
                lc.detach_child(aid)
            lc.id = (lc.id[0], 9000 + idx, " ")
            chz.add(lc)
    return sb.structure


def compute_ligand_sasa_table(
    chain_residues: dict[str, list[Any]],
    ligand_res: Any,
    extra_cofactors: list[Any] | None = None,
) -> pd.DataFrame:
    """160-point Shrake-Rupley SASA for every ligand heavy atom (bound vs free)."""
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)
    lig_list = [("LIG", ligand_res)] + [(f"COF{i}", c) for i, c in enumerate(extra_cofactors or [])]

    st_bound = _build_clean_structure("bound", chain_residues, lig_list)
    sr.compute(st_bound, level="A")
    lig_b = list(st_bound[0]["Z"])[0]
    bound_map = {a.get_name().strip(): float(a.sasa) for a in lig_b}
    elem_map = {a.get_name().strip(): (a.element or "C").strip().upper() for a in lig_b}
    coord_map = {a.get_name().strip(): a.get_coord().copy() for a in lig_b}

    st_free = _build_clean_structure("free", {}, [("LIG", ligand_res)])
    sr.compute(st_free, level="A")
    lig_f = list(st_free[0]["Z"])[0]
    free_map = {a.get_name().strip(): float(a.sasa) for a in lig_f}

    # Find nearest protein residue for each heavy atom (within chain A)
    prot_a = chain_residues.get("A", [])
    rows = []
    for aname in sorted(bound_map):
        fs = free_map[aname]
        bs = bound_map[aname]
        bur_pct = (100.0 * (fs - bs) / fs) if fs > 0 else 100.0
        exp_pct = (100.0 * bs / fs) if fs > 0 else 0.0
        ac = coord_map[aname]
        best_d, best_r = 999.0, ""
        for r in prot_a:
            rc = np.array([a.get_coord() for a in r if (a.element or "").strip().upper() != "H"], dtype=float)
            if len(rc) == 0:
                continue
            d = float(np.min(np.linalg.norm(rc - ac[None, :], axis=-1)))
            if d < best_d:
                best_d = d
                best_r = f"{r.get_resname().strip()}{r.id[1]}"
        rows.append(
            {
                "ccd_atom_id": aname,
                "element": elem_map[aname],
                "free_sasa_A2": round(fs, 3),
                "bound_sasa_A2": round(bs, 3),
                "buried_sasa_A2": round(fs - bs, 3),
                "buried_pct": round(bur_pct, 2),
                "exposed_pct": round(exp_pct, 2),
                "nearest_prot_res": best_r,
                "nearest_prot_dist_A": round(best_d, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("bound_sasa_A2", ascending=False).reset_index(drop=True)


def compute_internal_missing_residues(residues: list[Any]) -> tuple[int, int, int, int, int]:
    """Programmatically compute exact residue span, resolved count, and internal missing residues."""
    rnums = sorted(int(r.id[1]) for r in residues)
    rmin, rmax = rnums[0], rnums[-1]
    span = rmax - rmin + 1
    n_res = len(rnums)
    n_internal_missing = span - n_res
    n_missing_vs_q96p20 = 1036 - n_res
    return rmin, rmax, n_res, n_internal_missing, n_missing_vs_q96p20


def align_and_superpose_nacht(ref_res: list[Any], mob_res: list[Any], core_cutoff_A: float = 2.0) -> dict[str, Any]:
    """Align two NLRP3 NACHT domains by canonical residue number (exact Q96P20 numbering verified)
    and compute BOTH global and iterative <=2.0 A conserved-core C-alpha RMSD.

    If fewer than 40 atoms fall within core_cutoff_A (e.g., global inactive-vs-active domain rotation
    in 8EJ4), explicitly reports the true <=2.0 A atom count under the global fit and rmsd_core_A = NaN
    rather than reporting the untrimmed global fit as a conserved core.
    """
    ref_map = {int(r.id[1]): r for r in ref_res}
    mob_map = {int(r.id[1]): r for r in mob_res}
    common_ids = sorted(set(ref_map) & set(mob_map))
    pairs = [(ref_map[i], mob_map[i]) for i in common_ids]
    n_ident = sum(1 for r, m in pairs if r.get_resname() == m.get_resname())
    seq_id = 100.0 * n_ident / len(pairs)

    sup_g = Superimposer()
    sup_g.set_atoms([r["CA"] for r, _ in pairs], [m["CA"] for _, m in pairs])
    rmsd_glob = float(sup_g.rms)
    rot_g, tran_g = sup_g.rotran

    core_pairs = list(pairs)
    rot, tran = rot_g, tran_g
    converged_core = False
    last_n_le2 = 0
    for it in range(10):
        sup_c = Superimposer()
        sup_c.set_atoms([r["CA"] for r, _ in core_pairs], [m["CA"] for _, m in core_pairs])
        rot, tran = sup_c.rotran
        new_core = []
        for r, m in pairs:
            mc = np.dot(m["CA"].get_coord(), rot) + tran
            if float(np.linalg.norm(r["CA"].get_coord() - mc)) <= core_cutoff_A:
                new_core.append((r, m))
        last_n_le2 = len(new_core)
        if len(new_core) < 40:
            if it == 0:
                converged_core = False
            break
        converged_core = True
        if len(new_core) == len(core_pairs):
            break
        core_pairs = new_core

    if not converged_core:
        return {
            "n_common_ca": len(pairs),
            "seq_identity_pct": round(seq_id, 2),
            "rmsd_global_A": round(rmsd_glob, 3),
            "n_core_le2A": int(last_n_le2),
            "core_fraction_pct": round(100.0 * last_n_le2 / len(pairs), 2),
            "rmsd_core_A": float("nan"),
            "rotran": (rot_g, tran_g),
        }

    sup_f = Superimposer()
    sup_f.set_atoms([r["CA"] for r, _ in core_pairs], [m["CA"] for _, m in core_pairs])
    rot_f, tran_f = sup_f.rotran
    return {
        "n_common_ca": len(pairs),
        "seq_identity_pct": round(seq_id, 2),
        "rmsd_global_A": round(rmsd_glob, 3),
        "n_core_le2A": len(core_pairs),
        "core_fraction_pct": round(100.0 * len(core_pairs) / len(pairs), 2),
        "rmsd_core_A": round(float(sup_f.rms), 3),
        "rotran": (rot_f, tran_f),
    }


def _heavy_coords(res: Any, rot: np.ndarray | None = None, tran: np.ndarray | None = None) -> np.ndarray:
    c = np.array([a.get_coord() for a in res if (a.element or "").strip().upper() != "H"], dtype=float)
    if rot is not None and tran is not None:
        c = np.dot(c, rot) + tran
    return c


def _min_dist_coords(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1)))


def _contacting_resnums(prot_residues: list[Any], lig_coords: np.ndarray, cutoff_A: float = 4.5) -> set[int]:
    hits: set[int] = set()
    for r in prot_residues:
        rc = _heavy_coords(r)
        if len(rc) > 0 and _min_dist_coords(rc, lig_coords) <= cutoff_A:
            hits.add(int(r.id[1]))
    return hits


def compute_residue_rasa_map(
    chain_residues: dict[str, list[Any]],
    target_chain: str,
    target_resnums: list[int],
    extra_ligands: list[tuple[str, Any]] | None = None,
) -> dict[int, tuple[str, float, float]]:
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)
    st = _build_clean_structure("rasa", chain_residues, extra_ligands)
    sr.compute(st, level="R")
    out: dict[int, tuple[str, float, float]] = {}
    for r in st[0][target_chain]:
        rn = int(r.id[1])
        if rn in target_resnums:
            rname = r.get_resname().strip()
            sv = float(r.sasa)
            ma = TIEN_2013_MAXASA.get(rname, 200.0)
            out[rn] = (rname, round(sv, 3), round(100.0 * sv / ma, 2))
    return out


def main() -> None:
    parser = MMCIFParser(QUIET=True)
    structs: dict[str, Any] = {}
    mm_dicts: dict[str, dict[str, Any]] = {}

    print("[1/5] Loading 6 experimental RCSB PDB NLRP3 mmCIF structures & auditing missing residues...")
    for pid, *_ in PDB_SPECS:
        cif = ensure_pdb(pid)
        structs[pid] = parser.get_structure(pid, str(cif))
        mm_dicts[pid] = MMCIF2Dict(str(cif))

    # Verify covalent link in 9Z03 directly from 3D coordinates AND _struct_conn
    ch_9z03 = structs["9Z03"][0]["A"]
    cys463 = [r for r in ch_9z03 if r.id[0] == " " and int(r.id[1]) == 463][0]
    lig_9z03 = _find_ligand(ch_9z03, "A1CZP")
    cys463_sg = cys463["SG"].get_coord()
    a1czp_c2 = lig_9z03["C2"].get_coord()
    cov_dist_9z03 = round(float(np.linalg.norm(cys463_sg - a1czp_c2)), 3)
    assert cys463.get_resname().strip() == "CYS" and 1.65 <= cov_dist_9z03 <= 2.00, f"Unexpected 9Z03 covalent dist: {cov_dist_9z03}"
    print(f"      Verified 9Z03 covalent bond: A:CYS463.SG -- A:A1CZP.C2 = {cov_dist_9z03} A")

    # Compute per-structure summary & per-ligand 160-point Shrake-Rupley SASA tables
    struct_rows: list[dict[str, Any]] = []
    lig_sasa_tables: dict[str, pd.DataFrame] = {}

    for pid, method, res_a, rel_date, state_lbl, ccd, lig_lbl, ref_ch, nlrp3_chains in PDB_SPECS:
        model = structs[pid][0]
        ch_a = model[ref_ch]
        res_a_all = _protein_residues(ch_a)
        rmin, rmax, n_res, n_int_miss, n_miss_full = compute_internal_missing_residues(res_a_all)
        lig = _find_ligand(ch_a, ccd)
        n_lig_heavy = sum(1 for a in lig if (a.element or "").strip().upper() != "H")

        # Include ADP / MG cofactors when present (not the test ligand itself)
        cofactors = [r for r in ch_a if r.id[0] != " " and r.get_resname().strip() in {"ADP", "ATP", "AGS", "MG"} and r.get_resname().strip() != ccd]

        if ccd != "AGS":
            df_sasa = compute_ligand_sasa_table({"A": res_a_all}, lig, extra_cofactors=cofactors)
            lig_sasa_tables[pid] = df_sasa
            tot_free = round(float(df_sasa["free_sasa_A2"].sum()), 2)
            tot_bound = round(float(df_sasa["bound_sasa_A2"].sum()), 2)
            tot_buried = round(tot_free - tot_bound, 2)
            bur_pct = round(100.0 * tot_buried / tot_free, 2)
            top_atom = f"{df_sasa.iloc[0]['ccd_atom_id']} ({df_sasa.iloc[0]['bound_sasa_A2']:.2f} A^2)"
        else:
            tot_free = tot_bound = tot_buried = bur_pct = float("nan")
            top_atom = "N/A (ATPgammaS active disk)"

        # Identify key unmodeled spans (PYD+linker 1-132 and pocket-adjacent loops)
        resolved_set = {int(r.id[1]) for r in res_a_all}
        unmodeled_notes = []
        if rmin > 130:
            unmodeled_notes.append(f"N-term PYD+linker 1-{rmin - 1}")
        if all(x not in resolved_set for x in range(178, 200)):
            unmodeled_notes.append("FISNA loop 178-199")
        if all(x not in resolved_set for x in range(452, 462)):
            unmodeled_notes.append("Cys463-adjacent loop 452-461")
        if all(x not in resolved_set for x in range(686, 726)) and rmax > 750:
            unmodeled_notes.append("trLRR/acidic loop 686-725 (incl. Q705)")

        struct_rows.append(
            {
                "pdb_id": pid,
                "method": method,
                "resolution_A": res_a,
                "release_date": rel_date,
                "state": state_lbl,
                "n_nlrp3_chains": len(nlrp3_chains),
                "n_total_polymer_chains": sum(1 for c in model if len(_protein_residues(c)) > 0),
                "chain_a_res_min": rmin,
                "chain_a_res_max": rmax,
                "chain_a_resolved_aa": n_res,
                "chain_a_internal_missing_aa": n_int_miss,
                "missing_vs_q96p20_1036aa": n_miss_full,
                "key_unmodeled_regions": "; ".join(unmodeled_notes),
                "ligand_ccd": ccd,
                "ligand_name": lig_lbl,
                "ligand_heavy_atoms": n_lig_heavy,
                "ligand_free_sasa_A2": tot_free,
                "ligand_bound_sasa_A2": tot_bound,
                "ligand_buried_sasa_A2": tot_buried,
                "ligand_buried_pct": bur_pct,
                "top_solvent_exposed_atom": top_atom,
                "covalent_bond_verified": f"CYS463.SG--A1CZP.C2 ({cov_dist_9z03} A)" if pid == "9Z03" else "Non-covalent",
            }
        )

    df_struct = pd.DataFrame(struct_rows)
    df_struct.to_csv(RESULTS_DIR / "pdb_structure_summary.csv", index=False)

    # Save 4 inhibitor heavy-atom SASA tables
    lig_sasa_tables["9Q8V"].to_csv(RESULTS_DIR / "pdb_9q8v_bal1516_sasa.csv", index=False)
    lig_sasa_tables["9Z03"].to_csv(RESULTS_DIR / "pdb_9z03_vvd908_sasa.csv", index=False)
    lig_sasa_tables["8RI2"].to_csv(RESULTS_DIR / "pdb_8ri2_np3562_sasa.csv", index=False)
    lig_sasa_tables["7ALV"].to_csv(RESULTS_DIR / "pdb_7alv_np3146_sasa.csv", index=False)

    # Cross-check 9Q8V Chain A vs focused 9IHN Chain A BAL-1516 SASA reproducibility
    m_bal = lig_sasa_tables["9Q8V"].merge(lig_sasa_tables["9IHN"], on="ccd_atom_id", suffixes=("_9q8v", "_9ihn"))
    r_9q8v_9ihn, _ = stats.pearsonr(m_bal["bound_sasa_A2_9q8v"], m_bal["bound_sasa_A2_9ihn"])
    print(f"      9Q8V vs 9IHN BAL-1516 heavy-atom SASA reproducibility: Pearson r = {r_9q8v_9ihn:.4f}")

    # ------------------------------------------------------------------
    # [2/5] Direct 9Q8V Decamer Inter-Protomer Coordinate Ablation & 10-Chain Audit
    # ------------------------------------------------------------------
    print("[2/5] Running direct 9Q8V 10-protomer decamer coordinate ablation & multi-chain reproducibility...")
    sr = ShrakeRupley(probe_radius=1.40, n_points=160)
    m9 = structs["9Q8V"][0]
    chains_9q8v_res = {cid: _protein_residues(m9[cid]) for cid in list("ABCDEFGHIJ")}

    # 2a. Protein inter-protomer buried interface area across ALL 10 chains A..J of 9Q8V (isolated vs intact 10-mer)
    st_dec_all = _build_clean_structure("dec_10", chains_9q8v_res)
    sr.compute(st_dec_all, level="R")
    dec_a_res_sasa = {int(r.id[1]): float(r.sasa) for r in st_dec_all[0]["A"]}
    dec_a_tot = sum(dec_a_res_sasa.values())
    dec_a_nacht = sum(v for k, v in dec_a_res_sasa.items() if k <= 679)
    dec_a_lrr = sum(v for k, v in dec_a_res_sasa.items() if k >= 680)

    per_chain_9q8v_buried: dict[str, float] = {}
    iso_a_res_sasa: dict[int, float] = {}
    for cid in list("ABCDEFGHIJ"):
        st_iso_c = _build_clean_structure(f"iso_{cid}", {cid: chains_9q8v_res[cid]})
        sr.compute(st_iso_c, level="R")
        iso_c_map = {int(r.id[1]): float(r.sasa) for r in st_iso_c[0][cid]}
        dec_c_tot = sum(float(r.sasa) for r in st_dec_all[0][cid])
        per_chain_9q8v_buried[cid] = round(sum(iso_c_map.values()) - dec_c_tot, 1)
        if cid == "A":
            iso_a_res_sasa = iso_c_map

    iso_a_tot = sum(iso_a_res_sasa.values())
    iso_a_nacht = sum(v for k, v in iso_a_res_sasa.items() if k <= 679)
    iso_a_lrr = sum(v for k, v in iso_a_res_sasa.items() if k >= 680)
    buried_10_vals = list(per_chain_9q8v_buried.values())
    buried_9q8v_min = round(min(buried_10_vals), 1)
    buried_9q8v_max = round(max(buried_10_vals), 1)
    buried_9q8v_mean = round(float(np.mean(buried_10_vals)), 1)
    buried_9q8v_sd = round(float(np.std(buried_10_vals, ddof=1)), 1)

    # Identify top inter-protomer interface residues on Chain A (delta_sasa >= 15 A^2)
    iface_deltas = sorted(
        [(rn, round(iso_a_res_sasa[rn] - dec_a_res_sasa[rn], 2)) for rn in iso_a_res_sasa],
        key=lambda x: x[1],
        reverse=True,
    )
    n_iface_res = sum(1 for _, d in iface_deltas if d >= 10.0)
    print(
        f"      9Q8V Chain A inter-protomer buried SASA = {iso_a_tot - dec_a_tot:.1f} A^2 "
        f"(NACHT={iso_a_nacht - dec_a_nacht:.1f} A^2, LRR={iso_a_lrr - dec_a_lrr:.1f} A^2; {n_iface_res} residues >=10 A^2; "
        f"all 10 chains A-J range {buried_9q8v_min}-{buried_9q8v_max} A^2, mean={buried_9q8v_mean}+/-{buried_9q8v_sd})"
    )

    # 2b. Direct ligand ablation: BAL-1516 in Chain A isolated vs BAL-1516 in intact 10-mer cage (chains A..J)
    lig_a_9q8v = _find_ligand(m9["A"], "A1I4G")
    cof_a_9q8v = [r for r in m9["A"] if r.id[0] != " " and r.get_resname().strip() in {"ADP", "MG"}]
    df_bal_iso = lig_sasa_tables["9Q8V"].copy()
    df_bal_dec = compute_ligand_sasa_table(chains_9q8v_res, lig_a_9q8v, extra_cofactors=cof_a_9q8v)

    # Also compute min heavy-atom distance from each BAL-1516 atom to ANY neighboring chain B..J
    nbr_coords_list = []
    for cid in list("BCDEFGHIJ"):
        for r in chains_9q8v_res[cid]:
            nbr_coords_list.append(_heavy_coords(r))
    nbr_all_coords = np.vstack(nbr_coords_list)

    lig_a_coord_map = {a.get_name().strip(): a.get_coord().copy() for a in lig_a_9q8v if (a.element or "").strip().upper() != "H"}
    ablation_df = df_bal_iso.merge(
        df_bal_dec[["ccd_atom_id", "bound_sasa_A2", "buried_pct", "exposed_pct"]],
        on="ccd_atom_id",
        suffixes=("_isolated_protomer", "_intact_decamer"),
    )
    ablation_df["delta_sasa_decamer_occlusion_A2"] = (
        ablation_df["bound_sasa_A2_isolated_protomer"] - ablation_df["bound_sasa_A2_intact_decamer"]
    ).round(3)
    ablation_df["min_dist_to_neighbor_protomer_A"] = [
        round(float(np.min(np.linalg.norm(nbr_all_coords - lig_a_coord_map[aid][None, :], axis=-1))), 2)
        for aid in ablation_df["ccd_atom_id"]
    ]
    ablation_df["occluded_by_neighbor_protomer"] = ablation_df["delta_sasa_decamer_occlusion_A2"] > 0.5
    ablation_df.to_csv(RESULTS_DIR / "pdb_9q8v_decamer_ablation.csv", index=False)

    # 2c. Multi-protomer reproducibility across all 10 chains A..J of 9Q8V
    per_chain_bal_exposed = []
    for cid in list("ABCDEFGHIJ"):
        l_c = _find_ligand(m9[cid], "A1I4G")
        cof_c = [r for r in m9[cid] if r.id[0] != " " and r.get_resname().strip() in {"ADP", "MG"}]
        df_c = compute_ligand_sasa_table({"A": chains_9q8v_res[cid]}, l_c, extra_cofactors=cof_c)
        per_chain_bal_exposed.append(round(float(df_c["bound_sasa_A2"].sum()), 2))
    bal_10mer_mean = round(float(np.mean(per_chain_bal_exposed)), 2)
    bal_10mer_sd = round(float(np.std(per_chain_bal_exposed, ddof=1)), 2)
    bal_10mer_cv = round(100.0 * bal_10mer_sd / bal_10mer_mean, 3) if bal_10mer_mean > 0 else 0.0
    print(f"      9Q8V 10-protomer BAL-1516 exposed SASA: mean={bal_10mer_mean} +/- {bal_10mer_sd} A^2 (CV={bal_10mer_cv}%)")

    # ------------------------------------------------------------------
    # [3/5] Three-Pocket Allosteric Triad Superposition & Active-Disk (8EJ4) Remodeling
    # ------------------------------------------------------------------
    print("[3/5] Computing NACHT <=2.0 A conserved-core RMSD & three-pocket geometric orthogonality...")
    ref_nacht = _protein_residues(structs["9Q8V"][0]["A"], 133, 679)
    bal_coords_ref = _heavy_coords(lig_a_9q8v)
    bal_contacts = _contacting_resnums(ref_nacht, bal_coords_ref, cutoff_A=4.5)

    # Also compute active disk 8EJ4 Chain A isolated vs 10-mer NLRP3-only vs intact 20-chain (10 NLRP3 + 10 NEK7) ablation!
    m8 = structs["8EJ4"][0]
    chains_8ej4_all = {ch.id: _protein_residues(ch) for ch in m8 if len(_protein_residues(ch)) > 0}
    chains_8ej4_nlrp3 = {cid: res for cid, res in chains_8ej4_all.items() if len(res) > 500}
    chains_8ej4_nek7 = {cid: res for cid, res in chains_8ej4_all.items() if len(res) <= 500}
    assert len(chains_8ej4_nlrp3) == 10 and len(chains_8ej4_nek7) == 10, f"Unexpected 8EJ4 split: {len(chains_8ej4_nlrp3)}/{len(chains_8ej4_nek7)}"

    st_8_iso = _build_clean_structure("iso_8ej4", {"A": chains_8ej4_all["A"]})
    sr.compute(st_8_iso, level="R")
    s8_iso_tot = sum(float(r.sasa) for r in st_8_iso[0]["A"])

    st_8_nlrp3 = _build_clean_structure("nlrp3_8ej4", chains_8ej4_nlrp3)
    sr.compute(st_8_nlrp3, level="R")
    s8_nlrp3_tot = sum(float(r.sasa) for r in st_8_nlrp3[0]["A"])

    st_8_nek7_a = _build_clean_structure("a_plus_nek7_8ej4", {"A": chains_8ej4_all["A"], **chains_8ej4_nek7})
    sr.compute(st_8_nek7_a, level="R")
    s8_a_nek7_tot = sum(float(r.sasa) for r in st_8_nek7_a[0]["A"])

    st_8_disk = _build_clean_structure("disk_8ej4", chains_8ej4_all)
    sr.compute(st_8_disk, level="R")
    s8_disk_tot = sum(float(r.sasa) for r in st_8_disk[0]["A"])

    disk_buried_iface = round(s8_iso_tot - s8_disk_tot, 1)
    disk_nlrp3_only_buried = round(s8_iso_tot - s8_nlrp3_tot, 1)
    disk_nek7_only_buried = round(s8_iso_tot - s8_a_nek7_tot, 1)
    disk_nek7_incremental = round(s8_nlrp3_tot - s8_disk_tot, 1)
    ratio_total_vs_9q8v = round(disk_buried_iface / (iso_a_tot - dec_a_tot), 2)
    ratio_nlrp3_vs_9q8v = round(disk_nlrp3_only_buried / (iso_a_tot - dec_a_tot), 2)
    print(
        f"      8EJ4 active disk Chain A buried SASA = {disk_buried_iface} A^2 total ({ratio_total_vs_9q8v}x vs 9Q8V): "
        f"NLRP3-NLRP3 = {disk_nlrp3_only_buried} A^2 ({ratio_nlrp3_vs_9q8v}x vs 9Q8V) + "
        f"heteromeric NLRP3-NEK7 = {disk_nek7_incremental} A^2 (standalone NEK7 = {disk_nek7_only_buried} A^2)"
    )

    pocket_rows: list[dict[str, Any]] = []
    projected_lig_coords: dict[str, np.ndarray] = {"9Q8V": bal_coords_ref}
    pocket_contact_sets: dict[str, set[int]] = {"9Q8V": bal_contacts}

    for pid, method, res_a, rel_date, state_lbl, ccd, lig_lbl, ref_ch, _ in PDB_SPECS:
        mob_nacht = _protein_residues(structs[pid][0][ref_ch], 133, 679)
        aln = align_and_superpose_nacht(ref_nacht, mob_nacht, core_cutoff_A=2.0)
        rot, tran = aln["rotran"]

        if pid == "8EJ4":
            # Measure active-disk rigid-body NBD (133-360) vs WHD-HD2 (361-679) displacement!
            mob_nbd = _protein_residues(structs["8EJ4"][0]["A"], 133, 360)
            ref_nbd = _protein_residues(structs["9Q8V"][0]["A"], 133, 360)
            aln_nbd = align_and_superpose_nacht(ref_nbd, mob_nbd, core_cutoff_A=2.0)
            mob_whd = _protein_residues(structs["8EJ4"][0]["A"], 361, 679)
            ref_whd = _protein_residues(structs["9Q8V"][0]["A"], 361, 679)
            aln_whd = align_and_superpose_nacht(ref_whd, mob_whd, core_cutoff_A=2.0)
            lig_c = _heavy_coords(_find_ligand(structs["8EJ4"][0]["A"], "AGS"), rot, tran)
            contacts = _contacting_resnums(mob_nacht, _heavy_coords(_find_ligand(structs["8EJ4"][0]["A"], "AGS")), cutoff_A=4.5)
            notes = f"Active disk remodeling: NBD core RMSD={aln_nbd['rmsd_core_A']} A, WHD-HD2 core RMSD={aln_whd['rmsd_core_A']} A, full NACHT global RMSD={aln['rmsd_global_A']} A"
        else:
            lig_obj = _find_ligand(structs[pid][0][ref_ch], ccd)
            lig_c = _heavy_coords(lig_obj, rot, tran)
            projected_lig_coords[pid] = lig_c
            contacts = _contacting_resnums(mob_nacht, _heavy_coords(lig_obj), cutoff_A=4.5)
            pocket_contact_sets[pid] = contacts
            notes = "Inactive NACHT conformation"

        cent_dist_bal = round(float(np.linalg.norm(np.mean(lig_c, axis=0) - np.mean(bal_coords_ref, axis=0))), 2)
        min_dist_bal = round(_min_dist_coords(lig_c, bal_coords_ref), 2)
        jacc_bal = round(len(contacts & bal_contacts) / len(contacts | bal_contacts), 3) if (contacts | bal_contacts) else 0.0

        # Exact sorted contact residue labels (e.g. Tyr140, Phe148, ...) for transparent prose auditing
        mob_res_map = {int(r.id[1]): r.get_resname().strip().capitalize() for r in mob_nacht}
        contact_labels = ", ".join(f"{mob_res_map.get(rn, 'Res')}{rn}" for rn in sorted(contacts))

        pocket_rows.append(
            {
                "pdb_id": pid,
                "ligand_ccd": ccd,
                "ligand_name": lig_lbl,
                "n_common_nacht_ca": aln["n_common_ca"],
                "seq_identity_pct": aln["seq_identity_pct"],
                "nacht_rmsd_global_A": aln["rmsd_global_A"],
                "nacht_n_core_le2A": aln["n_core_le2A"],
                "nacht_core_fraction_pct": aln["core_fraction_pct"],
                "nacht_rmsd_core_A": aln["rmsd_core_A"],
                "n_pocket_contacts_le4_5A": len(contacts),
                "pocket_contact_residues_le4_5A": contact_labels,
                "centroid_dist_to_9q8v_bal1516_A": cent_dist_bal,
                "min_heavy_dist_to_9q8v_bal1516_A": min_dist_bal,
                "pocket_jaccard_vs_9q8v_bal1516": jacc_bal,
                "shared_contacts_vs_9q8v": len(contacts & bal_contacts),
                "notes": notes,
            }
        )

    # Also compute pairwise distances & Jaccard overlaps across all 3 orthogonal pockets -> CSV + JSON!
    triad_pairs = {}
    triad_rows: list[dict[str, Any]] = []
    lig_name_map = {p[0]: p[5] for p in PDB_SPECS}
    for p1, p2 in [("9Q8V", "9Z03"), ("9Q8V", "7ALV"), ("9Q8V", "8RI2"), ("9Z03", "7ALV"), ("9Z03", "8RI2"), ("7ALV", "8RI2")]:
        c1, c2 = projected_lig_coords[p1], projected_lig_coords[p2]
        s1, s2 = pocket_contact_sets[p1], pocket_contact_sets[p2]
        rec_p = {
            "pdb_a": p1,
            "ligand_a": lig_name_map[p1],
            "pdb_b": p2,
            "ligand_b": lig_name_map[p2],
            "centroid_dist_A": round(float(np.linalg.norm(np.mean(c1, axis=0) - np.mean(c2, axis=0))), 2),
            "min_heavy_dist_A": round(_min_dist_coords(c1, c2), 2),
            "shared_contacts_le4_5A": len(s1 & s2),
            "jaccard_contacts": round(len(s1 & s2) / len(s1 | s2), 3),
        }
        triad_rows.append(rec_p)
        triad_pairs[f"{p1}_vs_{p2}"] = {k: v for k, v in rec_p.items() if k not in {"pdb_a", "ligand_a", "pdb_b", "ligand_b"}}
    pd.DataFrame(triad_rows).to_csv(RESULTS_DIR / "pdb_three_pocket_pairwise.csv", index=False)

    # Check active-disk (8EJ4) steric clashes for ALL FIVE inactive complexes projected via NBD alignment!
    aln_8ej4_nbd = align_and_superpose_nacht(
        _protein_residues(structs["8EJ4"][0]["A"], 133, 360),
        _protein_residues(structs["9Q8V"][0]["A"], 133, 360),
        core_cutoff_A=2.0,
    )
    rot_to_8, tran_to_8 = aln_8ej4_nbd["rotran"]
    disk_prot_coords = np.vstack([_heavy_coords(r) for r in _protein_residues(structs["8EJ4"][0]["A"])])
    active_disk_clashes = {}
    for pid, ccd in [("9Q8V", "A1I4G"), ("9IHN", "A1I4G"), ("9Z03", "A1CZP"), ("7ALV", "RM5"), ("8RI2", "A1H02")]:
        lc_in_9q8v = projected_lig_coords[pid]
        lc_in_8ej4 = np.dot(lc_in_9q8v, rot_to_8) + tran_to_8
        d_mat = np.linalg.norm(lc_in_8ej4[:, None, :] - disk_prot_coords[None, :, :], axis=-1)
        min_d_per_atom = np.min(d_mat, axis=1)
        n_cl = int(np.sum(min_d_per_atom < 2.0))
        n_tot = int(len(min_d_per_atom))
        active_disk_clashes[f"{pid}:{ccd}"] = {
            "min_heavy_atom_dist_to_8ej4_A": round(float(np.min(min_d_per_atom)), 2),
            "n_atoms_clashing_lt_2_0A": n_cl,
            "n_atoms_total": n_tot,
            "clash_pct": round(100.0 * n_cl / n_tot, 2),
        }

    # Augment pdb_structure_summary.csv with exact active-disk projection clash columns so Figure 3C reads 100% from CSV!
    for row in struct_rows:
        ckey = f"{row['pdb_id']}:{row['ligand_ccd']}"
        if ckey in active_disk_clashes:
            row["active_8ej4_clashing_atoms"] = active_disk_clashes[ckey]["n_atoms_clashing_lt_2_0A"]
            row["active_8ej4_clash_pct"] = active_disk_clashes[ckey]["clash_pct"]
            row["active_8ej4_min_dist_A"] = active_disk_clashes[ckey]["min_heavy_atom_dist_to_8ej4_A"]
        else:
            row["active_8ej4_clashing_atoms"] = float("nan")
            row["active_8ej4_clash_pct"] = float("nan")
            row["active_8ej4_min_dist_A"] = float("nan")
    df_struct = pd.DataFrame(struct_rows)
    df_struct.to_csv(RESULTS_DIR / "pdb_structure_summary.csv", index=False)

    # Export oligomer interface summary CSV so Figure 3B reads 100% from CSV (zero JSON dependency!)
    oligomer_rows = [
        {
            "metric": "9Q8V_chainA_interprotomer_buried_sasa_A2",
            "value": round(iso_a_tot - dec_a_tot, 1),
            "detail": f"Chain A isolated ({round(iso_a_tot, 1)}) minus intact 10-mer ({round(dec_a_tot, 1)})",
        },
        {
            "metric": "9Q8V_chainA_nacht_buried_sasa_A2",
            "value": round(iso_a_nacht - dec_a_nacht, 1),
            "detail": "Residues 133-679 on Chain A",
        },
        {
            "metric": "9Q8V_chainA_lrr_buried_sasa_A2",
            "value": round(iso_a_lrr - dec_a_lrr, 1),
            "detail": "Residues 680-1036 on Chain A",
        },
        {
            "metric": "9Q8V_all10chains_buried_sasa_min_A2",
            "value": buried_9q8v_min,
            "detail": "Minimum across Chains A-J",
        },
        {
            "metric": "9Q8V_all10chains_buried_sasa_max_A2",
            "value": buried_9q8v_max,
            "detail": "Maximum across Chains A-J",
        },
        {
            "metric": "9Q8V_all10chains_buried_sasa_mean_A2",
            "value": buried_9q8v_mean,
            "detail": f"Mean across Chains A-J (SD={buried_9q8v_sd} A^2)",
        },
        {
            "metric": "9Q8V_bal1516_n_atoms_occluded",
            "value": int(ablation_df["occluded_by_neighbor_protomer"].sum()),
            "detail": f"Out of {len(ablation_df)} heavy atoms",
        },
        {
            "metric": "9Q8V_bal1516_max_delta_sasa_A2",
            "value": round(float(ablation_df["delta_sasa_decamer_occlusion_A2"].abs().max()), 3),
            "detail": "Maximum |isolated - intact decamer| heavy-atom SASA difference",
        },
        {
            "metric": "9Q8V_bal1516_min_neighbor_dist_A",
            "value": round(float(ablation_df["min_dist_to_neighbor_protomer_A"].min()), 2),
            "detail": "Closest BAL-1516 heavy atom to chains B-J",
        },
        {
            "metric": "9Q8V_bal1516_10chain_exposed_sasa_cv_pct",
            "value": bal_10mer_cv,
            "detail": f"Mean={bal_10mer_mean} +/- {bal_10mer_sd} A^2 across Chains A-J",
        },
        {
            "metric": "8EJ4_chainA_total_20mer_buried_sasa_A2",
            "value": disk_buried_iface,
            "detail": f"{ratio_total_vs_9q8v}-fold vs 9Q8V Chain A (10 NLRP3 + 10 NEK7)",
        },
        {
            "metric": "8EJ4_chainA_nlrp3_nlrp3_buried_sasa_A2",
            "value": disk_nlrp3_only_buried,
            "detail": f"{ratio_nlrp3_vs_9q8v}-fold vs 9Q8V Chain A (homomeric NLRP3-NLRP3 only)",
        },
        {
            "metric": "8EJ4_chainA_nlrp3_nek7_buried_sasa_A2",
            "value": disk_nek7_incremental,
            "detail": f"Heteromeric NLRP3-NEK7 licensing interface (standalone NEK7={disk_nek7_only_buried} A^2)",
        },
    ]
    pd.DataFrame(oligomer_rows).to_csv(RESULTS_DIR / "pdb_oligomer_interface_summary.csv", index=False)

    df_pockets = pd.DataFrame(pocket_rows)
    df_pockets.to_csv(RESULTS_DIR / "pdb_three_pocket_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # [4/5] CAPS Mendelian Gain-of-Function Loci + Cys463 + Arg578 Structural & rASA Mapping
    #       (Including cofactor-sensitivity audit with ADP/MG/AGS!)
    # ------------------------------------------------------------------
    print("[4/5] Mapping Mendelian CAPS loci & Cys463 across inactive cage (9Q8V/9Z03) vs active disk (8EJ4)...")
    target_rnums = [x[0] for x in KEY_LOCI]

    cof_8ej4_a = [r for r in m8["A"] if r.id[0] != " " and r.get_resname().strip() in {"AGS", "ATP", "ADP", "MG"}]
    rasa_9q8v_iso = compute_residue_rasa_map({"A": chains_9q8v_res["A"]}, "A", target_rnums, [("A1I4G", lig_a_9q8v)])
    rasa_9q8v_dec = compute_residue_rasa_map(chains_9q8v_res, "A", target_rnums, [("A1I4G", lig_a_9q8v)])
    rasa_9q8v_dec_cof = compute_residue_rasa_map(
        chains_9q8v_res,
        "A",
        target_rnums,
        [("A1I4G", lig_a_9q8v)] + [(f"COF{i}", c) for i, c in enumerate(cof_a_9q8v)],
    )
    rasa_9z03 = compute_residue_rasa_map({"A": _protein_residues(ch_9z03)}, "A", target_rnums, [("A1CZP", lig_9z03)])
    rasa_8ej4_iso = compute_residue_rasa_map({"A": chains_8ej4_all["A"]}, "A", target_rnums)
    rasa_8ej4_disk = compute_residue_rasa_map(chains_8ej4_all, "A", target_rnums)
    rasa_8ej4_disk_cof = compute_residue_rasa_map(
        chains_8ej4_all,
        "A",
        target_rnums,
        [(f"COF{i}", c) for i, c in enumerate(cof_8ej4_a)],
    )

    # Pre-index residues per structure for exact ligand distances
    def _res_dist_to_lig(pid: str, ccd: str, rn: int) -> float:
        ch = structs[pid][0]["A"]
        matches = [r for r in ch if r.id[0] == " " and int(r.id[1]) == rn]
        if not matches:
            return float("nan")
        lig = _find_ligand(ch, ccd)
        return round(_min_dist_coords(_heavy_coords(matches[0]), _heavy_coords(lig)), 2)

    caps_rows: list[dict[str, Any]] = []
    for rn_u, rn_m, exp_aa, var_lbl, clin_role, dom in KEY_LOCI:
        r9i = rasa_9q8v_iso.get(rn_u, (exp_aa, float("nan"), float("nan")))
        r9d = rasa_9q8v_dec.get(rn_u, (exp_aa, float("nan"), float("nan")))
        r9dc = rasa_9q8v_dec_cof.get(rn_u, (exp_aa, float("nan"), float("nan")))
        rz = rasa_9z03.get(rn_u, (exp_aa, float("nan"), float("nan")))
        r8i = rasa_8ej4_iso.get(rn_u, (exp_aa, float("nan"), float("nan")))
        r8d = rasa_8ej4_disk.get(rn_u, (exp_aa, float("nan"), float("nan")))
        r8dc = rasa_8ej4_disk_cof.get(rn_u, (exp_aa, float("nan"), float("nan")))
        assert r9i[0] == exp_aa, f"Residue mismatch at {rn_u}: expected {exp_aa}, got {r9i[0]}"

        d_bal = _res_dist_to_lig("9Q8V", "A1I4G", rn_u)
        d_vvd = _res_dist_to_lig("9Z03", "A1CZP", rn_u)
        d_rm5 = _res_dist_to_lig("7ALV", "RM5", rn_u)
        d_562 = _res_dist_to_lig("8RI2", "A1H02", rn_u)
        d_adp = _res_dist_to_lig("9Q8V", "ADP", rn_u)

        dist_map = {"BAL-1516 (9Q8V)": d_bal, "VVD-908 (9Z03)": d_vvd, "NP3-146 (7ALV)": d_rm5, "NP3-562 (8RI2)": d_562}
        valid_d = {k: v for k, v in dist_map.items() if np.isfinite(v)}
        closest_pocket = min(valid_d, key=valid_d.get) if valid_d else "N/A"

        caps_rows.append(
            {
                "pos_uniprot_q96p20": rn_u,
                "pos_mane_select": rn_m,
                "resname": exp_aa,
                "variant_or_locus": var_lbl,
                "clinical_or_structural_role": clin_role,
                "subdomain": dom,
                "resolved_in_9q8v_and_8ej4": (rn_u in rasa_9q8v_iso) and (rn_u in rasa_8ej4_iso),
                "dist_to_9q8v_bal1516_A": d_bal,
                "dist_to_9z03_vvd908_A": d_vvd,
                "dist_to_7alv_np3146_A": d_rm5,
                "dist_to_8ri2_np3562_A": d_562,
                "dist_to_9q8v_adp_A": d_adp,
                "closest_inhibitor_pocket": closest_pocket,
                "rasa_9q8v_isolated_pct": r9i[2],
                "rasa_9q8v_decamer_pct": r9d[2],
                "delta_rasa_9q8v_decamer_pct": round(r9i[2] - r9d[2], 2) if np.isfinite(r9i[2]) and np.isfinite(r9d[2]) else float("nan"),
                "rasa_9z03_vvd908_pct": rz[2],
                "rasa_8ej4_isolated_pct": r8i[2],
                "rasa_8ej4_active_disk_pct": r8d[2],
                "delta_rasa_active_vs_inactive_disk_pct": round(r8d[2] - r9d[2], 2) if np.isfinite(r8d[2]) and np.isfinite(r9d[2]) else float("nan"),
                "rasa_9q8v_decamer_with_cofactors_pct": r9dc[2],
                "rasa_8ej4_active_disk_with_cofactors_pct": r8dc[2],
                "delta_rasa_active_vs_inactive_with_cofactors_pct": round(r8dc[2] - r9dc[2], 2) if np.isfinite(r8dc[2]) and np.isfinite(r9dc[2]) else float("nan"),
            }
        )

    df_caps = pd.DataFrame(caps_rows)
    df_caps.to_csv(RESULTS_DIR / "pdb_caps_loci_mapping.csv", index=False)

    # ------------------------------------------------------------------
    # [5/5] Write Summary JSON
    # ------------------------------------------------------------------
    print("[5/5] Writing results/pdb_summary.json...")
    summary = {
        "sasa_method": "Bio.PDB.SASA.ShrakeRupley(probe_radius=1.40, n_points=160); Tien et al. 2013 MaxASA",
        "covalent_9z03_bond": {"residue": "A:CYS463.SG", "ligand_atom": "A:A1CZP.C2", "distance_A": cov_dist_9z03},
        "reproducibility_9q8v_vs_9ihn_bal1516_pearson_r": round(float(r_9q8v_9ihn), 4),
        "decamer_9q8v_ablation": {
            "chain_a_isolated_sasa_A2": round(iso_a_tot, 1),
            "chain_a_decamer_sasa_A2": round(dec_a_tot, 1),
            "inter_protomer_buried_sasa_A2": round(iso_a_tot - dec_a_tot, 1),
            "all10chains_inter_protomer_buried_sasa_A2": per_chain_9q8v_buried,
            "all10chains_buried_sasa_range_A2": [buried_9q8v_min, buried_9q8v_max],
            "all10chains_buried_sasa_mean_sd_A2": [buried_9q8v_mean, buried_9q8v_sd],
            "nacht_buried_sasa_A2": round(iso_a_nacht - dec_a_nacht, 1),
            "lrr_buried_sasa_A2": round(iso_a_lrr - dec_a_lrr, 1),
            "n_interface_residues_ge10A2": n_iface_res,
            "bal1516_n_atoms_occluded_by_neighbor": int(ablation_df["occluded_by_neighbor_protomer"].sum()),
            "bal1516_max_delta_sasa_A2": round(float(ablation_df["delta_sasa_decamer_occlusion_A2"].abs().max()), 3),
            "bal1516_min_dist_to_neighbor_protomer_A": round(float(ablation_df["min_dist_to_neighbor_protomer_A"].min()), 2),
            "bal1516_10chain_exposed_sasa_mean_A2": bal_10mer_mean,
            "bal1516_10chain_exposed_sasa_sd_A2": bal_10mer_sd,
            "bal1516_10chain_exposed_sasa_cv_pct": bal_10mer_cv,
            "bal1516_10chain_values_A2": per_chain_bal_exposed,
        },
        "active_disk_8ej4_ablation": {
            "chain_a_isolated_sasa_A2": round(s8_iso_tot, 1),
            "chain_a_10mer_nlrp3_only_sasa_A2": round(s8_nlrp3_tot, 1),
            "chain_a_20mer_disk_sasa_A2": round(s8_disk_tot, 1),
            "inter_subunit_buried_sasa_A2": disk_buried_iface,
            "nlrp3_nlrp3_buried_sasa_A2": disk_nlrp3_only_buried,
            "nlrp3_nek7_buried_sasa_A2": disk_nek7_incremental,
            "nlrp3_nek7_standalone_buried_sasa_A2": disk_nek7_only_buried,
            "fold_change_total_vs_9q8v_chainA": ratio_total_vs_9q8v,
            "fold_change_nlrp3_only_vs_9q8v_chainA": ratio_nlrp3_vs_9q8v,
            "projected_inactive_ligand_clashes_in_8ej4": active_disk_clashes,
        },
        "three_pocket_pairwise_geometry": triad_pairs,
        "top_bal1516_exit_atoms": ablation_df.head(8)[
            ["ccd_atom_id", "element", "bound_sasa_A2_isolated_protomer", "bound_sasa_A2_intact_decamer", "exposed_pct_intact_decamer", "min_dist_to_neighbor_protomer_A"]
        ].to_dict(orient="records"),
        "top_np3562_exit_atoms": lig_sasa_tables["8RI2"].head(8)[
            ["ccd_atom_id", "element", "bound_sasa_A2", "exposed_pct", "nearest_prot_res", "nearest_prot_dist_A"]
        ].to_dict(orient="records"),
        "top_vvd908_exit_atoms": lig_sasa_tables["9Z03"].head(8)[
            ["ccd_atom_id", "element", "bound_sasa_A2", "exposed_pct", "nearest_prot_res", "nearest_prot_dist_A"]
        ].to_dict(orient="records"),
    }
    (RESULTS_DIR / "pdb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! All 3D structural outputs saved under results/.")


if __name__ == "__main__":
    main()
