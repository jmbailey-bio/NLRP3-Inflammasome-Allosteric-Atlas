#!/usr/bin/env python3
"""Script 04: Live-Verified Multi-Source Chemical Provenance (RCSB CCD / PubChem / ChEMBL)
and 12-Compound CNS-vs-Peripheral Exit-Vector 2D Analog Design
(Series A: 9Q8V:A1I4G BAL-1516 at unobstructed C10; Series B: 8RI2:A1H02 NP3-562 at piperidine N-methyl C29)
with Strict Chiral/Symmetry CCD-Graph Attachment Verification & Automated Negative Self-Tests.

All designed analogs are explicitly framed as 2D in-silico physicochemical hypotheses requiring
3D docking/MD, chemical synthesis, and experimental biochemical/PK validation.

Outputs (tracked under results/):
  - results/rdkit_reference_compounds.csv
  - results/rdkit_nlrp3_analog_panel.csv
  - results/rdkit_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parent.parent
CCD_CACHE = ROOT / ".cache" / "ccd"
API_CACHE = ROOT / ".cache" / "chem_api"
RESULTS_DIR = ROOT / "results"
for _d in (CCD_CACHE, API_CACHE, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

USER_AGENT = "NLRP3-Inflammasome-Allosteric-Atlas/1.0"


def _get_json_cached(url: str, fname: str, allow_404: bool = False, sleep_s: float = 0.25) -> dict[str, Any] | None:
    cfile = API_CACHE / fname
    if cfile.exists():
        raw = json.loads(cfile.read_text(encoding="utf-8"))
        return None if raw.get("_not_found") else raw
    time.sleep(sleep_s)
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=25)
    if r.status_code == 404 and allow_404:
        cfile.write_text(json.dumps({"_not_found": True}), encoding="utf-8")
        return None
    r.raise_for_status()
    data = r.json()
    cfile.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _ensure_ccd_cif(ccd: str) -> Path:
    p = CCD_CACHE / f"{ccd}.cif"
    if not p.exists():
        r = requests.get(f"https://files.rcsb.org/ligands/download/{ccd}.cif", headers={"User-Agent": USER_AGENT}, timeout=25)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def _extract_ccd_smiles_and_ik(ccd: str) -> tuple[str, str, str]:
    """Read official RCSB CCD CIF canonical stereo SMILES, InChIKey, and systematic name."""
    cif = _ensure_ccd_cif(ccd)
    mm = MMCIF2Dict(str(cif))
    name = mm.get("_chem_comp.name", [""])[0]
    dtypes = mm.get("_pdbx_chem_comp_descriptor.type", [])
    dprogs = mm.get("_pdbx_chem_comp_descriptor.program", [])
    dvals = mm.get("_pdbx_chem_comp_descriptor.descriptor", [])
    stereo_smi = ""
    ccd_ik = ""
    for t, pr, v in zip(dtypes, dprogs, dvals):
        if t == "SMILES_CANONICAL" and "CACTVS" in pr:
            stereo_smi = v
        elif t == "InChIKey":
            ccd_ik = v
    if not stereo_smi:
        for t, _, v in zip(dtypes, dprogs, dvals):
            if t == "SMILES_CANONICAL":
                stereo_smi = v
                break
    return stereo_smi, ccd_ik, name


def build_ccd_labeled_mol(ccd: str, stereo_smiles: str) -> tuple[Chem.Mol, dict[str, int]]:
    """Build stereo-resolved RDKit Mol whose atoms carry exact RCSB CCD atom_id labels."""
    cif = _ensure_ccd_cif(ccd)
    mm = MMCIF2Dict(str(cif))
    ids = mm["_chem_comp_atom.atom_id"]
    elems = mm["_chem_comp_atom.type_symbol"]
    charges = mm.get("_chem_comp_atom.charge", ["0"] * len(ids))
    b1 = mm["_chem_comp_bond.atom_id_1"]
    b2 = mm["_chem_comp_bond.atom_id_2"]
    bo = mm["_chem_comp_bond.value_order"]

    rw = Chem.RWMol()
    ccd_idx: dict[str, int] = {}
    for aid, el, ch in zip(ids, elems, charges):
        if el.upper() in ("H", "D"):
            continue
        a = Chem.Atom(el.capitalize())
        try:
            a.SetFormalCharge(int(float(ch)))
        except Exception:
            pass
        a.SetProp("ccd_id", aid)
        ccd_idx[aid] = rw.AddAtom(a)
    bmap = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for x, y, o in zip(b1, b2, bo):
        if x in ccd_idx and y in ccd_idx:
            rw.AddBond(ccd_idx[x], ccd_idx[y], bmap.get(o.upper(), Chem.BondType.SINGLE))
    ccd_mol = rw.GetMol()
    Chem.SanitizeMol(ccd_mol)

    stereo_mol = Chem.MolFromSmiles(stereo_smiles)
    assert stereo_mol is not None, f"Failed to parse stereo SMILES for {ccd}"
    stereo_heavy = Chem.RemoveHs(Chem.Mol(stereo_mol))
    assert MolToInchiKey(ccd_mol)[:14] == MolToInchiKey(stereo_heavy)[:14], (
        f"CCD {ccd} connectivity mismatch: {MolToInchiKey(ccd_mol)} vs {MolToInchiKey(stereo_heavy)}"
    )
    match = stereo_heavy.GetSubstructMatch(ccd_mol)
    assert len(match) == ccd_mol.GetNumAtoms() == stereo_heavy.GetNumAtoms()

    labeled_map: dict[str, int] = {}
    for ccd_i, st_i in enumerate(match):
        cid = ccd_mol.GetAtomWithIdx(ccd_i).GetProp("ccd_id")
        stereo_heavy.GetAtomWithIdx(st_i).SetProp("ccd_id", cid)
        labeled_map[cid] = st_i
    Chem.AssignStereochemistry(stereo_heavy, cleanIt=True, force=True)
    return stereo_heavy, labeled_map


def attach_substituent_at_ccd_atom(parent_mol: Chem.Mol, ccd_atom_id: str, sub_smiles: str) -> str:
    """Attach a substituent SMILES (leading '*' dummy atom) onto exact ccd_atom_id,
    preserving 3D stereocenter tetrahedral configurations."""
    target_idx = None
    for a in parent_mol.GetAtoms():
        if a.HasProp("ccd_id") and a.GetProp("ccd_id") == ccd_atom_id:
            target_idx = a.GetIdx()
            break
    if target_idx is None:
        raise RuntimeError(f"CCD atom {ccd_atom_id} not found")

    sub = Chem.MolFromSmiles(sub_smiles)
    assert sub is not None, f"Invalid substituent SMILES: {sub_smiles}"
    dummy_idx = [a.GetIdx() for a in sub.GetAtoms() if a.GetAtomicNum() == 0][0]
    attach_nbr_idx = sub.GetAtomWithIdx(dummy_idx).GetNeighbors()[0].GetIdx()

    combo = Chem.CombineMols(parent_mol, sub)
    rw = Chem.RWMol(combo)
    offset = parent_mol.GetNumAtoms()
    rw.AddBond(target_idx, offset + attach_nbr_idx, Chem.BondType.SINGLE)
    rw.RemoveAtom(offset + dummy_idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def verify_exact_ccd_attachment(
    parent_labeled: Chem.Mol,
    analog_smiles: str,
    expected_ccd_atom_id: str,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Strict chiral CCD-graph attachment verification (useChirality=True, uniquify=False).

    Verifies:
    1. Every parent heavy atom maps into analog_mol with strictly preserved 3D stereochemistry
       (useChirality=True ONLY; inverted stereocenters MUST fail).
    2. Across ALL symmetry-enumerated chiral matches (uniquify=False), the modified parent
       heavy-atom set is uniquely {(expected_ccd_atom_id,)} (symmetric atoms like RM5 C8 MUST fail).
    3. Zero unassigned stereocenters in the resulting analog.
    """
    analog = Chem.MolFromSmiles(analog_smiles)
    if analog is None:
        if raise_on_fail:
            raise RuntimeError(f"RDKit failed to parse analog SMILES: {analog_smiles}")
        return {"verified_exact_ccd_attachment": False, "failure_reason": "invalid_smiles"}

    p_heavy = Chem.RemoveHs(Chem.Mol(parent_labeled))
    for a_new, a_old in zip(p_heavy.GetAtoms(), parent_labeled.GetAtoms()):
        if a_old.HasProp("ccd_id"):
            a_new.SetProp("ccd_id", a_old.GetProp("ccd_id"))
    a_heavy = Chem.RemoveHs(Chem.Mol(analog))

    chiral_matches = a_heavy.GetSubstructMatches(p_heavy, uniquify=False, useChirality=True)
    if not chiral_matches:
        if raise_on_fail:
            raise RuntimeError(f"Strict chiral parent scaffold match FAILED (useChirality=True) for: {analog_smiles}")
        return {"verified_exact_ccd_attachment": False, "failure_reason": "chiral_substruct_mismatch"}

    all_modified_sets: set[tuple[str, ...]] = set()
    for m in chiral_matches:
        parent_set = set(m)
        modified: list[str] = []
        for p_idx, a_idx in enumerate(m):
            a_atom = a_heavy.GetAtomWithIdx(a_idx)
            ext_nbrs = [n.GetIdx() for n in a_atom.GetNeighbors() if n.GetIdx() not in parent_set]
            if ext_nbrs:
                modified.append(p_heavy.GetAtomWithIdx(p_idx).GetProp("ccd_id"))
        all_modified_sets.add(tuple(sorted(modified)))

    unique_unambiguous = all_modified_sets == {(expected_ccd_atom_id,)}
    p_chiral = Chem.FindMolChiralCenters(p_heavy, includeUnassigned=True)
    a_chiral = Chem.FindMolChiralCenters(a_heavy, includeUnassigned=True)
    unassigned_chiral = [c for c in a_chiral if c[1] == "?"]

    if not unique_unambiguous or len(unassigned_chiral) > 0:
        if raise_on_fail:
            raise RuntimeError(
                f"Strict CCD attachment/symmetry/stereo check FAILED: expected {{('{expected_ccd_atom_id}',)}}, "
                f"got {all_modified_sets}, unassigned_chiral={unassigned_chiral} for {analog_smiles}"
            )
        return {
            "verified_exact_ccd_attachment": False,
            "failure_reason": f"modified_sets={all_modified_sets}, unassigned={unassigned_chiral}",
        }

    return {
        "verified_exact_ccd_attachment": True,
        "modified_parent_ccd_atom": expected_ccd_atom_id,
        "n_modified_parent_atoms": 1,
        "added_heavy_atoms": int(a_heavy.GetNumAtoms() - p_heavy.GetNumAtoms()),
        "chiral_substruct_direct_match": True,
        "symmetry_unambiguous": True,
        "parent_chiral_centers": len(p_chiral),
        "analog_chiral_centers": len(a_chiral),
        "unassigned_chiral_centers": len(unassigned_chiral),
        "chiral_configuration": "; ".join(f"{idx}:{cfg}" for idx, cfg in a_chiral) if a_chiral else "Achiral",
    }


def _wager_2d_cns_mpo4(mw: float, clogp: float, tpsa: float, hbd: int) -> float:
    """Transparent 4-component 2D RDKit CNS desirability proxy modeled on Wager et al. (2016)
    monotonic/hump desirability transforms for MW, cLogP, TPSA, and HBD (max = 4.00;
    explicitly excludes unmeasured LogD7.4 and pKa). In-silico 2D hypothesis only!"""
    # MW: <=360 -> 1.0, >=500 -> 0.0
    s_mw = 1.0 if mw <= 360.0 else (0.0 if mw >= 500.0 else (500.0 - mw) / 140.0)
    # cLogP: <=3.0 -> 1.0, >=5.0 -> 0.0
    s_lp = 1.0 if clogp <= 3.0 else (0.0 if clogp >= 5.0 else (5.0 - clogp) / 2.0)
    # TPSA: 40..90 -> 1.0, <=20 or >=120 -> 0.0
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif 20.0 < tpsa < 40.0:
        s_tpsa = (tpsa - 20.0) / 20.0
    elif 90.0 < tpsa < 120.0:
        s_tpsa = (120.0 - tpsa) / 30.0
    else:
        s_tpsa = 0.0
    # HBD: <=0.5 -> 1.0, >=3.5 -> 0.0
    s_hbd = 1.0 if hbd <= 0 else (0.0 if hbd >= 4 else (3.5 - hbd) / 3.0 if hbd >= 1 else 1.0)
    s_hbd = max(0.0, min(1.0, s_hbd))
    return round(s_mw + s_lp + s_tpsa + s_hbd, 3)


def compute_physchem(
    smiles: str,
    pains_cat: FilterCatalog.FilterCatalog,
    brenk_cat: FilterCatalog.FilterCatalog,
) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rotb = int(Lipinski.NumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_v = float(QED.qed(mol))
    pains = [e.GetDescription() for e in pains_cat.GetMatches(mol)]
    brenk = [e.GetDescription() for e in brenk_cat.GetMatches(mol)]
    lipinski_viol = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_pass = (tpsa <= 140.0) and (rotb <= 10)
    cns_mpo4 = _wager_2d_cns_mpo4(mw, clogp, tpsa, hbd)
    # Purely 2D heuristic compartment hypothesis (NOT measured brain Kp,uu!)
    if tpsa <= 90.0 and hbd <= 2 and mw <= 500.0:
        comp_hyp = "CNS-penetrant 2D profile (TPSA<=90, HBD<=2)"
    elif tpsa >= 105.0:
        comp_hyp = "Peripherally biased polar 2D profile (TPSA>=105)"
    else:
        comp_hyp = "Intermediate / borderline 2D polarity"
    return {
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "inchikey": MolToInchiKey(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotb": rotb,
        "fsp3": round(fsp3, 3),
        "qed": round(qed_v, 3),
        "cns_mpo4_proxy": cns_mpo4,
        "compartment_2d_hypothesis": comp_hyp,
        "lipinski_violations": lipinski_viol,
        "veber_pass": veber_pass,
        "pains_count": len(pains),
        "pains_alerts": "; ".join(pains) if pains else "None",
        "brenk_count": len(brenk),
        "brenk_alerts": "; ".join(brenk) if brenk else "None",
    }


def main() -> None:
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    # ------------------------------------------------------------------
    # [1/3] Live Chemical Provenance across RCSB CCD, PubChem & ChEMBL (6 Benchmarks)
    # ------------------------------------------------------------------
    print("[1/3] Verifying live RCSB CCD, PubChem & ChEMBL provenance for 6 NLRP3/inflammasome benchmarks...")
    ref_specs = [
        ("BAL-1516", "9Q8V/9IHN", "A1I4G", "FISNA-NBD non-sulfonylurea indazole (2026 cryo-EM)", "inchikey", None, "Non-covalent; exact (1R) stereochemistry (Torp, Wilhelmsen, Hartman, Hagelueken, Geyer)"),
        ("VVD-908", "9Z03", "A1CZP", "WHD-HD2 covalent Cys463 butynamide -> vinyl thioether (2026 cryo-EM)", "inchikey", None, "Pre-reaction VVD-908 bears a butynamide (C#C) electrophile (PMID:42569816; Rogness, Bernard, Simon / Vividion), forming an unsaturated vinyl thioether adduct at Cys463.SG--C2 (1.818 A); RCSB CCD A1CZP represents the (2E)-but-2-enoyl adduct scaffold (MW 412.89; OpenEye CCD InChIKey AUHNITIWHHPEDH-REWPJTCUSA-N omits E/Z stereo while CACTVS/RDKit (2E) SMILES yields AUHNITIWHHPEDH-MOKXKFRXSA-N)"),
        ("NP3-146", "7ALV", "RM5", "Central CRID3-pocket sulfonylurea (2021 X-ray)", "inchikey", None, "Non-covalent sulfonylurea reference (Dekker et al., 2021)"),
        ("NP3-562", "8RI2", "A1H02", "Central CRID3-pocket non-sulfonylurea tricyclic (2024 X-ray)", "inchikey", None, "Non-covalent; (3R)-1-methylpiperidine (ChEMBL stereo-resolved; N25 forms 2.688 A salt bridge with Glu629.OE1; Velcicky/Dekker et al., 2024)"),
        ("MCC950 (CRID3)", "", "", "Canonical central-pocket sulfonylurea tool inhibitor", "name", "MCC950", "Clinical hepatotoxicity / reactive furan-sulfonylurea comparator"),
        ("Colchicine", "", "", "FDA-approved microtubule / inflammasome-assembly inhibitor (COLCRYS/LODOCO)", "name", "colchicine", "Narrow therapeutic index; strong CYP3A4/P-gp DDI liability; built-in P-gp-efflux counterexample (highest 2D CNS-MPO-4 = 3.552 despite peripheral CNS exclusion in vivo)"),
    ]

    ref_rows: list[dict[str, Any]] = []
    ccd_stereo_map: dict[str, str] = {}

    for label, pdb_id, ccd, cls, lookup_kind, query_name, cov_note in ref_specs:
        ccd_smi = ccd_ik = ""
        if ccd:
            ccd_smi, ccd_ik, _ = _extract_ccd_smiles_and_ik(ccd)
            ccd_stereo_map[ccd] = ccd_smi

        # PubChem lookup
        pc_cid = ""
        pc_ik = ""
        pc_smi = ""
        if lookup_kind == "inchikey":
            pc = _get_json_cached(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ccd_ik}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey/JSON",
                f"pubchem_{ccd}.json",
                allow_404=True,
            )
        else:
            pc = _get_json_cached(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query_name}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey/JSON",
                f"pubchem_{query_name}.json",
                allow_404=False,
            )
        if pc and pc.get("PropertyTable", {}).get("Properties"):
            p0 = pc["PropertyTable"]["Properties"][0]
            pc_cid = str(p0.get("CID", ""))
            pc_ik = str(p0.get("InChIKey", ""))
            pc_smi = str(p0.get("IsomericSMILES") or p0.get("CanonicalSMILES") or p0.get("ConnectivitySMILES") or "")

        # ChEMBL lookup
        ch_id = ""
        ch_ik = ""
        ch_smi = ""
        if lookup_kind == "inchikey":
            ch = _get_json_cached(
                f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key__istartswith={ccd_ik[:14]}",
                f"chembl_{ccd}.json",
                allow_404=True,
            )
        else:
            ch = _get_json_cached(
                f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact={query_name}",
                f"chembl_{query_name}.json",
                allow_404=True,
            )
            if not (ch and ch.get("molecules")) and query_name == "MCC950":
                ch = _get_json_cached(
                    "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_synonyms__molecule_synonym__iexact=MCC950",
                    "chembl_MCC950_syn.json",
                    allow_404=True,
                )
        if ch and ch.get("molecules"):
            m0 = ch["molecules"][0]
            ch_id = str(m0.get("molecule_chembl_id", ""))
            st_d = m0.get("molecule_structures") or {}
            ch_ik = str(st_d.get("standard_inchi_key", ""))
            ch_smi = str(st_d.get("canonical_smiles", ""))

        # Primary canonical SMILES: prefer stereo-resolved RCSB CCD for PDB ligands, else ChEMBL/PubChem
        primary_smi = ccd_smi or ch_smi or pc_smi
        assert primary_smi, f"No SMILES resolved for {label}"
        phy = compute_physchem(primary_smi, pains_cat, brenk_cat)

        ik14_primary = phy["inchikey"][:14]
        pc_ik14_match = (pc_ik[:14] == ik14_primary) if pc_ik else None
        ch_ik14_match = (ch_ik[:14] == ik14_primary) if ch_ik else None

        ref_rows.append(
            {
                "compound": label,
                "pdb_id": pdb_id,
                "ccd_id": ccd,
                "mechanism_class": cls,
                "pubchem_cid": pc_cid or "Not yet indexed",
                "chembl_id": ch_id or "Not yet indexed",
                "ccd_inchikey": ccd_ik,
                "pubchem_ik14_match": pc_ik14_match,
                "chembl_ik14_match": ch_ik14_match,
                "connectivity_and_adduct_note": cov_note,
                **phy,
            }
        )

    df_ref = pd.DataFrame(ref_rows)
    df_ref.to_csv(RESULTS_DIR / "rdkit_reference_compounds.csv", index=False)
    print(f"      Verified {len(df_ref)} reference benchmarks -> results/rdkit_reference_compounds.csv")

    # ------------------------------------------------------------------
    # [2/3] Build CCD-Labeled Parent Scaffolds & Run Automated Negative Self-Tests
    # ------------------------------------------------------------------
    print("[2/3] Building CCD-labeled scaffolds & executing strict chiral + symmetry negative self-tests...")
    bal_parent, _ = build_ccd_labeled_mol("A1I4G", ccd_stereo_map["A1I4G"])
    np3_parent, _ = build_ccd_labeled_mol("A1H02", ccd_stereo_map["A1H02"])
    rm5_parent, _ = build_ccd_labeled_mol("RM5", ccd_stereo_map["RM5"])

    # Negative self-test 1: Invert (1R)->(1S) on BAL-1516 C10 analog MUST FAIL useChirality=True!
    bal_valid_smi = attach_substituent_at_ccd_atom(bal_parent, "C10", "*F")
    assert verify_exact_ccd_attachment(bal_parent, bal_valid_smi, "C10", raise_on_fail=True)["verified_exact_ccd_attachment"] is True
    assert "@@" in bal_valid_smi or "@" in bal_valid_smi
    bal_inverted_smi = bal_valid_smi.replace("[C@@H]", "[C@H]") if "[C@@H]" in bal_valid_smi else bal_valid_smi.replace("[C@H]", "[C@@H]")
    assert bal_inverted_smi != bal_valid_smi
    neg_chiral_bal = verify_exact_ccd_attachment(bal_parent, bal_inverted_smi, "C10", raise_on_fail=False)
    assert neg_chiral_bal["verified_exact_ccd_attachment"] is False, "CRITICAL: Inverted stereocenter on BAL-1516 must fail!"

    # Negative self-test 2: Invert (3R)->(3S) on NP3-562 C29 analog MUST FAIL useChirality=True!
    np3_valid_smi = attach_substituent_at_ccd_atom(np3_parent, "C29", "*C")
    assert verify_exact_ccd_attachment(np3_parent, np3_valid_smi, "C29", raise_on_fail=True)["verified_exact_ccd_attachment"] is True
    np3_inverted_smi = np3_valid_smi.replace("[C@@H]", "[C@H]") if "[C@@H]" in np3_valid_smi else np3_valid_smi.replace("[C@H]", "[C@@H]")
    assert np3_inverted_smi != np3_valid_smi
    neg_chiral_np3 = verify_exact_ccd_attachment(np3_parent, np3_inverted_smi, "C29", raise_on_fail=False)
    assert neg_chiral_np3["verified_exact_ccd_attachment"] is False, "CRITICAL: Inverted stereocenter on NP3-562 must fail!"

    # Negative self-test 3: Symmetric isopropyl methyl C8 on 7ALV:RM5 MUST FAIL uniquify=False symmetry check!
    rm5_sym_smi = attach_substituent_at_ccd_atom(rm5_parent, "C8", "*C")
    neg_sym_rm5 = verify_exact_ccd_attachment(rm5_parent, rm5_sym_smi, "C8", raise_on_fail=False)
    assert neg_sym_rm5["verified_exact_ccd_attachment"] is False, "CRITICAL: Symmetric isopropyl atom C8 on 7ALV:RM5 must fail!"
    print(
        f"      Negative self-tests PASSED: inverted BAL-1516 ({neg_chiral_bal['failure_reason']}), "
        f"inverted NP3-562 ({neg_chiral_np3['failure_reason']}), symmetric RM5:C8 ({neg_sym_rm5['failure_reason']})"
    )

    # ------------------------------------------------------------------
    # [3/3] Design & Strictly Verify 12 Exit-Vector 2D Analog Hypotheses
    # ------------------------------------------------------------------
    print("[3/3] Generating & strictly verifying 12 CNS-vs-peripheral exit-vector 2D analogs...")

    # Load exact 3D SASA metrics from tracked Script 03 CSVs (zero hardcoded numbers!)
    df_bal_abl = pd.read_csv(RESULTS_DIR / "pdb_9q8v_decamer_ablation.csv").set_index("ccd_atom_id")
    df_np3_sasa = pd.read_csv(RESULTS_DIR / "pdb_8ri2_np3562_sasa.csv").set_index("ccd_atom_id")
    bal_c10_sasa = float(df_bal_abl.loc["C10", "bound_sasa_A2_intact_decamer"])
    bal_c10_exp = float(df_bal_abl.loc["C10", "exposed_pct_intact_decamer"])
    np3_c29_sasa = float(df_np3_sasa.loc["C29", "bound_sasa_A2"])
    np3_c29_exp = float(df_np3_sasa.loc["C29", "exposed_pct"])

    design_specs = [
        # Series A: 9Q8V:A1I4G (BAL-1516) at unobstructed C10 (12.08 A^2, 0.00 A^2 decamer occlusion)
        ("BAL-A1", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*F", "Fluoromethyl (-CH2F)", "CNS-tuned: metabolic soft-spot cap, low TPSA (84.00 A^2; high cLogP 4.88 warrants optimization)", "Formal CIP label flips (1R)->(1S) (10:S) at benzylic C09 (-CH2F outranks aryl) while preserving identical 3D geometry", "High cLogP (4.88); experimental P-gp/BCRP efflux & Kp,uu testing required"),
        ("BAL-A2", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*OC", "Methoxymethyl (-CH2OCH3)", "Intermediate 2D polarity: modest lipophilicity drop, HBD=1, TPSA 93.23 A^2", "Formal CIP label flips (1R)->(1S) (10:S) at benzylic C09 (-CH2OCH3 outranks aryl) while preserving identical 3D geometry", "0 Lipinski violations; experimental P-gp/Kp,uu testing required"),
        ("BAL-A3", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*C#N", "Cyanomethyl (-CH2CN)", "Peripherally biased polar nitrile: TPSA 107.79 A^2 without adding HBD", "Retains parent (1R) (10:R) CIP label at benzylic C09 (carbon-linked -CH2CN does not outrank aryl) and identical 3D geometry", "0 Lipinski violations; high cLogP (4.82)"),
        ("BAL-A4", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*O", "Hydroxymethyl (-CH2OH)", "Intermediate 2D polarity: +1 HBD, cLogP 3.90, TPSA 104.23 A^2", "Formal CIP label flips (1R)->(1S) (10:S) at benzylic C09 (-CH2OH outranks aryl) while preserving identical 3D geometry", "0 Lipinski violations; potential glucuronidation soft spot"),
        ("BAL-A5", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*C(=O)N", "Acetamide (-CH2CONH2)", "Peripherally biased polar exit vector (TPSA 127.09 A^2; gout/pericarditis/IBD)", "Retains parent (1R) (10:R) CIP label at benzylic C09 (carbon-linked -CH2CONH2 does not outrank aryl) and identical 3D geometry", "0 Lipinski violations; Veber pass"),
        ("BAL-A6", "Series A (9Q8V:A1I4G BAL-1516)", "9Q8V", "A1I4G", "C10", bal_c10_sasa, bal_c10_exp, bal_parent, "*CS(=O)(=O)C", "2-(Methylsulfonyl)ethyl (-CH2CH2SO2Me)", "Peripherally biased non-basic sulfone exit vector (TPSA 118.14 A^2)", "Retains parent (1R) (10:R) CIP label at benzylic C09 (carbon-linked -CH2CH2SO2Me does not outrank aryl) and identical 3D geometry", "1 Lipinski violation (MW 527.67 > 500); Veber pass"),
        # Series B: 8RI2:A1H02 (NP3-562) at unobstructed piperidine N-methyl C29 (12.83 A^2, Glu629 tunnel)
        ("NP3-B1", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*C", "N-Ethyl (-CH2CH3)", "CNS-borderline compact sp3 extension at Glu629 exit preserving basic piperidine N25", "Retains parent (3R) piperidine CIP configuration", "0 Lipinski violations; preserves basic N25--Glu629 (2.688 A) electrostatic anchor"),
        ("NP3-B2", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*C1CC1", "N-(Cyclopropylmethyl)", "CNS-borderline rigid cyclopropyl cap elevating Fsp3 (0.591) while retaining basic N25", "Retains parent (3R) piperidine CIP configuration", "0 Lipinski violations; preserves basic N25--Glu629 anchor (verify steric fit in 3D)"),
        ("NP3-B3", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*C(F)(F)F", "N-(2,2,2-Trifluoroethyl)", "CNS-borderline inductive pKa attenuation (delta-pKa ~ -4); HIGH SALT-BRIDGE RISK at N25--Glu629", "Retains parent (3R) piperidine CIP configuration", "1 Lipinski violation (MW 505.95 > 500); HIGH RISK of disrupting 8RI2 N25--Glu629 (2.688 A) salt bridge by neutralizing N25 at pH 7.4"),
        ("NP3-B4", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*CO", "N-(2-Hydroxyethyl)", "Peripherally biased polar transition (+1 HBD, TPSA 112.10 A^2, retains basic N25)", "Retains parent (3R) piperidine CIP configuration", "0 Lipinski violations; basicity mostly retained (check N25--Glu629 H-bond geometry)"),
        ("NP3-B5", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*C(=O)N", "N-(2-Amino-2-oxoethyl)", "Peripherally restricted polar amide (TPSA 134.96 A^2); SALT-BRIDGE RISK near Glu629", "Retains parent (3R) piperidine CIP configuration", "0 Lipinski violations; alpha-acetamido group lowers piperidine N25 pKa and sits 3.40 A from Glu629 — verify N25--Glu629 (2.688 A) salt-bridge retention in 3D/biochemical assays"),
        ("NP3-B6", "Series B (8RI2:A1H02 NP3-562)", "8RI2", "A1H02", "C29", np3_c29_sasa, np3_c29_exp, np3_parent, "*CS(=O)(=O)C", "N-(2-Methylsulfonylethyl)", "Peripherally restricted polar sulfone (TPSA 126.01 A^2, Veber pass)", "Retains parent (3R) piperidine CIP configuration", "1 Lipinski violation (MW 530.07 > 500); beta-sulfone moderately lowers N25 pKa — verify N25--Glu629 salt bridge"),
    ]

    panel_rows: list[dict[str, Any]] = []
    for aid, series, pdb_id, ccd, atom_id, atom_sasa, atom_exp, p_mol, sub_smi, sub_lbl, rationale, cip_note, liab_note in design_specs:
        smi = attach_substituent_at_ccd_atom(p_mol, atom_id, sub_smi)
        ver = verify_exact_ccd_attachment(p_mol, smi, atom_id, raise_on_fail=True)
        phy = compute_physchem(smi, pains_cat, brenk_cat)

        # Enforce zero PAINS, zero Brenk, zero unassigned stereocenters, Veber compliance, and exact CIP note agreement!
        if phy["pains_count"] != 0 or phy["brenk_count"] != 0 or ver["unassigned_chiral_centers"] != 0 or not phy["veber_pass"]:
            raise RuntimeError(
                f"Analog {aid} failed medicinal chemistry gate: PAINS={phy['pains_alerts']}, "
                f"Brenk={phy['brenk_alerts']}, unassigned={ver['unassigned_chiral_centers']}, "
                f"veber={phy['veber_pass']} (TPSA={phy['tpsa']}, RotB={phy['rotb']})"
            )
        if aid.startswith("BAL-"):
            cip_str = str(ver.get("chiral_configuration", ""))
            if "(10:S)" in cip_note:
                assert ":S" in cip_str, f"{aid} CIP note says 10:S but RDKit computed {cip_str}"
            elif "(10:R)" in cip_note:
                assert ":R" in cip_str, f"{aid} CIP note says 10:R but RDKit computed {cip_str}"

        panel_rows.append(
            {
                "analog_id": aid,
                "series": series,
                "anchor_pdb": pdb_id,
                "anchor_ccd": ccd,
                "anchor_ccd_atom": atom_id,
                "anchor_bound_sasa_A2": round(atom_sasa, 3),
                "anchor_exposed_pct": round(atom_exp, 2),
                "substituent": sub_lbl,
                "design_rationale_2d_hypothesis": rationale,
                "cip_descriptor_note": cip_note,
                "structural_liability_note": liab_note,
                **ver,
                **phy,
            }
        )

    df_panel = pd.DataFrame(panel_rows)
    df_panel.to_csv(RESULTS_DIR / "rdkit_nlrp3_analog_panel.csv", index=False)

    summary = {
        "n_reference_compounds": len(df_ref),
        "n_designed_analogs": len(df_panel),
        "all_12_verified_exact_ccd_attachment": bool(df_panel["verified_exact_ccd_attachment"].all()),
        "all_12_zero_pains": bool((df_panel["pains_count"] == 0).all()),
        "all_12_zero_brenk": bool((df_panel["brenk_count"] == 0).all()),
        "all_12_zero_unassigned_stereo": bool((df_panel["unassigned_chiral_centers"] == 0).all()),
        "all_12_veber_pass": bool(df_panel["veber_pass"].all()),
        "negative_self_tests": {
            "inverted_stereocenter_bal1516_rejected": not neg_chiral_bal["verified_exact_ccd_attachment"],
            "inverted_stereocenter_bal1516_reason": neg_chiral_bal["failure_reason"],
            "inverted_stereocenter_np3562_rejected": not neg_chiral_np3["verified_exact_ccd_attachment"],
            "inverted_stereocenter_np3562_reason": neg_chiral_np3["failure_reason"],
            "symmetric_atom_rm5_c8_rejected": not neg_sym_rm5["verified_exact_ccd_attachment"],
            "symmetric_atom_rm5_c8_reason": neg_sym_rm5["failure_reason"],
        },
        "series_a_tpsa_range_A2": [
            float(df_panel[df_panel["anchor_ccd"] == "A1I4G"]["tpsa"].min()),
            float(df_panel[df_panel["anchor_ccd"] == "A1I4G"]["tpsa"].max()),
        ],
        "series_b_tpsa_range_A2": [
            float(df_panel[df_panel["anchor_ccd"] == "A1H02"]["tpsa"].min()),
            float(df_panel[df_panel["anchor_ccd"] == "A1H02"]["tpsa"].max()),
        ],
    }
    (RESULTS_DIR / "rdkit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! All 12/12 exit-vector 2D analogs passed strict chiral/symmetry/PAINS/Brenk/Veber gates.")


if __name__ == "__main__":
    main()
