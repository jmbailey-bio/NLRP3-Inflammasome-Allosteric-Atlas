#!/usr/bin/env python3
"""Script 01: Open Targets v4 Genetics, gnomAD Purifying Constraint,
UniProt/ClinVar Exact Token-Boundary Mendelian Variant Verification,
and Multi-Cohort Human Autoinflammatory/Autoimmune GEO Transcriptomics (4 Independent Series).

Outputs (tracked under results/):
  - results/opentargets_nlrp3_pathway_scores.csv
  - results/gnomad_nlrp3_pathway_constraint.csv
  - results/clinvar_uniprot_variants.csv
  - results/geo_cohort_summary.csv
  - results/geo_inflammasome_unpaired_de.csv
  - results/geo_inflammasome_paired_pd.csv
  - results/geo_sjia_did_and_leukocyte_audit.csv
  - results/genomics_summary.json
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
GEO_CACHE = CACHE_DIR / "geo"
API_CACHE = CACHE_DIR / "genomics_api"
RESULTS_DIR = ROOT / "results"
for _d in (GEO_CACHE, API_CACHE, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

USER_AGENT = "NLRP3-Inflammasome-Allosteric-Atlas/1.0"

TARGETS = {
    "NLRP3": "ENSG00000162711",
    "PYCARD": "ENSG00000103490",
    "CASP1": "ENSG00000137752",
    "IL1B": "ENSG00000125538",
    "IL18": "ENSG00000150782",
    "GSDMD": "ENSG00000104518",
    "NEK7": "ENSG00000151414",
    "MEFV": "ENSG00000103313",
}

DISEASES = {
    "MONDO_0016168": "Cryopyrin-associated periodic syndrome",
    "MONDO_0018088": "Familial Mediterranean fever",
    "MONDO_0005393": "Gout",
    "MONDO_0019434": "Systemic-onset juvenile idiopathic arthritis",
    "MONDO_0005904": "Pericarditis",
    "MONDO_0005101": "Ulcerative colitis",
    "MONDO_0008383": "Rheumatoid arthritis",
    "MONDO_0005311": "Atherosclerosis",
}

PANEL_GENES = [
    "NLRP3",
    "PYCARD",
    "CASP1",
    "IL1B",
    "IL18",
    "GSDMD",
    "NEK7",
    "MEFV",
    "IL1RN",
    "IL1R1",
    "NFE2L2",
    "AMBRA1",
]

LEUKOCYTE_MARKERS = {
    "S100A8": "neutrophil_myeloid_marker",
    "S100A9": "neutrophil_myeloid_marker",
    "CSF3R": "neutrophil_myeloid_marker",
    "FCGR3B": "neutrophil_myeloid_marker",
    "CD3D": "t_cell_marker",
    "CD3E": "t_cell_marker",
    "LCK": "t_cell_marker",
}

UNIPROT_PROTEINS = {
    "NLRP3": "Q96P20",
    "MEFV": "O15553",
    "PYCARD": "Q9ULZ3",
    "CASP1": "P29466",
}

# Note on NLRP3 isoform numbering:
# UniProt canonical isoform 1 (Q96P20, 1,036 aa; used by all 6 PDB cryo-EM/X-ray structures)
# carries a +2 residue offset relative to NCBI ClinVar MANE Select NM_001243133.2 (1,034 aa).
# We explicitly record and verify BOTH numbering schemes programmatically.
CLINVAR_VARIANTS = [
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "1701129",
        "expected_accession": "VCV001701129",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.778_780delinsTGG",
        "expected_protein": "p.Arg260Trp",
        "canonical_uniprot_change": "p.Arg262Trp",
        "expected_rsid": "rs2103107063",
        "aa_pos_uniprot": 262,
        "aa_pos_mane": 260,
        "ref_aa": "R",
        "alt_aa": "W",
        "domain": "NACHT (FISNA/NBD)",
        "mechanism": "Canonical CAPS (FCAS/MWS) gain-of-function destabilizing autoinhibited NACHT cage (in-cis CGA->TGG representation on GRCh38)",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "4374",
        "expected_accession": "VCV000004374",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.778C>T",
        "expected_protein": "p.Arg260Ter",
        "canonical_uniprot_change": "p.Arg262Trp (CGG haplotype) / p.Arg262Ter (GRCh38 CGA)",
        "expected_rsid": "rs121908150",
        "aa_pos_uniprot": 262,
        "aa_pos_mane": 260,
        "ref_aa": "R",
        "alt_aa": "W/*",
        "domain": "NACHT (FISNA/NBD)",
        "mechanism": "Classic CAPS R260W/R262W rs121908150 allele; annotated p.Arg260Ter on GRCh38 CGA reference codon despite coding p.Arg260Trp (p.Arg262Trp) on the majority CGG haplotype (clinical annotation trap)",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "4377",
        "expected_accession": "VCV000004377",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.907G>A",
        "expected_protein": "p.Asp303Asn",
        "canonical_uniprot_change": "p.Asp305Asn",
        "expected_rsid": "rs121908153",
        "aa_pos_uniprot": 305,
        "aa_pos_mane": 303,
        "ref_aa": "D",
        "alt_aa": "N",
        "domain": "NACHT (Walker B)",
        "mechanism": "Severe MWS/NOMID (CINCA) gain-of-function at Walker B motif; impairs ATP hydrolysis/autoinhibition and drives spontaneous speck formation",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "97909",
        "expected_accession": "VCV000097909",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.1043C>T",
        "expected_protein": "p.Thr348Met",
        "canonical_uniprot_change": "p.Thr350Met",
        "expected_rsid": "rs151344629",
        "aa_pos_uniprot": 350,
        "aa_pos_mane": 348,
        "ref_aa": "T",
        "alt_aa": "M",
        "domain": "NACHT (NBD/HD1 hinge)",
        "mechanism": "Severe MWS/NOMID gain-of-function at NBD-HD1 switch interface; disrupts ADP-bound inactive NACHT packing",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "4379",
        "expected_accession": "VCV000004379",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.1058T>C",
        "expected_protein": "p.Leu353Pro",
        "canonical_uniprot_change": "p.Leu355Pro",
        "expected_rsid": "rs28937896",
        "aa_pos_uniprot": 355,
        "aa_pos_mane": 353,
        "ref_aa": "L",
        "alt_aa": "P",
        "domain": "NACHT (NBD/HD1 hinge)",
        "mechanism": "Classic cold-induced FCAS1 gain-of-function helix-breaker in NACHT hinge adjacent to allosteric CRID3/BAL-1516 cavity",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "4370",
        "expected_accession": "VCV000004370",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.1316C>T",
        "expected_protein": "p.Ala439Val",
        "canonical_uniprot_change": "p.Ala441Val",
        "expected_rsid": "rs121908146",
        "aa_pos_uniprot": 441,
        "aa_pos_mane": 439,
        "ref_aa": "A",
        "alt_aa": "V",
        "domain": "NACHT (WHD)",
        "mechanism": "CAPS (FCAS1/MWS) gain-of-function in winged-helix domain (WHD) sterically destabilizing inactive closed conformation",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "97939",
        "expected_accession": "VCV000097939",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.1573G>A",
        "expected_protein": "p.Glu525Lys",
        "canonical_uniprot_change": "p.Glu527Lys",
        "expected_rsid": "rs180177458",
        "aa_pos_uniprot": 527,
        "aa_pos_mane": 525,
        "ref_aa": "E",
        "alt_aa": "K",
        "domain": "NACHT (WHD/HD2)",
        "mechanism": "Severe NOMID/CAPS gain-of-function in WHD-HD2 interface immediately lining the central NACHT allosteric pocket",
    },
    {
        "gene": "NLRP3",
        "uniprot": "Q96P20",
        "clinvar_uid": "259561",
        "expected_accession": "VCV000259561",
        "expected_hgvs_c": "NM_001243133.2(NLRP3):c.2107C>A",
        "expected_protein": "p.Gln703Lys",
        "canonical_uniprot_change": "p.Gln705Lys",
        "expected_rsid": "rs35829419",
        "aa_pos_uniprot": 705,
        "aa_pos_mane": 703,
        "ref_aa": "Q",
        "alt_aa": "K",
        "domain": "LRR transition",
        "mechanism": "Common (~4-6% MAF) low-penetrance/conflicting variant (Q705K on Q96P20; Q703K on MANE Select) linked to modest IL-1beta elevation, not monogenic CAPS",
    },
    {
        "gene": "MEFV",
        "uniprot": "O15553",
        "clinvar_uid": "2538",
        "expected_accession": "VCV000002538",
        "expected_hgvs_c": "NM_000243.3(MEFV):c.2080A>G",
        "expected_protein": "p.Met694Val",
        "canonical_uniprot_change": "p.Met694Val",
        "expected_rsid": "rs61752717",
        "aa_pos_uniprot": 694,
        "aa_pos_mane": 694,
        "ref_aa": "M",
        "alt_aa": "V",
        "domain": "B30.2 / PRYSPRY",
        "mechanism": "Most severe canonical FMF gain-of-function pyrin inflammasome variant; high AA amyloidosis risk; colchicine-responsive (IL-1 blockade for colchicine-resistant FMF)",
    },
    {
        "gene": "MEFV",
        "uniprot": "O15553",
        "clinvar_uid": "2540",
        "expected_accession": "VCV000002540",
        "expected_hgvs_c": "NM_000243.3(MEFV):c.2177T>C",
        "expected_protein": "p.Val726Ala",
        "canonical_uniprot_change": "p.Val726Ala",
        "expected_rsid": "rs28940579",
        "aa_pos_uniprot": 726,
        "aa_pos_mane": 726,
        "ref_aa": "V",
        "alt_aa": "A",
        "domain": "B30.2 / PRYSPRY",
        "mechanism": "Common founder FMF gain-of-function pyrin variant; typically milder phenotype than M694V, highlights pyrin-vs-NLRP3 inflammasome specificity",
    },
]

GEO_FILES = {
    "GSE43553_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE43nnn/GSE43553/matrix/GSE43553_series_matrix.txt.gz",
    "GSE80060_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE80nnn/GSE80060/matrix/GSE80060_series_matrix.txt.gz",
    "GSE87466_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87466/matrix/GSE87466_series_matrix.txt.gz",
    "GSE55235_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE55nnn/GSE55235/matrix/GSE55235_series_matrix.txt.gz",
}


def http_json(
    url: str,
    cache_name: str,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    form_data: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    sleep_s: float = 0.35,
) -> Any:
    cfile = API_CACHE / cache_name
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    time.sleep(sleep_s)
    headers = {"User-Agent": USER_AGENT}
    if method == "POST":
        resp = requests.post(url, json=json_body, data=form_data, params=params, headers=headers, timeout=40)
    else:
        resp = requests.get(url, params=params, headers=headers, timeout=40)
    resp.raise_for_status()
    payload = resp.json()
    cfile.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def ensure_geo_file(fname: str) -> Path:
    dest = GEO_CACHE / fname
    if not dest.exists():
        url = GEO_FILES[fname]
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=90)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


# =============================================================================
# 1. Open Targets v4 Association Scores & gnomAD Constraint
# =============================================================================

def fetch_opentargets() -> tuple[pd.DataFrame, pd.DataFrame]:
    query = """
    query($id: String!, $idx: Int!) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          score
          exp
          obs
          oe
          oeLower
          oeUpper
        }
        associatedDiseases(page: {index: $idx, size: 1000}) {
          count
          rows {
            disease { id name }
            score
            datatypeScores { id score }
          }
        }
      }
    }
    """
    score_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []

    for sym, ensg in TARGETS.items():
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_{sym}_p0.json",
            method="POST",
            json_body={"query": query, "variables": {"id": ensg, "idx": 0}},
            sleep_s=0.3,
        )
        t = res["data"]["target"]
        gc_map = {c["constraintType"]: c for c in (t.get("geneticConstraint") or [])}
        lof = gc_map.get("lof", {})
        mis = gc_map.get("mis", {})
        syn = gc_map.get("syn", {})

        def _r(val: Any, nd: int = 4) -> float:
            return round(float(val), nd) if val is not None else float("nan")

        constraint_rows.append(
            {
                "gene": sym,
                "ensembl_id": ensg,
                "approved_name": t["approvedName"],
                "gnomad_lof_oe": _r(lof.get("oe"), 4),
                "gnomad_loeuf": _r(lof.get("oeUpper"), 4),
                "gnomad_pli": float(lof.get("score")) if lof.get("score") is not None else float("nan"),
                "gnomad_lof_obs": lof.get("obs"),
                "gnomad_lof_exp": _r(lof.get("exp"), 2),
                "gnomad_mis_z": _r(mis.get("score"), 4),
                "gnomad_mis_oe": _r(mis.get("oe"), 4),
                "gnomad_syn_oe": _r(syn.get("oe"), 4),
                "constraint_source": "Open Targets v4 GraphQL gnomAD constraint table",
            }
        )

        assoc_map: dict[str, dict[str, Any]] = {}
        for row in t["associatedDiseases"]["rows"]:
            did = row["disease"]["id"]
            if did in DISEASES:
                assoc_map[did] = row
        total_cnt = int(t["associatedDiseases"]["count"])
        if len(assoc_map) < len(DISEASES) and total_cnt > 1000:
            pages = math.ceil(total_cnt / 1000)
            for p_idx in range(1, min(pages, 6)):
                res_p = http_json(
                    "https://api.platform.opentargets.org/api/v4/graphql",
                    f"ot_{sym}_p{p_idx}.json",
                    method="POST",
                    json_body={"query": query, "variables": {"id": ensg, "idx": p_idx}},
                    sleep_s=0.3,
                )
                for row in res_p["data"]["target"]["associatedDiseases"]["rows"]:
                    did = row["disease"]["id"]
                    if did in DISEASES:
                        assoc_map[did] = row
                if len(assoc_map) == len(DISEASES):
                    break

        for did, dname in DISEASES.items():
            row = assoc_map.get(did)
            if row:
                dt = {d["id"]: round(float(d["score"]), 4) for d in row.get("datatypeScores", [])}
                score_rows.append(
                    {
                        "gene": sym,
                        "ensembl_id": ensg,
                        "disease_id": did,
                        "disease_name": dname,
                        "ot_overall_score": round(float(row["score"]), 4),
                        "genetic_association": dt.get("genetic_association", 0.0),
                        "clinical": dt.get("clinical", 0.0),
                        "literature": dt.get("literature", 0.0),
                        "affected_pathway": dt.get("affected_pathway", 0.0),
                        "rna_expression": dt.get("rna_expression", 0.0),
                        "animal_model": dt.get("animal_model", 0.0),
                    }
                )
            else:
                score_rows.append(
                    {
                        "gene": sym,
                        "ensembl_id": ensg,
                        "disease_id": did,
                        "disease_name": dname,
                        "ot_overall_score": 0.0,
                        "genetic_association": 0.0,
                        "clinical": 0.0,
                        "literature": 0.0,
                        "affected_pathway": 0.0,
                        "rna_expression": 0.0,
                        "animal_model": 0.0,
                    }
                )

    df_scores = pd.DataFrame(score_rows)
    df_const = pd.DataFrame(constraint_rows)
    df_scores.to_csv(RESULTS_DIR / "opentargets_nlrp3_pathway_scores.csv", index=False)
    df_const.to_csv(RESULTS_DIR / "gnomad_nlrp3_pathway_constraint.csv", index=False)
    return df_scores, df_const


# =============================================================================
# 2. Live UniProtKB & Hardened Exact Token-Boundary ClinVar Verification
# =============================================================================

def verify_clinvar_record_exact(
    rec: dict[str, Any],
    expected_hgvs_c: str,
    expected_protein: str,
    expected_rsid: str,
    expected_accession: str,
) -> tuple[bool, bool, bool, list[str]]:
    """Strict token-bounded ClinVar verification preventing prefix collisions
    and verifying exact VCV accession + non-empty dbSNP rsID match."""
    title = str(rec.get("title", "")).strip()
    accession = str(rec.get("accession", "")).strip()
    vs = (rec.get("variation_set") or [{}])[0]
    dbsnp_ids = [
        f"rs{x.get('db_id')}"
        for x in (vs.get("variation_xrefs") or [])
        if str(x.get("db_source", "")).lower() == "dbsnp" and str(x.get("db_id", "")).strip()
    ]
    exact_cdna_re = re.compile(rf"(?:^|\s){re.escape(expected_hgvs_c)}(?:$|\s|\()")
    exact_prot_re = re.compile(rf"(?:^|\s|\(){re.escape(expected_protein)}(?:$|\s|\))")
    hgvs_clinvar_verified = bool(exact_cdna_re.search(title)) and bool(exact_prot_re.search(title))
    accession_verified = bool(expected_accession) and (accession == expected_accession)
    rsid_allele_verified = bool(expected_rsid) and (expected_rsid in dbsnp_ids)
    return hgvs_clinvar_verified, accession_verified, rsid_allele_verified, dbsnp_ids


def fetch_clinvar_and_uniprot() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    uniprot_meta: dict[str, dict[str, Any]] = {}
    for sym, acc in UNIPROT_PROTEINS.items():
        payload = http_json(
            f"https://rest.uniprot.org/uniprotkb/{acc}.json",
            f"uniprot_{acc}.json",
            sleep_s=0.3,
        )
        seq = payload["sequence"]["value"]
        uniprot_meta[acc] = {
            "gene": sym,
            "accession": acc,
            "length": int(payload["sequence"]["length"]),
            "sequence": seq,
            "protein_name": payload.get("proteinDescription", {})
            .get("recommendedName", {})
            .get("fullName", {})
            .get("value", ""),
        }

    uids = [v["clinvar_uid"] for v in CLINVAR_VARIANTS]
    cv_payload = http_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        "clinvar_nlrp3_mefv_esummary.json",
        params={"db": "clinvar", "id": ",".join(uids), "retmode": "json"},
        sleep_s=0.45,
    )
    cv_res = cv_payload["result"]

    rows: list[dict[str, Any]] = []
    for v in CLINVAR_VARIANTS:
        uinfo = uniprot_meta[v["uniprot"]]
        seq = uinfo["sequence"]
        seq_len = uinfo["length"]
        pos_u = v["aa_pos_uniprot"]
        obs_aa = seq[pos_u - 1] if 1 <= pos_u <= seq_len else "?"
        uniprot_pos_verified = obs_aa == v["ref_aa"]

        rec = cv_res.get(v["clinvar_uid"], {})
        title = str(rec.get("title", "")).strip()
        accession = str(rec.get("accession", "")).strip()
        clnsig = str(rec.get("germline_classification", {}).get("description", ""))
        review_status = str(rec.get("germline_classification", {}).get("review_status", ""))
        hgvs_ok, acc_ok, rsid_ok, dbsnp_ids = verify_clinvar_record_exact(
            rec,
            expected_hgvs_c=v["expected_hgvs_c"],
            expected_protein=v["expected_protein"],
            expected_rsid=v["expected_rsid"],
            expected_accession=v["expected_accession"],
        )
        if not (uniprot_pos_verified and hgvs_ok and acc_ok and rsid_ok):
            raise RuntimeError(
                f"ClinVar/UniProt verification failed for {v['gene']} {v['expected_protein']}: "
                f"uniprot={uniprot_pos_verified} ({obs_aa} vs {v['ref_aa']}), "
                f"hgvs={hgvs_ok} (title={title}), acc={acc_ok} ({accession} vs {v['expected_accession']}), "
                f"rsid={rsid_ok} (dbsnp={dbsnp_ids})"
            )

        rows.append(
            {
                "gene": v["gene"],
                "uniprot_acc": v["uniprot"],
                "uniprot_length": seq_len,
                "aa_pos_uniprot": pos_u,
                "aa_pos_mane": v["aa_pos_mane"],
                "numbering_offset_uniprot_minus_mane": pos_u - v["aa_pos_mane"],
                "uniprot_ref_aa": obs_aa,
                "mane_protein_change": v["expected_protein"],
                "canonical_uniprot_change": v["canonical_uniprot_change"],
                "domain": v["domain"],
                "clinvar_uid": v["clinvar_uid"],
                "clinvar_accession": accession,
                "clinvar_accession_verified": acc_ok,
                "clinvar_title": title,
                "clinvar_clinical_significance": clnsig,
                "clinvar_review_status": review_status,
                "rsid": v["expected_rsid"],
                "uniprot_residue_verified": uniprot_pos_verified,
                "hgvs_clinvar_verified": hgvs_ok,
                "rsid_allele_verified": rsid_ok,
                "biological_mechanism": v["mechanism"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "clinvar_uniprot_variants.csv", index=False)
    uniprot_clean = {
        k: {kk: vv for kk, vv in d.items() if kk != "sequence"} for k, d in uniprot_meta.items()
    }
    return df, uniprot_clean


# =============================================================================
# 3. MyGene Probe Mapping & 4-Cohort Human GEO Inflammasome Transcriptomics
# =============================================================================

def fetch_mygene_probes(genes: list[str] | None = None, cache_name: str = "mygene_inflammasome_panel12.json") -> dict[str, list[str]]:
    target_genes = genes if genes is not None else PANEL_GENES
    res = http_json(
        "https://mygene.info/v3/query",
        cache_name,
        method="POST",
        form_data={
            "q": ",".join(target_genes),
            "scopes": "symbol",
            "species": "human",
            "fields": "symbol,ensembl.gene,reporter.HG-U133_Plus_2",
        },
        sleep_s=0.35,
    )
    probes: dict[str, list[str]] = {}
    for row in res:
        sym = row.get("query")
        if not sym or row.get("notfound") or sym in probes:
            continue
        rep = (row.get("reporter") or {}).get("HG-U133_Plus_2")
        if isinstance(rep, str):
            plist = [rep]
        elif isinstance(rep, list):
            plist = [str(p) for p in rep]
        else:
            plist = []
        probes[sym] = plist
    for g in target_genes:
        if not probes.get(g):
            raise RuntimeError(f"MyGene returned no Affymetrix probes for {g}")
    return probes


def parse_series_matrix(gz_path: Path, keep_probes: set[str]) -> tuple[dict[str, list[list[str]]], pd.DataFrame]:
    """Parse GEO series matrix metadata and extract ONLY rows in keep_probes cleanly."""
    meta: dict[str, list[list[str]]] = {}
    samples: list[str] = []
    rows: dict[str, list[float]] = {}
    in_tbl = False
    header_seen = False

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not in_tbl:
                if line.startswith("!Series_") or line.startswith("!Sample_"):
                    parts = [p.strip('"') for p in line.split("\t")]
                    meta.setdefault(parts[0], []).append(parts[1:])
                elif line.startswith("!series_matrix_table_begin"):
                    in_tbl = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if not header_seen:
                samples = [p.strip('"') for p in line.split("\t")[1:]]
                header_seen = True
                continue
            tab_idx = line.find("\t")
            if tab_idx < 0:
                continue
            pid = line[:tab_idx].strip('"')
            if pid in keep_probes:
                vals_str = line[tab_idx + 1 :].split("\t")
                vals = [float(v) if v not in ("", "null", "NA", "NaN") else float("nan") for v in vals_str]
                rows[pid] = vals

    df = pd.DataFrame.from_dict(rows, orient="index", columns=samples)
    return meta, df


def collapse_probes_to_genes(
    df_probes: pd.DataFrame,
    gene_probe_map: dict[str, list[str]],
    is_ht_pm: bool = False,
    genes: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str], bool]:
    """Ensure log2 scale (auto-detecting linear Affymetrix intensities if 95th percentile > 30)
    and select the single highest-mean-expression probe per gene (pre-specified, zero p-hacking)."""
    target_genes = genes if genes is not None else PANEL_GENES
    arr = df_probes.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    needs_log2 = bool(np.percentile(finite, 95) > 30.0)
    df_work = np.log2(np.clip(df_probes, a_min=0.0, a_max=None) + 1.0) if needs_log2 else df_probes.copy()

    gene_rows: dict[str, pd.Series] = {}
    chosen_probe: dict[str, str] = {}
    for g in target_genes:
        cands = gene_probe_map[g]
        if is_ht_pm:
            cands = [p.replace("_", "_PM_", 1) for p in cands]
        present = [p for p in cands if p in df_work.index]
        if not present:
            raise RuntimeError(f"Gene {g} has no matching probes in matrix (is_ht_pm={is_ht_pm})")
        best_p = max(present, key=lambda p: float(np.nanmean(df_work.loc[p].to_numpy(dtype=float))))
        gene_rows[g] = df_work.loc[best_p]
        chosen_probe[g] = best_p

    return pd.DataFrame(gene_rows).T, chosen_probe, needs_log2


def hedges_g_unpaired(x_case: np.ndarray, x_ctrl: np.ndarray) -> dict[str, float]:
    """Unpaired Hedges' g (exact small-sample J correction) + 95% CI + Welch two-sided t-test."""
    x1 = x_case[np.isfinite(x_case)]
    x0 = x_ctrl[np.isfinite(x_ctrl)]
    n1, n0 = len(x1), len(x0)
    m1, m0 = float(np.mean(x1)), float(np.mean(x0))
    s1, s0 = float(np.std(x1, ddof=1)), float(np.std(x0, ddof=1))
    log2fc = m1 - m0
    sp = math.sqrt(((n1 - 1) * s1 * s1 + (n0 - 1) * s0 * s0) / (n1 + n0 - 2))
    d = (m1 - m0) / sp if sp > 0 else 0.0
    df_pool = n1 + n0 - 2
    j = 1.0 - 3.0 / (4.0 * df_pool - 1.0)
    g = d * j
    se_g = math.sqrt((n1 + n0) / (n1 * n0) + (g * g) / (2.0 * (n1 + n0)))
    t_stat, p_val = stats.ttest_ind(x1, x0, equal_var=False)
    return {
        "n_case": n1,
        "n_ctrl": n0,
        "mean_case_log2": round(m1, 4),
        "mean_ctrl_log2": round(m0, 4),
        "log2_fc": round(log2fc, 4),
        "hedges_g": round(g, 4),
        "ci95_low": round(g - 1.959963984540054 * se_g, 4),
        "ci95_high": round(g + 1.959963984540054 * se_g, 4),
        "welch_t": round(float(t_stat), 4),
        "p_value": float(p_val),
    }


def cohens_dz_paired(x_post: np.ndarray, x_pre: np.ndarray) -> dict[str, float]:
    """Paired within-subject Cohen's dz (post - pre) + 95% CI + paired two-sided t-test."""
    mask = np.isfinite(x_post) & np.isfinite(x_pre)
    diff = x_post[mask] - x_pre[mask]
    n = len(diff)
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    dz = md / sd if sd > 0 else 0.0
    # Standard Hedges-Olkin / Becker variance for paired dz: 1/n + dz^2 / (2n)
    se_dz = math.sqrt(1.0 / n + (dz * dz) / (2.0 * n))
    t_stat, p_val = stats.ttest_rel(x_post[mask], x_pre[mask])
    return {
        "n_pairs": n,
        "mean_pre_log2": round(float(np.mean(x_pre[mask])), 4),
        "mean_post_log2": round(float(np.mean(x_post[mask])), 4),
        "mean_paired_log2_fc": round(md, 4),
        "cohens_dz": round(dz, 4),
        "ci95_low": round(dz - 1.959963984540054 * se_dz, 4),
        "ci95_high": round(dz + 1.959963984540054 * se_dz, 4),
        "paired_t": round(float(t_stat), 4),
        "p_value": float(p_val),
    }


def analyze_geo_cohorts(
    gene_probe_map: dict[str, list[str]],
    leukocyte_probe_map: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_std_probes = {p for ps in gene_probe_map.values() for p in ps}
    all_pm_probes = {p.replace("_", "_PM_", 1) for p in all_std_probes}
    combined_probe_map = {**gene_probe_map, **leukocyte_probe_map}
    all_sjia_probes = {p for ps in combined_probe_map.values() for p in ps}
    all_sjia_genes = PANEL_GENES + list(LEUKOCYTE_MARKERS.keys())

    cohort_summary: list[dict[str, Any]] = []
    unpaired_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Cohort 1: GSE43553 (CAPS NLRP3-mutant + Clinical CAPS + Other AID PBMCs, GPL571, PMID:23223423)
    # ------------------------------------------------------------------
    p43 = ensure_geo_file("GSE43553_series_matrix.txt.gz")
    m43, df43_raw = parse_series_matrix(p43, all_std_probes)
    df43, probes43, log43 = collapse_probes_to_genes(df43_raw, gene_probe_map, is_ht_pm=False)
    gsms43 = list(df43.columns)
    chars43 = m43["!Sample_characteristics_ch1"]

    caps_clin_samps, caps_mut_samps, caps_neg_samps = [], [], []
    other_aid_samps, healthy_all_samps, healthy_ped_samps = [], [], []
    for i, gsm in enumerate(gsms43):
        c_blob = " | ".join(c[i] for c in chars43)
        if "disease state: CAPS" in c_blob:
            caps_clin_samps.append(gsm)
            if "genotype: NLRP3 mutation carrier" in c_blob:
                caps_mut_samps.append(gsm)
            elif "genotype: NLRP3 mutation negative" in c_blob:
                caps_neg_samps.append(gsm)
        elif "disease state: other autoinflammatory disease" in c_blob:
            other_aid_samps.append(gsm)
        elif "healthy children" in c_blob:
            healthy_all_samps.append(gsm)
            healthy_ped_samps.append(gsm)
        elif "healthy adult" in c_blob:
            healthy_all_samps.append(gsm)
    assert len(caps_clin_samps) == 23 and len(caps_mut_samps) == 22 and caps_neg_samps == ["GSM1065201"]
    assert len(other_aid_samps) == 43 and len(healthy_all_samps) == 34 and len(healthy_ped_samps) == 14
    assert len(set(caps_clin_samps + other_aid_samps + healthy_all_samps)) == 100

    cohort_summary.append(
        {
            "gse": "GSE43553",
            "pmid": "23223423",
            "platform": "GPL571 (HG-U133A 2.0)",
            "tissue": "PBMC",
            "disease_domain": "Monogenic CAPS (22 NLRP3-mut + 1 mut-neg) & TRAPS/MKD/PAPA",
            "total_arrays": 100,
            "unique_subjects_analyzed": 100,
            "design_type": "Unpaired cross-sectional (0 pseudo-replication)",
            "log2_transformed_by_script": log43,
            "groups_summary": "Clinical CAPS=23 (22 NLRP3-mutation-positive + 1 NLRP3-mutation-negative GSM1065201); Other monogenic AID (TRAPS/MKD/PAPA)=43; Healthy=34 (14 pediatric, 20 adult)",
        }
    )

    for cid, label, g_case, g_ctrl in [
        ("GSE43553_CAPS_NLRP3mut_vs_HealthyAll", "CAPS (NLRP3-mut, n=22) vs Healthy All (PBMC)", caps_mut_samps, healthy_all_samps),
        ("GSE43553_CAPS_NLRP3mut_vs_HealthyPed", "CAPS (NLRP3-mut, n=22) vs Pediatric Healthy (Sensitivity)", caps_mut_samps, healthy_ped_samps),
        ("GSE43553_CAPS_ClinicalAll_vs_HealthyAll", "CAPS (Clinical all, n=23 incl. 1 mut-neg) vs Healthy All (Sensitivity)", caps_clin_samps, healthy_all_samps),
        ("GSE43553_OtherAID_vs_HealthyAll", "Non-CAPS AID (TRAPS/MKD/PAPA) vs Healthy All (PBMC)", other_aid_samps, healthy_all_samps),
    ]:
        for g in PANEL_GENES:
            st = hedges_g_unpaired(df43.loc[g, g_case].to_numpy(float), df43.loc[g, g_ctrl].to_numpy(float))
            unpaired_rows.append(
                {
                    "contrast_id": cid,
                    "gse": "GSE43553",
                    "pmid": "23223423",
                    "contrast_label": label,
                    "tissue": "PBMC",
                    "gene": g,
                    "probe_id": probes43[g],
                    "is_primary_disease_contrast": cid in {"GSE43553_CAPS_NLRP3mut_vs_HealthyAll", "GSE43553_OtherAID_vs_HealthyAll"},
                    **st,
                }
            )

    # ------------------------------------------------------------------
    # Cohort 2: GSE80060 (sJIA Phase 3 Canakinumab vs Placebo Trial, GPL570, PMID:28115015)
    # ------------------------------------------------------------------
    p80 = ensure_geo_file("GSE80060_series_matrix.txt.gz")
    m80, df80_raw = parse_series_matrix(p80, all_sjia_probes)
    # Collapse 12-gene panel using exact panel probes (preserves identical log2 threshold detection)
    df80_panel_only = df80_raw.loc[df80_raw.index.isin(all_std_probes)]
    df80, probes80, log80 = collapse_probes_to_genes(df80_panel_only, gene_probe_map, is_ht_pm=False, genes=PANEL_GENES)
    df80_full, probes80_full, log80_full = collapse_probes_to_genes(df80_raw, combined_probe_map, is_ht_pm=False, genes=all_sjia_genes)
    assert log80 == log80_full
    gsms80 = list(df80.columns)
    chars80 = m80["!Sample_characteristics_ch1"]

    sjia_bl_samps, healthy_bl_samps = [], []
    bl_subjects: set[str] = set()
    cana_d1: dict[str, str] = {}
    cana_d3: dict[str, str] = {}
    pbo_d1: dict[str, str] = {}
    pbo_d3: dict[str, str] = {}

    for i, gsm in enumerate(gsms80):
        kv = {}
        for row in chars80:
            if ":" in row[i]:
                k, v = row[i].split(":", 1)
                kv[k.strip().lower()] = v.strip()
        dis = kv.get("disease status", "")
        sid = kv.get("subject id", "")
        vis = kv.get("visit", "")
        trt = kv.get("treatment", "")
        if vis == "Day1_BL":
            assert sid not in bl_subjects, f"Duplicate baseline subject {sid} in GSE80060!"
            bl_subjects.add(sid)
            if dis == "SJIA":
                sjia_bl_samps.append(gsm)
                if trt == "Canakinumab":
                    cana_d1[sid] = gsm
                elif trt == "Placebo":
                    pbo_d1[sid] = gsm
            elif dis == "Healthy":
                healthy_bl_samps.append(gsm)
        elif vis == "Day3" and dis == "SJIA":
            if trt == "Canakinumab":
                cana_d3[sid] = gsm
            elif trt == "Placebo":
                pbo_d3[sid] = gsm

    cana_pairs = sorted(set(cana_d1) & set(cana_d3))
    cana_pairs_sjia1 = [s for s in cana_pairs if s.startswith("SJIA_1_")]
    cana_pairs_sjia2 = [s for s in cana_pairs if s.startswith("SJIA_2_")]
    pbo_pairs = sorted(set(pbo_d1) & set(pbo_d3))
    assert len(sjia_bl_samps) == 104 and len(healthy_bl_samps) == 22
    assert len(cana_pairs) == 65 and len(cana_pairs_sjia1) == 43 and len(cana_pairs_sjia2) == 22 and len(pbo_pairs) == 9
    assert all(s.startswith("SJIA_2_") for s in pbo_pairs)
    assert len(set(cana_pairs) & set(pbo_pairs)) == 0

    cohort_summary.append(
        {
            "gse": "GSE80060",
            "pmid": "28115015",
            "platform": "GPL570 (HG-U133 Plus 2.0)",
            "tissue": "Whole blood",
            "disease_domain": "Systemic JIA (Still's) + Canakinumab vs Placebo Trial",
            "total_arrays": 206,
            "unique_subjects_analyzed": len(bl_subjects),
            "design_type": "Unpaired baseline (1/subject) + Paired longitudinal Day 3 vs Day 1 PD + DiD & leukocyte audit",
            "log2_transformed_by_script": log80,
            "groups_summary": (
                f"Baseline sJIA={len(sjia_bl_samps)} vs Healthy={len(healthy_bl_samps)}; "
                f"Paired Canakinumab={len(cana_pairs)} pairs (SJIA_1 open-label={len(cana_pairs_sjia1)}, SJIA_2 randomized={len(cana_pairs_sjia2)}); "
                f"Paired Placebo (SJIA_2)={len(pbo_pairs)} pairs"
            ),
        }
    )

    for g in PANEL_GENES:
        st = hedges_g_unpaired(df80.loc[g, sjia_bl_samps].to_numpy(float), df80.loc[g, healthy_bl_samps].to_numpy(float))
        unpaired_rows.append(
            {
                "contrast_id": "GSE80060_sJIA_BL_vs_Healthy",
                "gse": "GSE80060",
                "pmid": "28115015",
                "contrast_label": "sJIA Baseline vs Healthy (Whole Blood)",
                "tissue": "Whole blood",
                "gene": g,
                "probe_id": probes80[g],
                "is_primary_disease_contrast": True,
                **st,
            }
        )

    for pid_c, plbl, pairs, d1_map, d3_map in [
        ("GSE80060_Canakinumab_Day3_vs_Day1", "sJIA Canakinumab Day 3 vs Day 1 (Paired PD)", cana_pairs, cana_d1, cana_d3),
        ("GSE80060_Placebo_Day3_vs_Day1", "sJIA Placebo Day 3 vs Day 1 (Paired Neg Control)", pbo_pairs, pbo_d1, pbo_d3),
    ]:
        pre_cols = [d1_map[s] for s in pairs]
        post_cols = [d3_map[s] for s in pairs]
        for g in PANEL_GENES:
            st_p = cohens_dz_paired(df80.loc[g, post_cols].to_numpy(float), df80.loc[g, pre_cols].to_numpy(float))
            paired_rows.append(
                {
                    "contrast_id": pid_c,
                    "gse": "GSE80060",
                    "pmid": "28115015",
                    "contrast_label": plbl,
                    "tissue": "Whole blood",
                    "gene": g,
                    "probe_id": probes80[g],
                    **st_p,
                }
            )

    # Formal Canakinumab-vs-Placebo DiD (both SJIA_2 randomized n=22 vs n=9 and pooled n=65 vs n=9)
    # + Whole-blood neutrophil/T-cell deconvolution & within-subject delta correlations
    cana65_pre = [cana_d1[s] for s in cana_pairs]
    cana65_post = [cana_d3[s] for s in cana_pairs]
    cana22_pre = [cana_d1[s] for s in cana_pairs_sjia2]
    cana22_post = [cana_d3[s] for s in cana_pairs_sjia2]
    pbo9_pre = [pbo_d1[s] for s in pbo_pairs]
    pbo9_post = [pbo_d3[s] for s in pbo_pairs]

    delta_csf3r_65 = df80_full.loc["CSF3R", cana65_post].to_numpy(float) - df80_full.loc["CSF3R", cana65_pre].to_numpy(float)
    delta_cd3d_65 = df80_full.loc["CD3D", cana65_post].to_numpy(float) - df80_full.loc["CD3D", cana65_pre].to_numpy(float)
    delta_s100a8_65 = df80_full.loc["S100A8", cana65_post].to_numpy(float) - df80_full.loc["S100A8", cana65_pre].to_numpy(float)

    did_leuk_rows: list[dict[str, Any]] = []
    for g in all_sjia_genes:
        g_group = "inflammasome_panel" if g in PANEL_GENES else LEUKOCYTE_MARKERS[g]
        bl_st = hedges_g_unpaired(df80_full.loc[g, sjia_bl_samps].to_numpy(float), df80_full.loc[g, healthy_bl_samps].to_numpy(float))
        d_c65 = df80_full.loc[g, cana65_post].to_numpy(float) - df80_full.loc[g, cana65_pre].to_numpy(float)
        d_c22 = df80_full.loc[g, cana22_post].to_numpy(float) - df80_full.loc[g, cana22_pre].to_numpy(float)
        d_p9 = df80_full.loc[g, pbo9_post].to_numpy(float) - df80_full.loc[g, pbo9_pre].to_numpy(float)

        st_c65 = cohens_dz_paired(df80_full.loc[g, cana65_post].to_numpy(float), df80_full.loc[g, cana65_pre].to_numpy(float))
        st_c22 = cohens_dz_paired(df80_full.loc[g, cana22_post].to_numpy(float), df80_full.loc[g, cana22_pre].to_numpy(float))
        st_p9 = cohens_dz_paired(df80_full.loc[g, pbo9_post].to_numpy(float), df80_full.loc[g, pbo9_pre].to_numpy(float))

        # Formal Welch DiD on within-subject Day3 - Day1 change scores
        t_did_22, p_did_22 = stats.ttest_ind(d_c22, d_p9, equal_var=False)
        t_did_65, p_did_65 = stats.ttest_ind(d_c65, d_p9, equal_var=False)

        r_csf3r, p_csf3r = stats.pearsonr(d_c65, delta_csf3r_65)
        r_cd3d, p_cd3d = stats.pearsonr(d_c65, delta_cd3d_65)
        r_s100a8, p_s100a8 = stats.pearsonr(d_c65, delta_s100a8_65)

        did_leuk_rows.append(
            {
                "gene": g,
                "gene_group": g_group,
                "probe_id": probes80_full[g],
                "bl_sjia_vs_healthy_hedges_g": bl_st["hedges_g"],
                "bl_sjia_vs_healthy_log2fc": bl_st["log2_fc"],
                "bl_sjia_vs_healthy_p": bl_st["p_value"],
                "cana_pooled_n65_delta_log2fc": st_c65["mean_paired_log2_fc"],
                "cana_pooled_n65_cohens_dz": st_c65["cohens_dz"],
                "cana_pooled_n65_p": st_c65["p_value"],
                "cana_sjia2_n22_delta_log2fc": st_c22["mean_paired_log2_fc"],
                "cana_sjia2_n22_cohens_dz": st_c22["cohens_dz"],
                "cana_sjia2_n22_p": st_c22["p_value"],
                "placebo_sjia2_n9_delta_log2fc": st_p9["mean_paired_log2_fc"],
                "placebo_sjia2_n9_cohens_dz": st_p9["cohens_dz"],
                "placebo_sjia2_n9_p": st_p9["p_value"],
                "did_sjia2_n22_vs_n9_diff_log2fc": round(float(np.mean(d_c22) - np.mean(d_p9)), 4),
                "did_sjia2_n22_vs_n9_welch_t": round(float(t_did_22), 4),
                "did_sjia2_n22_vs_n9_p": float(p_did_22),
                "did_pooled_n65_vs_n9_diff_log2fc": round(float(np.mean(d_c65) - np.mean(d_p9)), 4),
                "did_pooled_n65_vs_n9_welch_t": round(float(t_did_65), 4),
                "did_pooled_n65_vs_n9_p": float(p_did_65),
                "corr_delta_vs_CSF3R_r": round(float(r_csf3r), 4),
                "corr_delta_vs_CSF3R_p": float(p_csf3r),
                "corr_delta_vs_CD3D_r": round(float(r_cd3d), 4),
                "corr_delta_vs_CD3D_p": float(p_cd3d),
                "corr_delta_vs_S100A8_r": round(float(r_s100a8), 4),
                "corr_delta_vs_S100A8_p": float(p_s100a8),
            }
        )

    df_did = pd.DataFrame(did_leuk_rows)
    # BH-FDR within the 12-gene inflammasome panel (matching prespecified family) AND across all 19 genes
    panel_mask = df_did["gene_group"] == "inflammasome_panel"
    df_did["did_sjia2_q_bh_panel12"] = np.nan
    df_did["did_pooled_q_bh_panel12"] = np.nan
    _, q22_12, _, _ = multipletests(df_did.loc[panel_mask, "did_sjia2_n22_vs_n9_p"].to_numpy(float), method="fdr_bh")
    _, q65_12, _, _ = multipletests(df_did.loc[panel_mask, "did_pooled_n65_vs_n9_p"].to_numpy(float), method="fdr_bh")
    df_did.loc[panel_mask, "did_sjia2_q_bh_panel12"] = q22_12
    df_did.loc[panel_mask, "did_pooled_q_bh_panel12"] = q65_12
    _, q22_19, _, _ = multipletests(df_did["did_sjia2_n22_vs_n9_p"].to_numpy(float), method="fdr_bh")
    _, q65_19, _, _ = multipletests(df_did["did_pooled_n65_vs_n9_p"].to_numpy(float), method="fdr_bh")
    df_did["did_sjia2_q_bh_all19"] = q22_19
    df_did["did_pooled_q_bh_all19"] = q65_19

    # ------------------------------------------------------------------
    # Cohort 3: GSE87466 (Active Ulcerative Colitis Colon Mucosa, GPL13158, PMID:29401083)
    # ------------------------------------------------------------------
    p87 = ensure_geo_file("GSE87466_series_matrix.txt.gz")
    m87, df87_raw = parse_series_matrix(p87, all_pm_probes)
    df87, probes87, log87 = collapse_probes_to_genes(df87_raw, gene_probe_map, is_ht_pm=True)
    gsms87 = list(df87.columns)
    chars87 = m87["!Sample_characteristics_ch1"]

    uc_samps, norm_samps = [], []
    subj87: set[str] = set()
    for i, gsm in enumerate(gsms87):
        c_blob = " | ".join(c[i] for c in chars87)
        # subject check
        for row in chars87:
            if row[i].lower().startswith("subject:"):
                sid = row[i].split(":", 1)[1].strip()
                assert sid not in subj87, f"Duplicate subject {sid} in GSE87466!"
                subj87.add(sid)
        if "Ulcerative Colitis" in c_blob:
            uc_samps.append(gsm)
        elif "disease: Normal" in c_blob:
            norm_samps.append(gsm)
    assert len(uc_samps) == 87 and len(norm_samps) == 21

    cohort_summary.append(
        {
            "gse": "GSE87466",
            "pmid": "29401083",
            "platform": "GPL13158 (HT HG-U133+ PM)",
            "tissue": "Colon mucosa",
            "disease_domain": "Active Ulcerative Colitis (IBD)",
            "total_arrays": 108,
            "unique_subjects_analyzed": 108,
            "design_type": "Unpaired cross-sectional (0 pseudo-replication)",
            "log2_transformed_by_script": log87,
            "groups_summary": "Active UC=87; Normal colon=21",
        }
    )

    for g in PANEL_GENES:
        st = hedges_g_unpaired(df87.loc[g, uc_samps].to_numpy(float), df87.loc[g, norm_samps].to_numpy(float))
        unpaired_rows.append(
            {
                "contrast_id": "GSE87466_UC_vs_Normal",
                "gse": "GSE87466",
                "pmid": "29401083",
                "contrast_label": "Ulcerative Colitis vs Normal Colon Mucosa",
                "tissue": "Colon mucosa",
                "gene": g,
                "probe_id": probes87[g],
                "is_primary_disease_contrast": True,
                **st,
            }
        )

    # ------------------------------------------------------------------
    # Cohort 4: GSE55235 (Rheumatoid Arthritis & Osteoarthritis Synovium, GPL96, PMID:24690414)
    # ------------------------------------------------------------------
    p55 = ensure_geo_file("GSE55235_series_matrix.txt.gz")
    m55, df55_raw = parse_series_matrix(p55, all_std_probes)
    df55, probes55, log55 = collapse_probes_to_genes(df55_raw, gene_probe_map, is_ht_pm=False)
    gsms55 = list(df55.columns)
    chars55 = m55["!Sample_characteristics_ch1"]

    ra_samps, oa_samps, ctrl55_samps = [], [], []
    for i, gsm in enumerate(gsms55):
        c_blob = " | ".join(c[i] for c in chars55).lower()
        if "rheumatoid arthritis" in c_blob:
            ra_samps.append(gsm)
        elif "osteoarthrit" in c_blob:
            oa_samps.append(gsm)
        elif "healthy control" in c_blob:
            ctrl55_samps.append(gsm)
    assert len(ra_samps) == 10 and len(oa_samps) == 10 and len(ctrl55_samps) == 10

    cohort_summary.append(
        {
            "gse": "GSE55235",
            "pmid": "24690414",
            "platform": "GPL96 (HG-U133A)",
            "tissue": "Joint synovium",
            "disease_domain": "Rheumatoid Arthritis & Osteoarthritis Synovium",
            "total_arrays": 30,
            "unique_subjects_analyzed": 30,
            "design_type": "Unpaired cross-sectional (0 pseudo-replication)",
            "log2_transformed_by_script": log55,
            "groups_summary": "RA=10; OA=10; Healthy synovium=10",
        }
    )

    for cid, label, g_case, is_prim in [
        ("GSE55235_RA_vs_Healthy", "Rheumatoid Arthritis vs Healthy Synovium", ra_samps, True),
        ("GSE55235_OA_vs_Healthy", "Osteoarthritis vs Healthy Synovium (Non-Autoimmune)", oa_samps, False),
    ]:
        for g in PANEL_GENES:
            st = hedges_g_unpaired(df55.loc[g, g_case].to_numpy(float), df55.loc[g, ctrl55_samps].to_numpy(float))
            unpaired_rows.append(
                {
                    "contrast_id": cid,
                    "gse": "GSE55235",
                    "pmid": "24690414",
                    "contrast_label": label,
                    "tissue": "Joint synovium",
                    "gene": g,
                    "probe_id": probes55[g],
                    "is_primary_disease_contrast": is_prim,
                    **st,
                }
            )

    df_cohort = pd.DataFrame(cohort_summary)
    df_unp = pd.DataFrame(unpaired_rows)
    df_pair = pd.DataFrame(paired_rows)

    # Within-contrast and global BH-FDR correction (separately for unpaired and paired families)
    df_unp["q_bh_within"] = np.nan
    for cid, grp in df_unp.groupby("contrast_id"):
        _, qv, _, _ = multipletests(grp["p_value"].to_numpy(float), method="fdr_bh")
        df_unp.loc[grp.index, "q_bh_within"] = qv
    _, qg_u, _, _ = multipletests(df_unp["p_value"].to_numpy(float), method="fdr_bh")
    df_unp["q_bh_global"] = qg_u

    df_pair["q_bh_within"] = np.nan
    for cid, grp in df_pair.groupby("contrast_id"):
        _, qv, _, _ = multipletests(grp["p_value"].to_numpy(float), method="fdr_bh")
        df_pair.loc[grp.index, "q_bh_within"] = qv
    _, qg_p, _, _ = multipletests(df_pair["p_value"].to_numpy(float), method="fdr_bh")
    df_pair["q_bh_global"] = qg_p

    df_cohort.to_csv(RESULTS_DIR / "geo_cohort_summary.csv", index=False)
    df_unp.to_csv(RESULTS_DIR / "geo_inflammasome_unpaired_de.csv", index=False)
    df_pair.to_csv(RESULTS_DIR / "geo_inflammasome_paired_pd.csv", index=False)
    df_did.to_csv(RESULTS_DIR / "geo_sjia_did_and_leukocyte_audit.csv", index=False)
    return df_cohort, df_unp, df_pair, df_did


def main() -> None:
    print("[1/3] Fetching Open Targets v4 scores & gnomAD constraint for 8 inflammasome genes x 8 diseases...")
    df_ot, df_const = fetch_opentargets()
    print(f"      Saved {len(df_ot)} target-disease rows and {len(df_const)} gnomAD constraint rows.")

    print("[2/3] Verifying UniProtKB sequences & exact token-boundary ClinVar variants...")
    df_cv, uniprot_meta = fetch_clinvar_and_uniprot()
    print(f"      Verified {len(df_cv)}/{len(CLINVAR_VARIANTS)} ClinVar/UniProt records (100% exact match).")

    print("[3/3] Analyzing 4 independent human autoinflammatory/autoimmune GEO cohorts (12-gene panel + 7 leukocyte markers)...")
    gene_probe_map = fetch_mygene_probes(PANEL_GENES, "mygene_inflammasome_panel12.json")
    leukocyte_probe_map = fetch_mygene_probes(list(LEUKOCYTE_MARKERS.keys()), "mygene_leukocyte_markers7.json")
    df_coh, df_unp, df_pair, df_did = analyze_geo_cohorts(gene_probe_map, leukocyte_probe_map)
    print(
        f"      Saved {len(df_coh)} cohorts, {len(df_unp)} unpaired DE rows, "
        f"{len(df_pair)} paired PD rows, {len(df_did)} sJIA DiD/leukocyte audit rows."
    )

    summary = {
        "n_ot_genes": len(TARGETS),
        "n_ot_diseases": len(DISEASES),
        "n_clinvar_verified": len(df_cv),
        "uniprot_proteins": uniprot_meta,
        "nlrp3_top_ot_diseases": df_ot[df_ot["gene"] == "NLRP3"]
        .sort_values("ot_overall_score", ascending=False)[["disease_name", "ot_overall_score", "genetic_association", "clinical"]]
        .to_dict(orient="records"),
        "geo_cohorts": df_coh.to_dict(orient="records"),
        "geo_top_unpaired_nlrp3_il1b": df_unp[
            df_unp["gene"].isin(["NLRP3", "IL1B", "CASP1", "GSDMD", "MEFV", "IL1RN", "NFE2L2", "AMBRA1"])
            & df_unp["is_primary_disease_contrast"]
        ][["contrast_id", "gene", "hedges_g", "log2_fc", "p_value", "q_bh_within"]].to_dict(orient="records"),
        "geo_paired_canakinumab_vs_placebo": df_pair[
            ["contrast_id", "gene", "n_pairs", "cohens_dz", "mean_paired_log2_fc", "p_value", "q_bh_within"]
        ].to_dict(orient="records"),
        "geo_sjia_did_and_leukocyte_audit": df_did[
            [
                "gene",
                "gene_group",
                "bl_sjia_vs_healthy_hedges_g",
                "cana_pooled_n65_cohens_dz",
                "did_sjia2_n22_vs_n9_p",
                "did_sjia2_q_bh_panel12",
                "did_pooled_n65_vs_n9_p",
                "did_pooled_q_bh_panel12",
                "corr_delta_vs_CSF3R_r",
                "corr_delta_vs_CD3D_r",
            ]
        ].to_dict(orient="records"),
    }
    (RESULTS_DIR / "genomics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! Summary written to results/genomics_summary.json")


if __name__ == "__main__":
    main()
