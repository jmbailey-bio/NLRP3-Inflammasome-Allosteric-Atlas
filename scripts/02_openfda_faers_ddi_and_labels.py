#!/usr/bin/env python3
"""Script 02: Untruncated 2026 FDA Labels (OpenFDA + DailyMed SPL XML v2 + Drugs@FDA),
Contemporaneous (2022-2026) Strictly Disjoint Indication-Stratified FAERS Forensics
(Canakinumab, Anakinra, Rilonacept/ARCALYST, Colchicine), Indication-Channeling Sub-Stratification,
and Label-Anchored Exact Two-Sided Fisher DDI Co-Reporting Forensics.

Outputs (tracked under results/):
  - results/fda_2026_labels_audit.csv
  - results/fda_2026_label_ddi_excerpts.json
  - results/faers_stratum_summary.csv
  - results/faers_head_to_head_endpoints.csv
  - results/faers_sensitivity_audit.csv
  - results/faers_indication_channeling_audit.csv
  - results/faers_duration_summary.csv
  - results/faers_ddi_forensics.csv
  - results/faers_summary.json
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

try:
    import certifi

    _SSL_CTX: ssl.SSLContext | None = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "openfda"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "NLRP3-Inflammasome-Allosteric-Atlas/1.0"
WINDOW_START = "20220101"
WINDOW_END = "20261231"
WINDOW_QUERY = f"receivedate:[{WINDOW_START} TO {WINDOW_END}]"


# =============================================================================
# Hardened OpenFDA HTTP / Pagination / Statistics Primitives (unit-tested!)
# =============================================================================

def _validate_openfda_payload(payload: Any, url: str, require_meta_results: bool = True) -> dict[str, Any]:
    """Strictly validate an OpenFDA JSON response object."""
    if not isinstance(payload, dict):
        raise RuntimeError(f"OpenFDA returned non-dict payload ({type(payload).__name__}) for {url}")
    if "error" in payload:
        raise RuntimeError(f"OpenFDA payload contains error object for {url}: {payload['error']}")
    if require_meta_results and "count=" not in url:
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta' for {url}")
        meta_results = meta.get("results")
        if not isinstance(meta_results, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta.results' for {url}")
        total = meta_results.get("total")
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise RuntimeError(
                f"OpenFDA payload has invalid meta.results.total ({total!r}, type={type(total).__name__}) for {url}"
            )
    results = payload.get("results")
    if not isinstance(results, list):
        raise RuntimeError(
            f"OpenFDA payload missing list 'results' ({type(results).__name__}) for {url}"
        )
    if require_meta_results and "count=" not in url:
        total_val = payload["meta"]["results"]["total"]
        if total_val == 0 and len(results) > 0:
            raise RuntimeError(
                f"OpenFDA inconsistent payload: meta.results.total=0 with {len(results)} non-empty results for {url}"
            )
    return payload


def _urlopen_portable(req: urllib.request.Request, timeout: int) -> Any:
    if _SSL_CTX is not None:
        return urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_json(
    url: str,
    cache_dir: Path | None = None,
    retries: int = 5,
    timeout: int = 35,
    min_sleep_s: float = 0.28,
    require_meta_results: bool = True,
) -> dict[str, Any]:
    """Hardened OpenFDA JSON fetcher.

    Semantics:
    - Strictly checks HTTP status 404 BEFORE inspecting JSON error body.
    - ONLY HTTP 404 with error.code == 'NOT_FOUND' and 'no matches found' in message -> total=0 empty payload.
    - HTTP 404 with ENDPOINT_NOT_FOUND or unparseable body -> RuntimeError.
    - HTTP 503 with NOT_FOUND body -> retried and raises RuntimeError if exhausted (NEVER treated as 0!).
    - Validates dict payload, dict meta/meta.results, non-bool non-negative int total, list results.
    """
    cfile: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cfile = cache_dir / f"req_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.json"
        if cfile.exists():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            return _validate_openfda_payload(cached, url, require_meta_results=require_meta_results)

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(min(2.5 * (2 ** (attempt - 1)), 25.0))
        elif min_sleep_s > 0:
            time.sleep(min_sleep_s)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with _urlopen_portable(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                if raw_bytes[:2] == b"\x1f\x8b":
                    raw_bytes = gzip.decompress(raw_bytes)
                raw_txt = raw_bytes.decode("utf-8")
            payload = json.loads(raw_txt)
            validated = _validate_openfda_payload(payload, url, require_meta_results=require_meta_results)
            if cfile is not None:
                cfile.write_text(json.dumps(validated), encoding="utf-8")
            return validated
        except urllib.error.HTTPError as exc:
            raw_err = exc.read() if getattr(exc, "fp", None) is not None else b""
            if raw_err[:2] == b"\x1f\x8b":
                raw_err = gzip.decompress(raw_err)
            raw = raw_err.decode("utf-8", errors="replace")
            if exc.code == 404:
                try:
                    parsed = json.loads(raw)
                except Exception as parse_exc:
                    raise RuntimeError(f"OpenFDA HTTP 404 unparseable JSON for {url}: {raw[:200]}") from parse_exc
                if not isinstance(parsed, dict) or not isinstance(parsed.get("error"), dict):
                    raise RuntimeError(f"OpenFDA HTTP 404 malformed error object for {url}: {raw[:200]}")
                err_code = str(parsed["error"].get("code", "")).upper()
                err_msg = str(parsed["error"].get("message", ""))
                if err_code == "NOT_FOUND" and "no matches found" in err_msg.lower():
                    empty: dict[str, Any] = {
                        "meta": {"results": {"total": 0}},
                        "results": [],
                        "_openfda_not_found": True,
                    }
                    if cfile is not None:
                        cfile.write_text(json.dumps(empty), encoding="utf-8")
                    return empty
                raise RuntimeError(f"OpenFDA HTTP 404 ({err_code}): {err_msg} [{url}]") from exc
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                last_err = exc
                continue
            raise RuntimeError(f"OpenFDA HTTP {exc.code} for {url}: {raw[:200]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                last_err = exc
                continue
            raise RuntimeError(f"OpenFDA request failed after {retries + 1} attempts for {url}: {exc}") from exc

    raise RuntimeError(f"OpenFDA exhausted retries for {url}: {last_err}")


def fetch_all_records(
    base_url: str,
    cache_file: Path | None = None,
    page_size: int = 100,
    max_records: int = 25000,
    retries: int = 5,
    timeout: int = 45,
    min_sleep_s: float = 0.28,
    record_projector: Any | None = None,
) -> list[dict[str, Any]]:
    """Fetch ALL records matching an OpenFDA query without silent truncation.

    Never writes cache_file unless len(records) == meta.results.total, meta.results.total remains
    constant across pages, and zero duplicate safetyreportids occur across pages.
    """
    if cache_file is not None and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and isinstance(cached.get("records"), list):
            exp = cached.get("expected_total")
            if not isinstance(exp, bool) and isinstance(exp, int) and exp >= 0 and exp == len(cached["records"]):
                c_recs = cached["records"]
                c_sids = [
                    str(r.get("safetyreportid", "")).strip()
                    for r in c_recs
                    if isinstance(r, dict) and str(r.get("safetyreportid", "")).strip()
                ]
                if len(c_sids) == len(set(c_sids)):
                    return c_recs

    sep = "&" if "?" in base_url else "?"
    first_url = f"{base_url}{sep}limit={page_size}&skip=0"
    first_page = fetch_json(
        first_url,
        cache_dir=None,
        retries=retries,
        timeout=timeout,
        min_sleep_s=min_sleep_s,
        require_meta_results=True,
    )
    total = int(first_page["meta"]["results"]["total"])
    if total == 0:
        if first_page["results"]:
            raise RuntimeError(f"OpenFDA inconsistent payload: meta.results.total=0 with non-empty results for {base_url}")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"expected_total": 0, "records": []}), encoding="utf-8")
        return []
    if total > max_records:
        raise RuntimeError(f"OpenFDA total={total} exceeds max_records={max_records} for {base_url}")

    proj = record_projector if record_projector is not None else (lambda r: r)
    seen_sids: set[str] = set()
    records: list[dict[str, Any]] = []
    for raw_r in first_page["results"]:
        sid = str(raw_r.get("safetyreportid", "")).strip() if isinstance(raw_r, dict) else ""
        if sid:
            if sid in seen_sids:
                raise RuntimeError(f"OpenFDA pagination returned duplicate safetyreportid {sid!r} on page 1 for {base_url}")
            seen_sids.add(sid)
        records.append(proj(raw_r))

    skip = len(records)
    while skip < total:
        if not first_page["results"]:
            raise RuntimeError(f"OpenFDA pagination stalled at 0/{total} for {base_url}")
        page_url = f"{base_url}{sep}limit={page_size}&skip={skip}"
        page = fetch_json(
            page_url,
            cache_dir=None,
            retries=retries,
            timeout=timeout,
            min_sleep_s=min_sleep_s,
            require_meta_results=True,
        )
        page_total = int(page["meta"]["results"]["total"])
        if page_total != total:
            raise RuntimeError(
                f"OpenFDA meta.results.total changed mid-pagination ({total} -> {page_total}) at skip={skip} for {base_url}"
            )
        batch = page["results"]
        if not batch:
            raise RuntimeError(
                f"OpenFDA pagination truncated: received {len(records)} of expected {total} records for {base_url}"
            )
        for raw_r in batch:
            sid = str(raw_r.get("safetyreportid", "")).strip() if isinstance(raw_r, dict) else ""
            if sid:
                if sid in seen_sids:
                    raise RuntimeError(
                        f"OpenFDA pagination returned duplicate safetyreportid {sid!r} at skip={skip} for {base_url}"
                    )
                seen_sids.add(sid)
            records.append(proj(raw_r))
        skip = len(records)

    if len(records) != total:
        raise RuntimeError(
            f"OpenFDA pagination count mismatch: received {len(records)} vs meta.results.total={total} for {base_url}"
        )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"expected_total": total, "records": records}), encoding="utf-8")
    return records


def safe_fisher_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact two-sided Fisher test + sample OR + log-Wald 95% CI + proportion ratio with 0/0->NaN & HA guards."""
    for v in (a, b, c, d):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
            raise ValueError(f"Invalid 2x2 cell count: {v!r}")
    a, b, c, d = int(a), int(b), int(c), int(d)
    n1 = a + b
    n2 = c + d

    p1 = (a / n1) if n1 > 0 else float("nan")
    p2 = (c / n2) if n2 > 0 else float("nan")

    if n1 == 0 or n2 == 0:
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": float("nan"),
            "or_raw": float("nan"),
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "or_method": "undefined_zero_margin",
            "fisher_p": float("nan"),
        }

    _, fisher_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")

    if a == 0 and c == 0:
        pr = float("nan")
    elif a == 0 and c > 0:
        pr = 0.0
    elif c == 0 and a > 0:
        pr = float("inf")
    else:
        pr = p1 / p2

    if (a == 0 and c == 0) or (b == 0 and d == 0):
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": float("nan"),
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "or_method": "undefined_zero_margin",
            "fisher_p": float(fisher_p),
        }

    if a > 0 and b > 0 and c > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
        hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": or_val,
            "or_reported": or_val,
            "ci95_low": lo,
            "ci95_high": hi,
            "or_method": "sample_or_log_wald_ci_exact_fisher_p",
            "fisher_p": float(fisher_p),
        }

    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ha = (aa * dd) / (bb * cc)
    se_ha = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo_ha = math.exp(math.log(or_ha) - 1.959963984540054 * se_ha)
    hi_ha = math.exp(math.log(or_ha) + 1.959963984540054 * se_ha)

    if a == 0 and c > 0:
        return {
            "p1": p1,
            "p2": p2,
            "proportion_ratio": pr,
            "or_raw": 0.0,
            "or_reported": or_ha,
            "ci95_low": lo_ha,
            "ci95_high": hi_ha,
            "or_method": "OR_HA_zero_exposed",
            "fisher_p": float(fisher_p),
        }
    return {
        "p1": p1,
        "p2": p2,
        "proportion_ratio": pr,
        "or_raw": float("inf") if (c == 0 or b == 0) else (a * d) / (b * c),
        "or_reported": or_ha,
        "ci95_low": lo_ha,
        "ci95_high": hi_ha,
        "or_method": "OR_HA_continuity_corrected",
        "fisher_p": float(fisher_p),
    }


def _openfda_event_url(search_expr: str) -> str:
    return f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(search_expr, safe='')}"


def _openfda_count(search_expr: str) -> int:
    url = f"{_openfda_event_url(search_expr)}&limit=1"
    res = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=True)
    return int(res["meta"]["results"]["total"])


def _fetch_openfda_meta_last_updated() -> str:
    url = "https://api.fda.gov/drug/event.json?limit=1"
    res = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=True)
    return str((res.get("meta") or {}).get("last_updated", ""))


# =============================================================================
# Part 1: Full Untruncated 2026 FDA Labels (OpenFDA + DailyMed SPL XML v2 + Drugs@FDA)
# =============================================================================

FIVE_FDA_PRODUCTS = [
    {
        "brand": "ILARIS",
        "generic": "CANAKINUMAB",
        "application_number": "BLA125319",
        "mechanism_class": "Anti-IL-1beta mAb (downstream)",
        "dailymed_setid_fallback": "7d271f3b-e4f9-4d80-8dcf-28d49123f80e",
        "expected_efficacy_suppls": {
            "62": ("2013-05-09", "sJIA"),
            "85": ("2016-09-23", "FMF/TRAPS/HIDS-MKD"),
            "97": ("2020-06-16", "AOSD"),
            "107": ("2023-08-25", "Gout flares"),
        },
        "supplemental_indications_summary": "CAPS (2009-06-17 ORIG); sJIA (2013-05-09 SUPPL-62); FMF/TRAPS/HIDS-MKD (2016-09-23 SUPPL-85/86/87); AOSD (2020-06-16 SUPPL-97); Gout flares (2023-08-25 SUPPL-107)",
        "us_label_asymmetry_note": "On-label for CAPS, sJIA, AOSD, FMF/TRAPS/MKD, and mid-window Gout (Aug 2023); off-label in pericarditis",
    },
    {
        "brand": "KINERET",
        "generic": "ANAKINRA",
        "application_number": "BLA103950",
        "mechanism_class": "Recombinant IL-1Ra (IL-1alpha/beta receptor antagonist)",
        "dailymed_setid_fallback": "d9d74915-6606-4570-9c52-c4001d3177de",
        "expected_efficacy_suppls": {
            "5136": ("2012-12-21", "NOMID"),
            "5189": ("2020-12-18", "DIRA"),
        },
        "supplemental_indications_summary": "RA (2001-11-14 ORIG); NOMID (2012-12-21 SUPPL-5136); DIRA (2020-12-18 SUPPL-5189); COVID-19 pneumonia EUA (2022-11-08)",
        "us_label_asymmetry_note": "Off-label in US for Still's/sJIA, pericarditis, gout, and HLH/MAS/CRS (FDA COVID-19 EUA Nov 2022)",
    },
    {
        "brand": "ARCALYST",
        "generic": "RILONACEPT",
        "application_number": "BLA125249",
        "mechanism_class": "IL-1 trap Fc-fusion (IL-1alpha/beta decoy receptor)",
        "dailymed_setid_fallback": "ad965f38-dd22-4607-a673-2fb92f3b527a",
        "expected_efficacy_suppls": {
            "47": ("2020-12-18", "DIRA"),
            "49": ("2021-03-18", "Recurrent Pericarditis"),
        },
        "supplemental_indications_summary": "CAPS (2008-02-27 ORIG); DIRA (2020-12-18 SUPPL-47); Recurrent Pericarditis (2021-03-18 SUPPL-49)",
        "us_label_asymmetry_note": "Only FDA-approved recurrent pericarditis therapy (Mar 2021 launch -> specialty-hub/Weber reporting surge in 2022-2026)",
    },
    {
        "brand": "COLCRYS",
        "generic": "COLCHICINE",
        "application_number": "NDA022352",
        "mechanism_class": "Microtubule/NLRP3-assembly inhibitor (gout & FMF, 0.6 mg)",
        "dailymed_setid_fallback": "d6adc880-5499-4691-93f3-27c87902d5fc",
        "expected_efficacy_suppls": {},
        "supplemental_indications_summary": "Acute gout flares & FMF (2009-07-29 ORIG; prophylaxis of gout flares)",
        "us_label_asymmetry_note": "On-label for gout/FMF; guideline-recommended but off-label in US for pericarditis (generic/repackager SPLs dominate NDA022352)",
    },
    {
        "brand": "LODOCO",
        "generic": "COLCHICINE",
        "application_number": "NDA215727",
        "mechanism_class": "Low-dose microtubule/inflammasome inhibitor (ASCVD, 0.5 mg)",
        "dailymed_setid_fallback": "ff06d68f-d65f-d097-e053-6294a90a7e5f",
        "expected_efficacy_suppls": {},
        "supplemental_indications_summary": "ASCVD cardiovascular risk reduction (2023-06-16 ORIG)",
        "us_label_asymmetry_note": "Mid-window FDA launch (Jun 2023) for chronic ASCVD; universal Sec 4 strong CYP3A4/P-gp contraindication",
    },
]


def _fetch_dailymed_spl_sections(set_id: str) -> dict[str, str]:
    cfile = CACHE_DIR / f"dailymed_{set_id}.xml"
    if not cfile.exists():
        time.sleep(0.25)
        url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with _urlopen_portable(req, timeout=40) as resp:
            cfile.write_bytes(resp.read())
    xml_txt = cfile.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(xml_txt)
    ns = {"hl7": "urn:hl7-org:v3"}
    loinc_map = {
        "34066-1": "boxed_warning",
        "34070-3": "contraindications",
        "43685-7": "warnings_and_precautions",
        "34073-7": "drug_interactions",
        "34067-9": "indications_and_usage",
    }
    sections: dict[str, str] = {}
    for sec in root.findall(".//hl7:section", ns):
        code_el = sec.find("hl7:code", ns)
        if code_el is not None:
            code = code_el.attrib.get("code", "")
            if code in loinc_map:
                txt = " ".join(" ".join(sec.itertext()).split())
                sections[loinc_map[code]] = txt
    return sections


def _fetch_drugsfda_approvals(app_no: str) -> tuple[str, str, dict[str, str]]:
    """Fetch Drugs@FDA ORIG approval date, sponsor name, and approved SUPPL date map."""
    q_app = f'application_number:"{app_no}"'
    url = f"https://api.fda.gov/drug/drugsfda.json?search={urllib.parse.quote(q_app, safe='')}&limit=1"
    res = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=True)
    if not res["results"]:
        return "", "", {}
    rec = res["results"][0]
    sponsor = str(rec.get("sponsor_name", ""))
    subs = rec.get("submissions") or []
    orig_dates = sorted(
        str(s.get("submission_status_date", ""))
        for s in subs
        if str(s.get("submission_type", "")).upper() == "ORIG" and str(s.get("submission_status", "")).upper() == "AP"
    )
    raw_d = orig_dates[0] if orig_dates else ""
    fmt_d = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else raw_d
    suppl_dates: dict[str, str] = {}
    for s in subs:
        if str(s.get("submission_type", "")).upper() == "SUPPL" and str(s.get("submission_status", "")).upper() == "AP":
            snum = str(s.get("submission_number", "")).strip()
            sd = str(s.get("submission_status_date", "")).strip()
            if snum and len(sd) == 8:
                suppl_dates[snum] = f"{sd[:4]}-{sd[4:6]}-{sd[6:8]}"
    return fmt_d, sponsor, suppl_dates


STATIN_MYOPATHY_LABEL_RE = re.compile(r"(hmg-co\s*a|statin|atorvastatin|simvastatin|pravastatin)", flags=re.IGNORECASE)


def audit_2026_fda_labels() -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    excerpts: dict[str, Any] = {}

    for spec in FIVE_FDA_PRODUCTS:
        brand = spec["brand"]
        app_no = spec["application_number"]
        orig_date, sponsor, suppl_dates = _fetch_drugsfda_approvals(app_no)
        # Programmatically verify key supplemental efficacy approval dates against live Drugs@FDA!
        for snum, (exp_date, ind_lbl) in (spec.get("expected_efficacy_suppls") or {}).items():
            obs_date = suppl_dates.get(snum, "")
            if obs_date != exp_date:
                raise RuntimeError(
                    f"Drugs@FDA supplemental approval mismatch for {brand} ({app_no}) SUPPL-{snum} ({ind_lbl}): "
                    f"expected {exp_date}, observed {obs_date!r}"
                )

        q = f'openfda.application_number:"{app_no}"'
        url = f"https://api.fda.gov/drug/label.json?search={urllib.parse.quote(q, safe='')}&limit=10"
        res = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=True)
        recs = res.get("results", [])
        # Pick most recent effective_time and explicitly record actual SPL brand & labeler/repackager
        recs.sort(key=lambda r: str(r.get("effective_time", "")), reverse=True)
        rec = recs[0] if recs else {}
        of_rec = rec.get("openfda") or {}
        spl_brand = ", ".join(str(x) for x in (of_rec.get("brand_name") or [])) or brand
        spl_labeler = ", ".join(str(x) for x in (of_rec.get("manufacturer_name") or [])) or sponsor

        # Check whether a branded SPL exists separately when the newest NDA SPL is a repackager/generic
        branded_spl_date = ""
        branded_spl_setid = ""
        for r_cand in recs:
            c_brands = [str(b).upper() for b in ((r_cand.get("openfda") or {}).get("brand_name") or [])]
            if any(brand.upper() in cb for cb in c_brands):
                raw_bd = str(r_cand.get("effective_time", ""))
                branded_spl_date = f"{raw_bd[:4]}-{raw_bd[4:6]}-{raw_bd[6:8]}" if len(raw_bd) == 8 else raw_bd
                branded_spl_setid = str(r_cand.get("set_id", ""))
                break

        set_id = str(rec.get("set_id", "") or spec["dailymed_setid_fallback"])
        eff_raw = str(rec.get("effective_time", ""))
        eff_fmt = f"{eff_raw[:4]}-{eff_raw[4:6]}-{eff_raw[6:8]}" if len(eff_raw) == 8 else eff_raw

        def _join(key: str) -> str:
            val = rec.get(key)
            if isinstance(val, list):
                return " ".join(" ".join(str(x).split()) for x in val)
            return str(val or "")

        bw = _join("boxed_warning")
        ci = _join("contraindications")
        wp = " ".join(filter(None, [_join("warnings_and_cautions"), _join("warnings_and_precautions"), _join("warnings")]))
        ddi = " ".join(filter(None, [_join("drug_interactions"), _join("drug_interactions_table")]))
        ind = _join("indications_and_usage")
        source_used = "OpenFDA drug/label.json"

        # DailyMed SPL XML v2 fallback / completeness cross-check
        if len(wp) < 200 or len(ddi) < 100:
            try:
                dm = _fetch_dailymed_spl_sections(set_id)
                bw = bw or dm.get("boxed_warning", "")
                ci = ci or dm.get("contraindications", "")
                wp = wp if len(wp) >= len(dm.get("warnings_and_precautions", "")) else dm.get("warnings_and_precautions", "")
                ddi = ddi if len(ddi) >= len(dm.get("drug_interactions", "")) else dm.get("drug_interactions", "")
                ind = ind or dm.get("indications_and_usage", "")
                source_used = "OpenFDA + DailyMed SPL XML v2"
            except Exception:
                pass

        full_blob = " ".join([bw, ci, wp, ddi]).lower()
        rows.append(
            {
                "brand": brand,
                "generic": spec["generic"],
                "application_number": app_no,
                "sponsor": sponsor,
                "spl_brand_name": spl_brand,
                "spl_labeler": spl_labeler,
                "original_fda_approval_date": orig_date,
                "supplemental_indications_timeline": spec["supplemental_indications_summary"],
                "us_label_asymmetry_note": spec["us_label_asymmetry_note"],
                "label_effective_date": eff_fmt,
                "branded_spl_effective_date": branded_spl_date,
                "branded_spl_set_id": branded_spl_setid,
                "spl_set_id": set_id,
                "source": source_used,
                "mechanism_class": spec["mechanism_class"],
                "has_boxed_warning": bool(bw.strip()),
                "boxed_warning_chars": len(bw),
                "contraindications_chars": len(ci),
                "warnings_precautions_chars": len(wp),
                "drug_interactions_chars": len(ddi),
                "sec4_cyp3a4_pgp_contraindication": bool(re.search(r"(p-gp|p-glycoprotein|cyp3a4)", ci.lower())),
                "sec5_serious_infection_warning": bool(re.search(r"serious\s+infections?", wp.lower())),
                "sec5_neutropenia_or_blood_dyscrasia_warning": bool(
                    re.search(r"(neutropenia|blood\s+dyscrasias|pancytopenia|myelosuppression|cytopenia)", wp.lower())
                ),
                "sec5_mas_hlh_warning": bool(re.search(r"(macrophage\s+activation|hemophagocytic|hlh|\bmas\b)", wp.lower())),
                "sec5_myopathy_rhabdo_warning": bool(re.search(r"(myopathy|rhabdomyolysis|neuromuscular\s+toxicity)", wp.lower())),
                "sec5_fatal_overdose_or_toxicity_warning": bool(re.search(r"(fatal\s+colchicine|fatal\s+overdose|fatal\s+toxicity|fatalities)", full_blob)),
                "sec7_tnf_blocker_avoidance": bool(re.search(r"(tnf|tumor\s+necrosis\s+factor)", ddi.lower())),
                "sec7_strong_cyp3a4_pgp_directive": bool(re.search(r"(clarithromycin|cyclosporine|ketoconazole|itraconazole|ritonavir|strong\s+cyp3a4|p-gp)", ddi.lower())),
                "sec7_statin_myopathy_directive": bool(STATIN_MYOPATHY_LABEL_RE.search(ddi)),
            }
        )
        excerpts[brand] = {
            "application_number": app_no,
            "spl_brand_name": spl_brand,
            "spl_labeler": spl_labeler,
            "original_fda_approval_date": orig_date,
            "supplemental_indications_timeline": spec["supplemental_indications_summary"],
            "label_effective_date": eff_fmt,
            "branded_spl_effective_date": branded_spl_date,
            "spl_set_id": set_id,
            "indications_and_usage_full": ind,
            "boxed_warning_full": bw,
            "contraindications_full": ci,
            "warnings_precautions_full": wp,
            "drug_interactions_full": ddi,
        }

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fda_2026_labels_audit.csv", index=False)
    (RESULTS_DIR / "fda_2026_label_ddi_excerpts.json").write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    return df, excerpts


# =============================================================================
# Part 2: Contemporaneous (2022-2026) Strictly Disjoint Indication-Stratified FAERS
# =============================================================================

DRUG_MATCH_TOKENS = {
    "CANAKINUMAB": ("CANAKINUMAB", "ILARIS"),
    "ANAKINRA": ("ANAKINRA", "KINERET"),
    "RILONACEPT": ("RILONACEPT", "ARCALYST"),
    "COLCHICINE": ("COLCHICINE", "COLCRYS", "MITIGARE", "LODOCO", "GLOPERBA"),
}


def build_index_drug_expr(drug_key: str) -> str:
    """Harmonized OpenFDA index-drug query matching BOTH openfda.generic_name AND medicinalproduct aliases."""
    dk = drug_key.upper().strip()
    tokens = DRUG_MATCH_TOKENS[dk]
    terms = [f'patient.drug.openfda.generic_name:"{dk}"']
    for tk in tokens:
        terms.append(f'patient.drug.medicinalproduct:"{tk}"')
    return "(" + " OR ".join(terms) + ")"


DRUG_QUERIES = {dk: build_index_drug_expr(dk) for dk in DRUG_MATCH_TOKENS}

# Cache schema version — bumped whenever query builders or record projectors change
CACHE_SCHEMA_VERSION = "v3_aligned_ageunit"


def build_query_cache_path(prefix: str, query_str: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Deterministic query-hashed cache filename preventing stale cache reuse across query changes."""
    digest = hashlib.sha256(f"{CACHE_SCHEMA_VERSION}|{query_str}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{prefix}_{CACHE_SCHEMA_VERSION}_{digest}.json"

# Exact harmonized MedDRA drugindication terms (case-insensitive exact match after normalization)
STILLS_INDICATIONS = {
    "STILL'S DISEASE",
    "STILL^S DISEASE",
    "ADULT ONSET STILL'S DISEASE",
    "ADULT ONSET STILL^S DISEASE",
    "ADULT-ONSET STILL'S DISEASE",
    "JUVENILE IDIOPATHIC ARTHRITIS",
    "SYSTEMIC JUVENILE IDIOPATHIC ARTHRITIS",
    "JUVENILE ARTHRITIS",
}

PERIODIC_FEVER_INDICATIONS = {
    "CRYOPYRIN ASSOCIATED PERIODIC SYNDROME",
    "CRYOPYRIN-ASSOCIATED PERIODIC SYNDROME",
    "MUCKLE-WELLS SYNDROME",
    "FAMILIAL COLD AUTOINFLAMMATORY SYNDROME",
    "NEONATAL ONSET MULTISYSTEM INFLAMMATORY DISEASE",
    "CHRONIC INFANTILE NEUROLOGICAL CUTANEOUS AND ARTICULAR SYNDROME",
    "FAMILIAL MEDITERRANEAN FEVER",
    "TUMOUR NECROSIS FACTOR RECEPTOR-ASSOCIATED PERIODIC SYNDROME",
    "HYPER-IGD SYNDROME",
    "HYPER IGD SYNDROME",
    "MEVALONATE KINASE DEFICIENCY",
    "PERIODIC FEVER",
    "AUTOINFLAMMATORY DISEASE",
}

FMF_ONLY_INDICATIONS = {
    "FAMILIAL MEDITERRANEAN FEVER",
}

CAPS_ONLY_INDICATIONS = {
    "CRYOPYRIN ASSOCIATED PERIODIC SYNDROME",
    "CRYOPYRIN-ASSOCIATED PERIODIC SYNDROME",
    "MUCKLE-WELLS SYNDROME",
    "FAMILIAL COLD AUTOINFLAMMATORY SYNDROME",
    "NEONATAL ONSET MULTISYSTEM INFLAMMATORY DISEASE",
    "CHRONIC INFANTILE NEUROLOGICAL CUTANEOUS AND ARTICULAR SYNDROME",
}

ICU_HYPERINFLAM_EXCLUSIONS = {
    "HAEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS",
    "MACROPHAGE ACTIVATION SYNDROME",
    "CYTOKINE RELEASE SYNDROME",
    "IMMUNE EFFECTOR CELL-ASSOCIATED NEUROTOXICITY SYNDROME",
    "COVID-19",
    "COVID-19 PNEUMONIA",
    "MULTISYSTEM INFLAMMATORY SYNDROME IN CHILDREN",
    "CYTOKINE STORM",
}

PERICARDITIS_INDICATIONS = {
    "PERICARDITIS",
    "RECURRENT PERICARDITIS",
    "PERICARDITIS CONSTRICTIVE",
    "PERICARDITIS INFECTIVE",
    "PERICARDIAL DISEASE",
    "PERICARDIAL EFFUSION",
    "POSTPERICARDIOTOMY SYNDROME",
    "ACUTE PERICARDITIS",
    "IDIOPATHIC PERICARDITIS",
    "AUTOIMMUNE PERICARDITIS",
    "PLEUROPERICARDITIS",
    "MYOPERICARDITIS",
}

GOUT_INDICATIONS = {
    "GOUT",
    "GOUTY ARTHRITIS",
    "GOUTY TOPHUS",
    "ACUTE GOUT",
    "CHRONIC GOUT",
    "PSEUDOGOUT",
}

# Strictly separated Pure MedDRA PTs vs Composite Clusters
SERIOUS_INFECTION_PTS = {
    "SEPSIS",
    "SEPTIC SHOCK",
    "PNEUMONIA",
    "BACTERIAL PNEUMONIA",
    "PNEUMONIA BACTERIAL",
    "BACTERAEMIA",
    "CELLULITIS",
    "STAPHYLOCOCCAL INFECTION",
    "STAPHYLOCOCCAL SEPSIS",
    "STAPHYLOCOCCAL BACTERAEMIA",
    "URINARY TRACT INFECTION",
    "UROSEPSIS",
    "PYELONEPHRITIS",
    "OSTEOMYELITIS",
    "ARTHRITIS BACTERIAL",
    "MENINGITIS",
    "ENDOCARDITIS",
    "ABSCESS",
    "DIVERTICULITIS",
    "APPENDICITIS",
    "TUBERCULOSIS",
    "PULMONARY TUBERCULOSIS",
    "HERPES ZOSTER",
    "CANDIDA INFECTION",
    "ASPERGILLOSIS",
    "PNEUMOCYSTIS JIROVECII PNEUMONIA",
    "CYTOMEGALOVIRUS INFECTION",
    "INFECTION",
    "LOWER RESPIRATORY TRACT INFECTION",
    "GASTROENTERITIS",
    "COVID-19 PNEUMONIA",
    "FUNGAL INFECTION",
    "OPPORTUNISTIC INFECTION",
    "NECROTISING FASCIITIS",
    "NEUTROPENIC SEPSIS",
}

CYTOPENIA_PTS = {
    "PANCYTOPENIA",
    "NEUTROPENIA",
    "AGRANULOCYTOSIS",
    "FEBRILE NEUTROPENIA",
    "LEUKOPENIA",
    "THROMBOCYTOPENIA",
    "ANAEMIA",
    "APLASTIC ANAEMIA",
    "BONE MARROW FAILURE",
    "MYELOSUPPRESSION",
    "LYMPHOPENIA",
    "CYTOPENIA",
    "WHITE BLOOD CELL COUNT DECREASED",
    "NEUTROPHIL COUNT DECREASED",
    "PLATELET COUNT DECREASED",
}

MAS_HLH_PTS = {
    "HAEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS",
    "MACROPHAGE ACTIVATION SYNDROME",
}

RHABDO_MYOPATHY_PTS = {
    "RHABDOMYOLYSIS",
    "MYOPATHY",
    "TOXIC MYOPATHY",
    "NEUROMYOPATHY",
    "MYOSITIS",
    "BLOOD CREATINE PHOSPHOKINASE INCREASED",
    "MYALGIA",
    "MUSCULAR WEAKNESS",
    "POLYNEUROPATHY",
    "PERIPHERAL NEUROPATHY",
    "NEUROPATHY PERIPHERAL",
}

GI_TOXICITY_PTS = {
    "DIARRHOEA",
    "NAUSEA",
    "VOMITING",
    "ABDOMINAL PAIN",
    "ABDOMINAL PAIN UPPER",
    "GASTROINTESTINAL HAEMORRHAGE",
    "GASTROINTESTINAL TOXICITY",
    "COLITIS",
    "HAEMATEMESIS",
}

INJ_HYPERSENS_PTS = {
    "INJECTION SITE REACTION",
    "INJECTION SITE ERYTHEMA",
    "INJECTION SITE PAIN",
    "INJECTION SITE SWELLING",
    "INJECTION SITE PRURITUS",
    "INJECTION SITE RASH",
    "INJECTION SITE BRUISING",
    "INJECTION SITE INDURATION",
    "INJECTION SITE URTICARIA",
    "HYPERSENSITIVITY",
    "ANAPHYLACTIC REACTION",
    "DRUG HYPERSENSITIVITY",
    "DRUG REACTION WITH EOSINOPHILIA AND SYSTEMIC SYMPTOMS",
    "ANGIOEDEMA",
    "URTICARIA",
}

ENDPOINTS: list[tuple[str, str, Any]] = [
    ("Serious infection (serious=1 + cluster)", "composite_cluster_serious", ("serious_cluster", SERIOUS_INFECTION_PTS)),
    ("All-cause fatal outcome (seriousnessdeath=1)", "regulatory_outcome_flag", ("death_flag", set())),
    ("Cytopenia / Pancytopenia cluster", "composite_cluster", ("pt_set", CYTOPENIA_PTS)),
    ("Neutropenia (PT)", "pure_meddra_pt", ("pt_set", {"NEUTROPENIA"})),
    ("Pancytopenia (PT)", "pure_meddra_pt", ("pt_set", {"PANCYTOPENIA"})),
    ("MAS / HLH cluster", "composite_cluster", ("pt_set", MAS_HLH_PTS)),
    ("Rhabdomyolysis / Myopathy / CPK cluster", "composite_cluster", ("pt_set", RHABDO_MYOPATHY_PTS)),
    ("Rhabdomyolysis (PT)", "pure_meddra_pt", ("pt_set", {"RHABDOMYOLYSIS"})),
    ("Diarrhoea (PT)", "pure_meddra_pt", ("pt_set", {"DIARRHOEA"})),
    ("GI toxicity cluster", "composite_cluster", ("pt_set", GI_TOXICITY_PTS)),
    ("Injection site / Hypersensitivity cluster", "composite_cluster", ("pt_set", INJ_HYPERSENS_PTS)),
]


def _slim_record(r: dict[str, Any]) -> dict[str, Any]:
    pat = r.get("patient") or {}
    drugs_slim = []
    for d in (pat.get("drug") or []):
        of = d.get("openfda") or {}
        drugs_slim.append(
            {
                "medicinalproduct": d.get("medicinalproduct", ""),
                "drugcharacterization": str(d.get("drugcharacterization", "")),
                "drugindication": d.get("drugindication", ""),
                "drugdosageform": d.get("drugdosageform", ""),
                "drugadministrationroute": d.get("drugadministrationroute", ""),
                "drugstartdate": d.get("drugstartdate", ""),
                "drugenddate": d.get("drugenddate", ""),
                "openfda": {"generic_name": of.get("generic_name") or []},
            }
        )
    rx_slim = [{"reactionmeddrapt": rx.get("reactionmeddrapt", "")} for rx in (pat.get("reaction") or [])]
    return {
        "safetyreportid": str(r.get("safetyreportid", "")),
        "receivedate": str(r.get("receivedate", "")),
        "serious": str(r.get("serious", "")),
        "seriousnessdeath": str(r.get("seriousnessdeath", "")),
        "seriousnesshospitalization": str(r.get("seriousnesshospitalization", "")),
        "occurcountry": str(r.get("occurcountry", "")),
        "primarysourcecountry": str(r.get("primarysourcecountry", "")),
        "patient": {
            "patientonsetage": str(pat.get("patientonsetage", "")),
            "patientonsetageunit": str(pat.get("patientonsetageunit", "")),
            "patientsex": str(pat.get("patientsex", "")),
            "reaction": rx_slim,
            "drug": drugs_slim,
        },
    }


_project_lean_faers_record = _slim_record


def _norm_ind(s: Any) -> str:
    return " ".join(str(s or "").upper().replace("\u2019", "'").split())


def _drug_entry_matches(d: dict[str, Any], drug_key: str) -> bool:
    tokens = DRUG_MATCH_TOKENS[drug_key]
    glist = [str(g).upper() for g in ((d.get("openfda") or {}).get("generic_name") or [])]
    mp = str(d.get("medicinalproduct", "")).upper()
    for tk in tokens:
        if any(tk in g for g in glist) or (tk in mp):
            return True
    return False


def _record_matches_drug(rec: dict[str, Any], drug_key: str) -> bool:
    return any(_drug_entry_matches(d, drug_key) for d in ((rec.get("patient") or {}).get("drug") or []))


def _record_matches_indication(rec: dict[str, Any], drug_key: str, ind_set: set[str], tier: str) -> bool:
    drugs = (rec.get("patient") or {}).get("drug") or []
    if tier == "report_level_indication":
        return any(_norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_indication":
        return any(_drug_entry_matches(d, drug_key) and _norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_suspect_char1":
        return any(
            _drug_entry_matches(d, drug_key)
            and str(d.get("drugcharacterization", "")).strip() == "1"
            and _norm_ind(d.get("drugindication")) in ind_set
            for d in drugs
        )
    raise ValueError(f"Unknown tier: {tier}")


def _record_has_any_indication(rec: dict[str, Any], ind_set: set[str]) -> bool:
    return any(_norm_ind(d.get("drugindication")) in ind_set for d in ((rec.get("patient") or {}).get("drug") or []))


def _record_matches_endpoint(rec: dict[str, Any], mode: str, pt_set: set[str]) -> bool:
    if mode == "death_flag":
        return str(rec.get("seriousnessdeath", "")).strip() == "1"
    pts = {
        str(rx.get("reactionmeddrapt", "")).upper().strip()
        for rx in ((rec.get("patient") or {}).get("reaction") or [])
        if rx.get("reactionmeddrapt")
    }
    if mode == "pt_set":
        return bool(pts & pt_set)
    if mode == "serious_cluster":
        return str(rec.get("serious", "")).strip() == "1" and bool(pts & pt_set)
    raise ValueError(f"Unknown endpoint mode: {mode}")


def _parse_faers_date(s: str) -> dt.date | None:
    s = str(s or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    return None


def _compute_start_to_stop_or_receipt_days(records: list[dict[str, Any]], drug_key: str) -> dict[str, Any]:
    """Compute median start-to-stop/receipt duration (days) — explicitly NEVER labeled 'time-to-onset'."""
    durs: list[int] = []
    for r in records:
        recv = _parse_faers_date(r.get("receivedate", ""))
        best: int | None = None
        for d in ((r.get("patient") or {}).get("drug") or []):
            if not _drug_entry_matches(d, drug_key):
                continue
            sd = _parse_faers_date(d.get("drugstartdate", ""))
            if sd is None:
                continue
            ed = _parse_faers_date(d.get("drugenddate", "")) or recv
            if ed is None:
                continue
            delta = (ed - sd).days
            if 0 <= delta <= 3650:
                best = delta if best is None else min(best, delta)
        if best is not None:
            durs.append(best)
    if not durs:
        return {"n_with_dates": 0, "n_total": len(records), "median_days": float("nan"), "iqr_low": float("nan"), "iqr_high": float("nan")}
    arr = np.array(durs, dtype=float)
    return {
        "n_with_dates": len(durs),
        "n_total": len(records),
        "median_days": round(float(np.median(arr)), 1),
        "iqr_low": round(float(np.percentile(arr, 25)), 1),
        "iqr_high": round(float(np.percentile(arr, 75)), 1),
    }


def _run_pairwise_endpoints(
    comparison_id: str,
    stratum: str,
    drug_a: str,
    drug_b: str,
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    tier: str,
) -> list[dict[str, Any]]:
    # Strictly verify ZERO shared safetyreportids!
    sids_a = {r["safetyreportid"] for r in recs_a}
    sids_b = {r["safetyreportid"] for r in recs_b}
    overlap = sids_a & sids_b
    if overlap:
        raise RuntimeError(f"Non-disjoint cohort detected in {comparison_id} ({tier}): {len(overlap)} shared IDs!")

    out: list[dict[str, Any]] = []
    na, nb = len(recs_a), len(recs_b)
    for ep_name, ep_type, (mode, pts) in ENDPOINTS:
        a_ev = sum(1 for r in recs_a if _record_matches_endpoint(r, mode, pts))
        c_ev = sum(1 for r in recs_b if _record_matches_endpoint(r, mode, pts))
        res = safe_fisher_2x2(a_ev, na - a_ev, c_ev, nb - c_ev)
        out.append(
            {
                "comparison_id": comparison_id,
                "stratum": stratum,
                "window": f"{WINDOW_START}-{WINDOW_END}",
                "drug_a": drug_a,
                "drug_b": drug_b,
                "endpoint": ep_name,
                "endpoint_type": ep_type,
                "attribution_tier": tier,
                "shared_safetyreportids": 0,
                "n_a_events": a_ev,
                "n_a_total": na,
                "pct_a": round(100.0 * res["p1"], 3) if math.isfinite(res["p1"]) else float("nan"),
                "n_b_events": c_ev,
                "n_b_total": nb,
                "pct_b": round(100.0 * res["p2"], 3) if math.isfinite(res["p2"]) else float("nan"),
                "proportion_ratio": round(res["proportion_ratio"], 4) if math.isfinite(res["proportion_ratio"]) else res["proportion_ratio"],
                "or_raw": round(res["or_raw"], 4) if math.isfinite(res["or_raw"]) else res["or_raw"],
                "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                "or_method": res["or_method"],
                "fisher_p": res["fisher_p"],
            }
        )
    return out


EXACT_STILLS_PERIODIC_TERMS = [
    # Still's disease is stored in OpenFDA as "Still^s disease" (Lucene rejects '^' in .exact),
    # so Still's terms are retrieved via tokenized patient.drug.drugindication:"Still" alongside exact Title-Case terms below.
    "Juvenile idiopathic arthritis",
    "Systemic juvenile idiopathic arthritis",
    "Juvenile arthritis",
    "Cryopyrin associated periodic syndrome",
    "Cryopyrin-associated periodic syndrome",
    "Muckle-Wells syndrome",
    "Familial cold autoinflammatory syndrome",
    "Neonatal onset multisystem inflammatory disease",
    "Chronic infantile neurological cutaneous and articular syndrome",
    "Familial mediterranean fever",
    "Familial Mediterranean fever",
    "Tumour necrosis factor receptor-associated periodic syndrome",
    "Hyper IgD syndrome",
    "Hyper-IgD syndrome",
    "Mevalonate kinase deficiency",
    "Periodic fever",
    "Autoinflammatory disease",
]

EXACT_PERICARDITIS_TERMS = [
    "Pericarditis",
    "Recurrent pericarditis",
    "Pericarditis constrictive",
    "Pericarditis infective",
    "Pericardial disease",
    "Pericardial effusion",
    "Postpericardiotomy syndrome",
    "Acute pericarditis",
    "Idiopathic pericarditis",
    "Autoimmune pericarditis",
    "Pleuropericarditis",
    "Myopericarditis",
]

EXACT_GOUT_TERMS = [
    "Gout",
    "Gouty arthritis",
    "Gouty tophus",
    "Acute gout",
    "Chronic gout",
    "Pseudogout",
]

EXACT_FMF_TERMS = [
    "Familial mediterranean fever",
    "Familial Mediterranean fever",
]


def _ind_exact_query(exact_terms: list[str], extra_clauses: list[str] | None = None) -> str:
    parts = [f'patient.drug.drugindication.exact:"{t}"' for t in exact_terms]
    if extra_clauses:
        parts.extend(extra_clauses)
    return "(" + " OR ".join(parts) + ")"


def _endpoint_query_clause(mode: str, pt_set: set[str]) -> str:
    if mode == "death_flag":
        return "seriousnessdeath:1"
    pt_q = "(" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(pt_set)) + ")"
    if mode == "serious_cluster":
        return f"serious:1 AND {pt_q}"
    if mode == "pt_set":
        return pt_q
    raise ValueError(f"Unknown endpoint mode: {mode}")


def _fetch_filtered_drug_records(drug_key: str, cache_tag: str, extra_clause: str | None = None) -> list[dict[str, Any]]:
    q = f"({DRUG_QUERIES[drug_key]}) AND {WINDOW_QUERY}"
    if extra_clause:
        q = f"({DRUG_QUERIES[drug_key]}) AND {extra_clause} AND {WINDOW_QUERY}"
    url = _openfda_event_url(q)
    cfile = build_query_cache_path(f"recs_2022_2026_{drug_key.lower()}_{cache_tag}", q)
    return fetch_all_records(url, cache_file=cfile, page_size=100, max_records=25000, record_projector=_slim_record)


def run_indication_stratified_faers() -> tuple[
    dict[str, int],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    # 1. Verify OpenFDA RILONACEPT generic_name gap explicitly!
    rilo_generic_only_n = _openfda_count(f'patient.drug.openfda.generic_name:"RILONACEPT" AND {WINDOW_QUERY}')

    # 2. Fetch exact total contemporaneous 2022-2026 counts for all 4 drugs via harmonized queries
    drug_totals: dict[str, int] = {}
    for dkey, dq in DRUG_QUERIES.items():
        drug_totals[dkey] = _openfda_count(f"({dq}) AND {WINDOW_QUERY}")
        print(f"      Contemporaneous 2022-2026 total FAERS reports for {dkey}: {drug_totals[dkey]:,}")

    # 3. Download 100% of individual records using exact-indication queries matching 100% of accepted terms!
    stills_aid_q = _ind_exact_query(EXACT_STILLS_PERIODIC_TERMS, extra_clauses=['patient.drug.drugindication:"Still"'])
    peric_q = _ind_exact_query(EXACT_PERICARDITIS_TERMS)
    gout_q = _ind_exact_query(EXACT_GOUT_TERMS)
    fmf_q = _ind_exact_query(EXACT_FMF_TERMS)

    pool_map: dict[tuple[str, str], list[dict[str, Any]]] = {
        ("CANAKINUMAB", "stills_aid"): _fetch_filtered_drug_records("CANAKINUMAB", "stills_aid", stills_aid_q),
        ("ANAKINRA", "stills_aid"): _fetch_filtered_drug_records("ANAKINRA", "stills_aid", stills_aid_q),
        ("RILONACEPT", "all"): _fetch_filtered_drug_records("RILONACEPT", "all", None),
        ("ANAKINRA", "pericarditis"): _fetch_filtered_drug_records("ANAKINRA", "pericarditis", peric_q),
        ("COLCHICINE", "pericarditis"): _fetch_filtered_drug_records("COLCHICINE", "pericarditis", peric_q),
        ("ANAKINRA", "gout"): _fetch_filtered_drug_records("ANAKINRA", "gout", gout_q),
        ("CANAKINUMAB", "gout"): _fetch_filtered_drug_records("CANAKINUMAB", "gout", gout_q),
        ("COLCHICINE", "gout"): _fetch_filtered_drug_records("COLCHICINE", "gout", gout_q),
        ("COLCHICINE", "fmf"): _fetch_filtered_drug_records("COLCHICINE", "fmf", fmf_q),
    }

    max_recv = ""
    for (dk, tag), recs in pool_map.items():
        print(f"      Downloaded {len(recs):,} individual records for {dk} [{tag}]")
        for r in recs:
            rd = str(r.get("receivedate", ""))
            if len(rd) == 8 and rd > max_recv:
                max_recv = rd

    def _disjoint_pair(
        d_a: str,
        pool_a_tag: str,
        d_b: str,
        pool_b_tag: str,
        ind_set: set[str],
        tier: str,
        exclude_icu: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        raw_a = [r for r in pool_map[(d_a, pool_a_tag)] if _record_matches_indication(r, d_a, ind_set, tier)]
        raw_b = [r for r in pool_map[(d_b, pool_b_tag)] if _record_matches_indication(r, d_b, ind_set, tier)]
        if exclude_icu:
            raw_a = [r for r in raw_a if not _record_has_any_indication(r, ICU_HYPERINFLAM_EXCLUSIONS)]
            raw_b = [r for r in raw_b if not _record_has_any_indication(r, ICU_HYPERINFLAM_EXCLUSIONS)]
        sids_a = {r["safetyreportid"] for r in raw_a}
        sids_b = {r["safetyreportid"] for r in raw_b}
        shared = sids_a & sids_b
        clean_a = [r for r in raw_a if r["safetyreportid"] not in shared and not _record_matches_drug(r, d_b)]
        clean_b = [r for r in raw_b if r["safetyreportid"] not in shared and not _record_matches_drug(r, d_a)]
        n_coexposed_excluded = (len(raw_a) - len(clean_a)) + (len(raw_b) - len(clean_b))
        return clean_a, clean_b, n_coexposed_excluded

    stratum_rows: list[dict[str, Any]] = []
    primary_ep_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    channeling_rows: list[dict[str, Any]] = []
    duration_rows: list[dict[str, Any]] = []

    primary_specs = [
        ("STILLS_AID__CANA_vs_ANAK", "Autoinflammatory: Still's / sJIA & Periodic Fever", "CANAKINUMAB", "stills_aid", "ANAKINRA", "stills_aid", STILLS_INDICATIONS | PERIODIC_FEVER_INDICATIONS, False),
        ("PERICARDITIS__RILO_vs_COLCH", "Pericarditis (Rilonacept vs Colchicine)", "RILONACEPT", "all", "COLCHICINE", "pericarditis", PERICARDITIS_INDICATIONS, False),
        ("PERICARDITIS__RILO_vs_ANAK", "Pericarditis (Rilonacept vs Anakinra)", "RILONACEPT", "all", "ANAKINRA", "pericarditis", PERICARDITIS_INDICATIONS, False),
        ("PERICARDITIS__ANAK_vs_COLCH", "Pericarditis (Anakinra vs Colchicine)", "ANAKINRA", "pericarditis", "COLCHICINE", "pericarditis", PERICARDITIS_INDICATIONS, False),
        ("GOUT__ANAK_vs_COLCH", "Gout (Anakinra vs Colchicine)", "ANAKINRA", "gout", "COLCHICINE", "gout", GOUT_INDICATIONS, False),
    ]

    for cid, slbl, da, ta, db, tb, iset, ex_icu in primary_specs:
        for tier in ("report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"):
            ra, rb, n_coex = _disjoint_pair(da, ta, db, tb, iset, tier, exclude_icu=ex_icu)
            stratum_rows.append(
                {
                    "comparison_id": cid,
                    "stratum": slbl,
                    "attribution_tier": tier,
                    "drug_a": da,
                    "n_a_disjoint": len(ra),
                    "drug_b": db,
                    "n_b_disjoint": len(rb),
                    "n_coexposed_excluded": n_coex,
                    "shared_safetyreportids": 0,
                }
            )
            ep_out = _run_pairwise_endpoints(cid, slbl, da, db, ra, rb, tier)
            sens_rows.extend(ep_out)
            if tier == "drug_entry_indication":
                primary_ep_rows.extend(ep_out)
                for d_cur, r_cur in ((da, ra), (db, rb)):
                    for ep_lbl, mode, pts in [
                        ("All stratum reports", "all", set()),
                        ("Serious infection (serious=1 + cluster)", "serious_cluster", SERIOUS_INFECTION_PTS),
                        ("All-cause fatal outcome", "death_flag", set()),
                        ("Rhabdomyolysis / Myopathy / CPK cluster", "pt_set", RHABDO_MYOPATHY_PTS),
                    ]:
                        sub_r = r_cur if mode == "all" else [r for r in r_cur if _record_matches_endpoint(r, mode, pts)]
                        ds = _compute_start_to_stop_or_receipt_days(sub_r, d_cur)
                        duration_rows.append(
                            {
                                "comparison_id": cid,
                                "drug": d_cur,
                                "subset": ep_lbl,
                                "duration_metric": "median start-to-stop/receipt duration (days; NOT time-to-onset)",
                                **ds,
                            }
                        )

    # Pooled IL-1 biologics (ANAKINRA + CANAKINUMAB) vs COLCHICINE in Gout across ALL 3 attribution tiers!
    for tier in ("report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"):
        raw_g_anak = [r for r in pool_map[("ANAKINRA", "gout")] if _record_matches_indication(r, "ANAKINRA", GOUT_INDICATIONS, tier)]
        raw_g_cana = [r for r in pool_map[("CANAKINUMAB", "gout")] if _record_matches_indication(r, "CANAKINUMAB", GOUT_INDICATIONS, tier)]
        raw_g_colch = [r for r in pool_map[("COLCHICINE", "gout")] if _record_matches_indication(r, "COLCHICINE", GOUT_INDICATIONS, tier)]

        seen_raw_il1: dict[str, dict[str, Any]] = {}
        for r in raw_g_anak + raw_g_cana:
            seen_raw_il1[r["safetyreportid"]] = r
        seen_il1: dict[str, dict[str, Any]] = {
            sid: r for sid, r in seen_raw_il1.items() if not _record_matches_drug(r, "COLCHICINE")
        }
        gout_il1 = list(seen_il1.values())
        gout_colch = [
            r for r in raw_g_colch
            if not _record_matches_drug(r, "ANAKINRA")
            and not _record_matches_drug(r, "CANAKINUMAB")
            and r["safetyreportid"] not in seen_il1
        ]
        n_coex_gout = (len(seen_raw_il1) - len(gout_il1)) + (len(raw_g_colch) - len(gout_colch))
        stratum_rows.append(
            {
                "comparison_id": "GOUT__IL1BIOLOGICS_vs_COLCH",
                "stratum": "Gout (Pooled IL-1 Biologics [Anakinra+Canakinumab] vs Colchicine)",
                "attribution_tier": tier,
                "drug_a": "IL1_BIOLOGICS",
                "n_a_disjoint": len(gout_il1),
                "drug_b": "COLCHICINE",
                "n_b_disjoint": len(gout_colch),
                "n_coexposed_excluded": n_coex_gout,
                "shared_safetyreportids": 0,
            }
        )
        ep_gout = _run_pairwise_endpoints(
            "GOUT__IL1BIOLOGICS_vs_COLCH",
            "Gout (Pooled IL-1 Biologics vs Colchicine)",
            "IL1_BIOLOGICS",
            "COLCHICINE",
            gout_il1,
            gout_colch,
            tier,
        )
        sens_rows.extend(ep_gout)
        if tier == "drug_entry_indication":
            primary_ep_rows.extend(ep_gout)

    # Indication-channeling sub-stratification audit:
    # (1) Unstratified disjoint CANAKINUMAB vs ANAKINRA (exact OpenFDA counts via AND NOT)
    q_cana_only = f'({DRUG_QUERIES["CANAKINUMAB"]}) AND NOT ({DRUG_QUERIES["ANAKINRA"]}) AND {WINDOW_QUERY}'
    q_anak_only = f'({DRUG_QUERIES["ANAKINRA"]}) AND NOT ({DRUG_QUERIES["CANAKINUMAB"]}) AND {WINDOW_QUERY}'
    n_cana_unstrat = _openfda_count(q_cana_only)
    n_anak_unstrat = _openfda_count(q_anak_only)
    for ep_name, ep_type, (mode, pts) in ENDPOINTS:
        ep_q = _endpoint_query_clause(mode, pts)
        a_ev = _openfda_count(f"({q_cana_only}) AND ({ep_q})")
        c_ev = _openfda_count(f"({q_anak_only}) AND ({ep_q})")
        res = safe_fisher_2x2(a_ev, n_cana_unstrat - a_ev, c_ev, n_anak_unstrat - c_ev)
        channeling_rows.append(
            {
                "comparison_id": "UNSTRATIFIED_ALL__CANA_vs_ANAK",
                "stratum": "Unstratified All Indications (Includes ICU HLH/CRS/COVID-19)",
                "sub_stratum": "Unstratified All Indications (Includes ICU HLH/CRS/COVID-19)",
                "window": f"{WINDOW_START}-{WINDOW_END}",
                "drug_a": "CANAKINUMAB",
                "drug_b": "ANAKINRA",
                "endpoint": ep_name,
                "endpoint_type": ep_type,
                "attribution_tier": "unstratified_disjoint",
                "shared_safetyreportids": 0,
                "n_a_events": a_ev,
                "n_a_total": n_cana_unstrat,
                "pct_a": round(100.0 * res["p1"], 3),
                "n_b_events": c_ev,
                "n_b_total": n_anak_unstrat,
                "pct_b": round(100.0 * res["p2"], 3),
                "proportion_ratio": round(res["proportion_ratio"], 4) if math.isfinite(res["proportion_ratio"]) else res["proportion_ratio"],
                "or_raw": round(res["or_raw"], 4) if math.isfinite(res["or_raw"]) else res["or_raw"],
                "or_reported": round(res["or_reported"], 4) if math.isfinite(res["or_reported"]) else res["or_reported"],
                "ci95_low": round(res["ci95_low"], 4) if math.isfinite(res["ci95_low"]) else res["ci95_low"],
                "ci95_high": round(res["ci95_high"], 4) if math.isfinite(res["ci95_high"]) else res["ci95_high"],
                "or_method": res["or_method"],
                "fisher_p": res["fisher_p"],
            }
        )

    # (2) Pure Still's (no ICU), Pure CAPS/FMF/Periodic Fever, and Pure FMF (Canakinumab vs Colchicine)
    channeling_specs = [
        ("PURE_STILLS_NO_ICU__CANA_vs_ANAK", "Pure Still's / sJIA (Excluding HLH/MAS/CRS/COVID-19 Indications)", "CANAKINUMAB", "stills_aid", "ANAKINRA", "stills_aid", STILLS_INDICATIONS, True),
        ("PURE_CAPS_FMF__CANA_vs_ANAK", "Pure Monogenic CAPS / FMF / Periodic Fever", "CANAKINUMAB", "stills_aid", "ANAKINRA", "stills_aid", PERIODIC_FEVER_INDICATIONS, True),
        ("PURE_FMF__CANA_vs_COLCH", "Pure Familial Mediterranean Fever (Canakinumab vs Colchicine)", "CANAKINUMAB", "stills_aid", "COLCHICINE", "fmf", FMF_ONLY_INDICATIONS, False),
    ]
    for cid, slbl, da, ta, db, tb, iset, ex_icu in channeling_specs:
        for tier in ("drug_entry_indication", "drug_entry_suspect_char1"):
            ra, rb, _ = _disjoint_pair(da, ta, db, tb, iset, tier, exclude_icu=ex_icu)
            rows_c = _run_pairwise_endpoints(cid, slbl, da, db, ra, rb, tier)
            for rr in rows_c:
                rr["sub_stratum"] = slbl
            channeling_rows.extend(rows_c)

    df_stratum = pd.DataFrame(stratum_rows)
    df_ep = pd.DataFrame(primary_ep_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_chan = pd.DataFrame(channeling_rows)
    df_dur = pd.DataFrame(duration_rows)

    for df_target, grp_cols in [
        (df_ep, ["comparison_id"]),
        (df_sens, ["comparison_id", "attribution_tier"]),
        (df_chan, ["comparison_id", "attribution_tier"]),
    ]:
        df_target["q_bh_within"] = np.nan
        for _, grp in df_target.groupby(grp_cols):
            valid = grp["fisher_p"].notna()
            if valid.any():
                _, qv, _, _ = multipletests(grp.loc[valid, "fisher_p"].to_numpy(float), method="fdr_bh")
                df_target.loc[grp.index[valid], "q_bh_within"] = qv
        valid_all = df_target["fisher_p"].notna()
        df_target["q_bh_global"] = np.nan
        if valid_all.any():
            _, qg, _, _ = multipletests(df_target.loc[valid_all, "fisher_p"].to_numpy(float), method="fdr_bh")
            df_target.loc[df_target.index[valid_all], "q_bh_global"] = qg

    df_stratum.to_csv(RESULTS_DIR / "faers_stratum_summary.csv", index=False)
    df_ep.to_csv(RESULTS_DIR / "faers_head_to_head_endpoints.csv", index=False)
    df_sens.to_csv(RESULTS_DIR / "faers_sensitivity_audit.csv", index=False)
    df_chan.to_csv(RESULTS_DIR / "faers_indication_channeling_audit.csv", index=False)
    df_dur.to_csv(RESULTS_DIR / "faers_duration_summary.csv", index=False)

    # Exact ICU channeling counts & non-double-counted UNION via OpenFDA limit=1
    icu_counts = {}
    hlh_q = '(patient.drug.drugindication.exact:"Haemophagocytic lymphohistiocytosis" OR patient.drug.drugindication.exact:"Macrophage activation syndrome")'
    crs_q = '(patient.drug.drugindication.exact:"Cytokine release syndrome" OR patient.drug.drugindication.exact:"Immune effector cell-associated neurotoxicity syndrome" OR patient.drug.drugindication.exact:"COVID-19" OR patient.drug.drugindication.exact:"COVID-19 pneumonia" OR patient.drug.drugindication.exact:"Cytokine storm")'
    icu_union_q = f"({hlh_q} OR {crs_q})"
    for dk, dq in DRUG_QUERIES.items():
        n_hlh = _openfda_count(f"({dq}) AND {hlh_q} AND {WINDOW_QUERY}")
        n_crs = _openfda_count(f"({dq}) AND {crs_q} AND {WINDOW_QUERY}")
        n_union = _openfda_count(f"({dq}) AND {icu_union_q} AND {WINDOW_QUERY}")
        icu_counts[dk] = {
            "total_2022_2026": drug_totals[dk],
            "n_hlh_mas_indication": n_hlh,
            "n_crs_icans_covid_indication": n_crs,
            "n_icu_overlap_both": n_hlh + n_crs - n_union,
            "n_icu_union_indication": n_union,
            "pct_icu_union": round(100.0 * n_union / drug_totals[dk], 2) if drug_totals[dk] else 0.0,
        }

    meta_extra = {
        "openfda_last_updated": _fetch_openfda_meta_last_updated(),
        "observed_latest_receivedate": f"{max_recv[:4]}-{max_recv[4:6]}-{max_recv[6:8]}" if len(max_recv) == 8 else max_recv,
        "rilonacept_openfda_generic_name_only_count": rilo_generic_only_n,
        "rilonacept_harmonized_arcalyst_count": drug_totals["RILONACEPT"],
        "icu_channeling_indication_counts": icu_counts,
    }
    return drug_totals, df_stratum, df_ep, df_sens, df_chan, df_dur, meta_extra


# =============================================================================
# Part 3: Label-Anchored Exact Two-Sided Fisher DDI Forensics
#         (Query-Aligned Systemic Ketoconazole Filter + Union-Find Cluster Dedup)
# =============================================================================

TOPICAL_KEYWORDS = ("FOAM", "CREAM", "SHAMPOO", "GEL", "OINTMENT", "LOTION", "TOPICAL", "CUTANEOUS", "SPRAY", "WASH")
ORAL_KEYWORDS = ("TABLET", "CAPSULE", "ORAL", "PILL")


def build_ddi_codrug_expr(codrug_generics: list[str]) -> str:
    """Build OpenFDA search expression aligned 100% with _record_has_systemic_codrug().

    Matches BOTH openfda.generic_name AND patient.drug.medicinalproduct for EVERY listed co-drug
    (plus patient.drug.medicinalproduct:\"NIZORAL\" when KETOCONAZOLE is listed) so medicinal-product-only
    reports (e.g., foreign/unmapped statins, calcium-channel blockers, oral Nizoral) are captured at query time
    and then filtered identically by _record_has_systemic_codrug().
    """
    terms: list[str] = []
    for g in codrug_generics:
        gu = g.upper().strip()
        terms.append(f'patient.drug.openfda.generic_name:"{gu}"')
        terms.append(f'patient.drug.medicinalproduct:"{gu}"')
        if gu == "KETOCONAZOLE":
            terms.append('patient.drug.medicinalproduct:"NIZORAL"')
    return "(" + " OR ".join(terms) + ")"


def _record_has_systemic_codrug(rec: dict[str, Any], codrug_generics: list[str]) -> tuple[bool, bool]:
    """Return (has_valid_systemic_codrug, excluded_for_topical_ketoconazole_only).

    For KETOCONAZOLE, strictly excludes topical formulations (cream/shampoo/foam/gel/ointment/route 061/065)
    as well as unspecified-route ketoconazole/Nizoral (predominantly topical post-2013 FDA oral restriction),
    retaining KETOCONAZOLE (including oral Nizoral tablets) ONLY when explicit oral/tablet/capsule route/form
    is present without topical keywords. All other systemic co-drugs pass directly.
    """
    drugs = (rec.get("patient") or {}).get("drug") or []
    has_systemic = False
    saw_keto_non_oral = False
    target_set = [g.upper() for g in codrug_generics]
    for d in drugs:
        glist = [str(g).upper() for g in ((d.get("openfda") or {}).get("generic_name") or [])]
        mp = str(d.get("medicinalproduct", "")).upper()
        form = str(d.get("drugdosageform", "")).upper()
        route = str(d.get("drugadministrationroute", "")).strip()
        for tg in target_set:
            matched = any(tg in g for g in glist) or (tg in mp) or (tg == "KETOCONAZOLE" and "NIZORAL" in mp)
            if not matched:
                continue
            if tg == "KETOCONAZOLE":
                is_topical = (
                    any(k in form for k in TOPICAL_KEYWORDS)
                    or any(k in mp for k in TOPICAL_KEYWORDS)
                    or route in {"061", "065"}
                )
                is_explicit_oral = any(k in form for k in ORAL_KEYWORDS) or route == "048"
                if is_explicit_oral and not is_topical:
                    has_systemic = True
                else:
                    saw_keto_non_oral = True
            else:
                has_systemic = True
    return has_systemic, (not has_systemic and saw_keto_non_oral)


def _deduplicate_patient_clusters(
    records: list[dict[str, Any]],
    event_pts_set: set[str],
    event_mode: str = "pt_set",
) -> dict[str, Any]:
    """Exposed-arm-only heuristic union-find clustering sensitivity analysis for FAERS co-reports.

    Links two co-exposed reports into one heuristic cluster if:
      (a) Same non-empty (country, age, sex) WITH matching patientonsetageunit AND (Jaccard(pts_i, pts_j) >= 0.40 OR >= 5 shared reactions), OR
      (b) Same non-empty country AND Jaccard(pts_i, pts_j) >= 0.70 with >= 3 reactions.

    Note: This is a heuristic exposed-arm-only sensitivity analysis (unexposed denominator undeduplicated;
    Rule (b) permits transitive age/sex chaining across high-Jaccard reaction vectors and does NOT establish
    confirmed manufacturer/patient linkage).
    """
    n = len(records)
    if n == 0:
        return {"n_clusters": 0, "a_clusters": 0, "n_collapsed": 0, "max_cluster_size": 0, "top_cluster_country": ""}

    meta: list[tuple[str, str, str, str, set[str], bool]] = []
    for r in records:
        pat = r.get("patient") or {}
        country = str(r.get("occurcountry") or r.get("primarysourcecountry") or "").upper().strip()
        age = str(pat.get("patientonsetage", "")).strip()
        ageunit = str(pat.get("patientonsetageunit", "")).strip()
        sex = str(pat.get("patientsex", "")).strip()
        pts = {
            str(rx.get("reactionmeddrapt", "")).upper().strip()
            for rx in (pat.get("reaction") or [])
            if rx.get("reactionmeddrapt")
        }
        ev = _record_matches_endpoint(r, event_mode, event_pts_set)
        meta.append((country, age, ageunit, sex, pts, ev))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    # Bucket by country to avoid O(n^2) slowdown on >1,000-record clusters
    by_country: dict[str, list[int]] = {}
    for idx, (c, _, _, _, _, _) in enumerate(meta):
        if c:
            by_country.setdefault(c, []).append(idx)

    for idxs in by_country.values():
        m = len(idxs)
        for ii in range(m):
            i = idxs[ii]
            ci, ai, aui, si, pi, _ = meta[i]
            if not pi:
                continue
            for jj in range(ii + 1, m):
                j = idxs[jj]
                cj, aj, auj, sj, pj, _ = meta[j]
                if not pj:
                    continue
                inter = len(pi & pj)
                if inter == 0:
                    continue
                jacc = inter / len(pi | pj)
                same_demo = bool(ai and aj and si and sj and ai == aj and aui == auj and si == sj)
                if (same_demo and (jacc >= 0.40 or inter >= 5)) or (jacc >= 0.70 and len(pi) >= 3 and len(pj) >= 3):
                    union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    a_clusters = sum(1 for members in clusters.values() if any(meta[idx][5] for idx in members))
    top_root = max(clusters, key=lambda k: len(clusters[k]))
    max_sz = len(clusters[top_root])
    top_country = meta[clusters[top_root][0]][0]
    return {
        "n_clusters": len(clusters),
        "a_clusters": a_clusters,
        "n_collapsed": n - len(clusters),
        "max_cluster_size": max_sz,
        "top_cluster_country": top_country,
    }


DDI_SCENARIOS: list[dict[str, Any]] = [
    {
        "ddi_id": "COLCH_strong_cyp3a4_pgp_mortality",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Systemic strong CYP3A4/P-gp inhibitors (Clarithromycin/Cyclosporine/Oral Ketoconazole/Itraconazole/Ritonavir)",
        "codrug_generics": ["CLARITHROMYCIN", "CYCLOSPORINE", "KETOCONAZOLE", "ITRACONAZOLE", "RITONAVIR"],
        "event_label": "All-cause fatal outcome (seriousnessdeath=1)",
        "event_mode": "death_flag",
        "event_pts": set(),
        "protopathic_bias_flag": True,
        "protopathic_note": "Clarithromycin may be prescribed for severe intercurrent infection; also evaluate cyclosporine & non-infectious endpoints",
        "label_anchor": "COLCRYS/LODOCO Sec 4 Contraindications & Sec 5.1/7: fatal colchicine toxicity with strong CYP3A4/P-gp inhibitors",
    },
    {
        "ddi_id": "COLCH_strong_cyp3a4_pgp_cytopenia",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Systemic strong CYP3A4/P-gp inhibitors (Clarithromycin/Cyclosporine/Oral Ketoconazole/Itraconazole/Ritonavir)",
        "codrug_generics": ["CLARITHROMYCIN", "CYCLOSPORINE", "KETOCONAZOLE", "ITRACONAZOLE", "RITONAVIR"],
        "event_label": "Cytopenia / Pancytopenia cluster",
        "event_mode": "pt_set",
        "event_pts": CYTOPENIA_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Direct myelosuppressive colchicine overexposure marker (pancytopenia/agranulocytosis); lower protopathic confounding than infection",
        "label_anchor": "COLCRYS/LODOCO Sec 5.2 (Blood Dyscrasias) & Sec 7: myelosuppression/pancytopenia from CYP3A4/P-gp inhibition",
    },
    {
        "ddi_id": "COLCH_strong_cyp3a4_pgp_rhabdo",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Systemic strong CYP3A4/P-gp inhibitors (Clarithromycin/Cyclosporine/Oral Ketoconazole/Itraconazole/Ritonavir)",
        "codrug_generics": ["CLARITHROMYCIN", "CYCLOSPORINE", "KETOCONAZOLE", "ITRACONAZOLE", "RITONAVIR"],
        "event_label": "Rhabdomyolysis / Myopathy / CPK cluster",
        "event_mode": "pt_set",
        "event_pts": RHABDO_MYOPATHY_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Direct colchicine neuromuscular toxicity marker; not used to treat myopathy",
        "label_anchor": "COLCRYS/LODOCO Sec 5.4 (Neuromuscular Toxicity) & Sec 7: rhabdomyolysis/myopathy with P-gp/CYP3A4 inhibitors",
    },
    {
        "ddi_id": "COLCH_clarithromycin_mortality",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Strong CYP3A4/P-gp macrolide (Clarithromycin)",
        "codrug_generics": ["CLARITHROMYCIN"],
        "event_label": "All-cause fatal outcome (seriousnessdeath=1)",
        "event_mode": "death_flag",
        "event_pts": set(),
        "protopathic_bias_flag": True,
        "protopathic_note": "Severe infection confounding possible for macrolide use; classic FDA post-marketing fatal colchicine-clarithromycin DDI",
        "label_anchor": "COLCRYS Sec 4/7 Table 2: contraindicated in renal/hepatic impairment; fatal colchicine toxicity reported with clarithromycin",
    },
    {
        "ddi_id": "COLCH_cyclosporine_rhabdo",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Dual P-gp/CYP3A4 inhibitor (Cyclosporine)",
        "codrug_generics": ["CYCLOSPORINE"],
        "event_label": "Rhabdomyolysis / Myopathy / CPK cluster",
        "event_mode": "pt_set",
        "event_pts": RHABDO_MYOPATHY_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Chronic transplant/autoimmune co-therapy; direct neuromuscular toxicity benchmark",
        "label_anchor": "COLCRYS/LODOCO Sec 4/5.4/7: cyclosporine inhibits P-gp and CYP3A4 causing severe myotoxicity/rhabdomyolysis",
    },
    {
        "ddi_id": "COLCH_verapamil_diltiazem_toxicity",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "Moderate CYP3A4/P-gp inhibitors (Verapamil / Diltiazem)",
        "codrug_generics": ["VERAPAMIL", "DILTIAZEM"],
        "event_label": "Cytopenia or Rhabdomyolysis / Myopathy composite",
        "event_mode": "pt_set",
        "event_pts": CYTOPENIA_PTS | RHABDO_MYOPATHY_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Cardiovascular co-therapy relevant to LODOCO ASCVD & pericarditis populations",
        "label_anchor": "COLCRYS Sec 7 Table 2 & LODOCO Sec 7: moderate CYP3A4 inhibitors require dose adjustment or avoidance",
    },
    {
        "ddi_id": "COLCH_statins_rhabdo",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS/LODOCO",
        "codrug_label": "HMG-CoA reductase inhibitors (Atorvastatin/Simvastatin/Rosuvastatin/Pravastatin)",
        "codrug_generics": ["ATORVASTATIN", "SIMVASTATIN", "ROSUVASTATIN", "PRAVASTATIN"],
        "event_label": "Rhabdomyolysis / Myopathy / CPK cluster",
        "event_mode": "pt_set",
        "event_pts": RHABDO_MYOPATHY_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "High clinical salience for LODOCO 0.5 mg ASCVD statin-treated patients; evaluate bystander statin background rate",
        "label_anchor": "COLCRYS/LODOCO Sec 5.4 & Sec 7: additive myopathy/rhabdomyolysis risk with statins",
    },
    {
        "ddi_id": "COLCH_allopurinol_rhabdo_negctrl",
        "index_drug": "COLCHICINE",
        "brand": "COLCRYS",
        "codrug_label": "Urate-lowering gout co-therapy (Allopurinol — non-CYP3A4/P-gp control)",
        "codrug_generics": ["ALLOPURINOL"],
        "event_label": "Rhabdomyolysis / Myopathy / CPK cluster",
        "event_mode": "pt_set",
        "event_pts": RHABDO_MYOPATHY_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Negative/comparator co-therapy control (non-CYP3A4/non-P-gp gout standard-of-care); renal-function confounding still possible",
        "label_anchor": "COLCRYS Sec 7: no CYP3A4/P-gp PK interaction with allopurinol (comparator control for statin/CYP3A4 myopathy signal)",
    },
    {
        "ddi_id": "ANAK_tnf_infection",
        "index_drug": "ANAKINRA",
        "brand": "KINERET",
        "codrug_label": "TNF-alpha antagonists (Adalimumab / Etanercept / Infliximab)",
        "codrug_generics": ["ADALIMUMAB", "ETANERCEPT", "INFLIXIMAB"],
        "event_label": "Serious infection (serious=1 + cluster)",
        "event_mode": "serious_cluster",
        "event_pts": SERIOUS_INFECTION_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Dual biologic immunosuppressive therapy; refractory RA/autoinflammatory severity confounding possible",
        "label_anchor": "KINERET Sec 5.1 & Sec 7.1: concurrent TNF-blocking agents not recommended (7% serious infection rate in etanercept trial)",
    },
    {
        "ddi_id": "ANAK_tnf_neutropenia",
        "index_drug": "ANAKINRA",
        "brand": "KINERET",
        "codrug_label": "TNF-alpha antagonists (Adalimumab / Etanercept / Infliximab)",
        "codrug_generics": ["ADALIMUMAB", "ETANERCEPT", "INFLIXIMAB"],
        "event_label": "Cytopenia / Neutropenia cluster",
        "event_mode": "pt_set",
        "event_pts": CYTOPENIA_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Additive hematologic toxicity benchmark from FDA KINERET Sec 5.1/5.4/7.1",
        "label_anchor": "KINERET Sec 5.1/5.4/7.1: increased neutropenia and serious infections with concurrent TNF antagonists",
    },
    {
        "ddi_id": "CANA_tnf_infection",
        "index_drug": "CANAKINUMAB",
        "brand": "ILARIS",
        "codrug_label": "TNF-alpha antagonists (Adalimumab / Etanercept / Infliximab)",
        "codrug_generics": ["ADALIMUMAB", "ETANERCEPT", "INFLIXIMAB"],
        "event_label": "Serious infection (serious=1 + cluster)",
        "event_mode": "serious_cluster",
        "event_pts": SERIOUS_INFECTION_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Biologic switching vs true simultaneous dual exposure cannot always be separated in FAERS",
        "label_anchor": "ILARIS Sec 5.1 & Sec 7.1: coadministration with TNF inhibitors not recommended due to serious infection risk",
    },
    {
        "ddi_id": "CANA_ppi_statin_infection_negctrl",
        "index_drug": "CANAKINUMAB",
        "brand": "ILARIS",
        "codrug_label": "Non-immunosuppressant co-drugs (Omeprazole / Atorvastatin — negative control)",
        "codrug_generics": ["OMEPRAZOLE", "ATORVASTATIN"],
        "event_label": "Serious infection (serious=1 + cluster)",
        "event_mode": "serious_cluster",
        "event_pts": SERIOUS_INFECTION_PTS,
        "protopathic_bias_flag": False,
        "protopathic_note": "Underpowered non-interacting biologic negative-control check (IL-1beta suppression may modestly restore CYP activity)",
        "label_anchor": "ILARIS Sec 7.2: no direct metabolic DDI with PPIs/statins; negative-control baseline",
    },
]


def _fetch_codrug_faers_background_rate(
    codrug_generics: list[str],
    index_drug_key: str,
    event_mode: str,
    event_pts: set[str],
) -> tuple[int, int, float]:
    """Fetch 2022-2026 FAERS background event rate for the co-drug class EXCLUDING index_drug co-reports."""
    cd_expr = build_ddi_codrug_expr(codrug_generics)
    idx_expr = DRUG_QUERIES[index_drug_key]
    co_only_base = f"({cd_expr}) AND NOT ({idx_expr}) AND {WINDOW_QUERY}"
    n_tot = _openfda_count(co_only_base)
    if n_tot == 0:
        return 0, 0, float("nan")
    if event_mode == "death_flag":
        n_ev = _openfda_count(f"{co_only_base} AND seriousnessdeath:1")
    else:
        pt_q = "(" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(event_pts)) + ")"
        if event_mode == "serious_cluster":
            n_ev = _openfda_count(f"{co_only_base} AND serious:1 AND {pt_q}")
        else:
            n_ev = _openfda_count(f"{co_only_base} AND {pt_q}")
    return n_ev, n_tot, round(100.0 * n_ev / n_tot, 3)


def run_ddi_forensics(drug_totals: dict[str, int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bg_cache: dict[tuple[str, str, str], tuple[int, int, float]] = {}
    co_recs_cache: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    idx_ev_cache: dict[tuple[str, str], int] = {}

    for sc in DDI_SCENARIOS:
        idx_drug = sc["index_drug"]
        n_total_idx = drug_totals[idx_drug]
        codrugs = sc["codrug_generics"]
        ev_mode = sc["event_mode"]
        ev_pts: set[str] = sc["event_pts"]

        # Exact total event count in the index drug (2022-2026) via limit=1
        ev_key = (idx_drug, sc["event_label"])
        if ev_key not in idx_ev_cache:
            ep_q = _endpoint_query_clause(ev_mode, ev_pts)
            idx_ev_cache[ev_key] = _openfda_count(f"({DRUG_QUERIES[idx_drug]}) AND ({ep_q}) AND {WINDOW_QUERY}")
        total_ev_idx = idx_ev_cache[ev_key]

        # Download 100% of co-exposed records directly via aligned build_ddi_codrug_expr() with query-hashed cache key!
        co_key = (idx_drug, tuple(codrugs))
        if co_key not in co_recs_cache:
            cd_expr = build_ddi_codrug_expr(codrugs)
            co_q = f"({DRUG_QUERIES[idx_drug]}) AND {cd_expr} AND {WINDOW_QUERY}"
            co_url = _openfda_event_url(co_q)
            co_cache = build_query_cache_path(f"ddi_2022_2026_{idx_drug.lower()}", co_q)
            co_recs_cache[co_key] = fetch_all_records(
                co_url, cache_file=co_cache, page_size=100, max_records=25000, record_projector=_slim_record
            )
        raw_co_recs = co_recs_cache[co_key]

        # Step 1: Raw 2x2 (exact non-exposed = total_idx - raw_co_recs)
        a_raw = sum(1 for r in raw_co_recs if _record_matches_endpoint(r, ev_mode, ev_pts))
        n_co_raw = len(raw_co_recs)
        c_raw = total_ev_idx - a_raw
        n_unexp_raw = n_total_idx - n_co_raw
        if c_raw < 0 or n_unexp_raw < 0:
            raise RuntimeError(f"Negative unexposed cell in {sc['ddi_id']}: c_raw={c_raw}, n_unexp_raw={n_unexp_raw}")
        f_raw = safe_fisher_2x2(a_raw, n_co_raw - a_raw, c_raw, n_unexp_raw - c_raw)

        # Step 2: Route-filtered systemic co-drug (strictly excludes topical/unspecified ketoconazole/Nizoral)
        valid_co_recs: list[dict[str, Any]] = []
        excluded_recs: list[dict[str, Any]] = []
        n_excl_topical_keto = 0
        for r in raw_co_recs:
            ok, excl_k = _record_has_systemic_codrug(r, codrugs)
            if ok:
                valid_co_recs.append(r)
            else:
                excluded_recs.append(r)
                if excl_k:
                    n_excl_topical_keto += 1
        a_rf = sum(1 for r in valid_co_recs if _record_matches_endpoint(r, ev_mode, ev_pts))
        n_co_rf = len(valid_co_recs)
        a_excl = sum(1 for r in excluded_recs if _record_matches_endpoint(r, ev_mode, ev_pts))
        c_rf = c_raw + a_excl
        n_unexp_rf = n_unexp_raw + len(excluded_recs)
        f_rf = safe_fisher_2x2(a_rf, n_co_rf - a_rf, c_rf, n_unexp_rf - c_rf)

        # Step 3: Exposed-arm-only heuristic union-find clustering sensitivity analysis (unexposed denominator undeduplicated)
        dedup = _deduplicate_patient_clusters(valid_co_recs, ev_pts, event_mode=ev_mode)
        a_dd = dedup["a_clusters"]
        n_co_dd = dedup["n_clusters"]
        f_dd = safe_fisher_2x2(a_dd, n_co_dd - a_dd, c_rf, n_unexp_rf - c_rf)

        # Index-excluded co-drug FAERS background rate (cached by codrug + index_drug + event_label)
        bg_key = (",".join(codrugs), idx_drug, sc["event_label"])
        if bg_key not in bg_cache:
            bg_cache[bg_key] = _fetch_codrug_faers_background_rate(codrugs, idx_drug, ev_mode, ev_pts)
        bg_ev, bg_tot, bg_pct = bg_cache[bg_key]

        rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "index_drug": idx_drug,
                "brand": sc["brand"],
                "codrug_label": sc["codrug_label"],
                "event_label": sc["event_label"],
                "window": f"{WINDOW_START}-{WINDOW_END}",
                "n_index_total": n_total_idx,
                "n_index_events_total": total_ev_idx,
                # Step 1: Raw
                "a_raw": a_raw,
                "n_co_raw": n_co_raw,
                "pct_co_raw": round(100.0 * f_raw["p1"], 3) if math.isfinite(f_raw["p1"]) else float("nan"),
                "c_unexp_raw": c_raw,
                "n_unexp_raw": n_unexp_raw,
                "pct_unexp_raw": round(100.0 * f_raw["p2"], 3) if math.isfinite(f_raw["p2"]) else float("nan"),
                "or_raw_step1": round(f_raw["or_reported"], 4) if math.isfinite(f_raw["or_reported"]) else f_raw["or_reported"],
                "fisher_p_raw_step1": f_raw["fisher_p"],
                # Step 2: Route-filtered (Primary)
                "n_excluded_topical_keto": n_excl_topical_keto,
                "a_rf": a_rf,
                "n_co_rf": n_co_rf,
                "pct_co_rf": round(100.0 * f_rf["p1"], 3) if math.isfinite(f_rf["p1"]) else float("nan"),
                "c_unexp_rf": c_rf,
                "n_unexp_rf": n_unexp_rf,
                "pct_unexp_rf": round(100.0 * f_rf["p2"], 3) if math.isfinite(f_rf["p2"]) else float("nan"),
                "proportion_ratio_rf": round(f_rf["proportion_ratio"], 4) if math.isfinite(f_rf["proportion_ratio"]) else f_rf["proportion_ratio"],
                "or_rf": round(f_rf["or_reported"], 4) if math.isfinite(f_rf["or_reported"]) else f_rf["or_reported"],
                "ci95_low_rf": round(f_rf["ci95_low"], 4) if math.isfinite(f_rf["ci95_low"]) else f_rf["ci95_low"],
                "ci95_high_rf": round(f_rf["ci95_high"], 4) if math.isfinite(f_rf["ci95_high"]) else f_rf["ci95_high"],
                "or_method_rf": f_rf["or_method"],
                "fisher_p_rf": f_rf["fisher_p"],
                # Step 3: Patient-cluster deduplicated sensitivity bound
                "a_dedup": a_dd,
                "n_co_dedup": n_co_dd,
                "n_collapsed_clusters": dedup["n_collapsed"],
                "max_cluster_size": dedup["max_cluster_size"],
                "top_cluster_country": dedup["top_cluster_country"],
                "pct_co_dedup": round(100.0 * f_dd["p1"], 3) if math.isfinite(f_dd["p1"]) else float("nan"),
                "or_dedup": round(f_dd["or_reported"], 4) if math.isfinite(f_dd["or_reported"]) else f_dd["or_reported"],
                "ci95_low_dedup": round(f_dd["ci95_low"], 4) if math.isfinite(f_dd["ci95_low"]) else f_dd["ci95_low"],
                "ci95_high_dedup": round(f_dd["ci95_high"], 4) if math.isfinite(f_dd["ci95_high"]) else f_dd["ci95_high"],
                "fisher_p_dedup": f_dd["fisher_p"],
                # Co-drug FAERS background rate & protopathic bias flag
                "codrug_faers_bg_events": bg_ev,
                "codrug_faers_bg_total": bg_tot,
                "codrug_faers_bg_pct": bg_pct,
                "protopathic_bias_flag": sc["protopathic_bias_flag"],
                "protopathic_note": sc["protopathic_note"],
                "step3_method_note": "Exposed-arm-only heuristic union-find clustering sensitivity analysis (unexposed arm undeduplicated; Rule (b) permits transitive chaining)",
                "label_anchor": sc["label_anchor"],
            }
        )

    df = pd.DataFrame(rows)
    for pcol, qcol in [("fisher_p_rf", "q_bh_rf"), ("fisher_p_dedup", "q_bh_dedup")]:
        valid = df[pcol].notna()
        df[qcol] = np.nan
        if valid.any():
            _, qv, _, _ = multipletests(df.loc[valid, pcol].to_numpy(float), method="fdr_bh")
            df.loc[df.index[valid], qcol] = qv

    df.to_csv(RESULTS_DIR / "faers_ddi_forensics.csv", index=False)
    return df


def main() -> None:
    print("[1/3] Auditing full untruncated 2026 FDA prescribing information & Drugs@FDA approvals (5 products)...")
    df_labels, _ = audit_2026_fda_labels()
    print(f"      Audited {len(df_labels)} FDA labels (ILARIS, KINERET, ARCALYST, COLCRYS, LODOCO).")

    print("[2/3] Running 2022-2026 strictly disjoint indication-stratified FAERS forensics...")
    drug_totals, df_stratum, df_ep, df_sens, df_chan, df_dur, meta_extra = run_indication_stratified_faers()
    print(f"      Saved {len(df_stratum)} strata, {len(df_ep)} primary endpoints, {len(df_sens)} sensitivity rows, {len(df_chan)} channeling rows.")

    print("[3/3] Running 12 label-anchored 3-step DDI co-reporting scenarios (raw -> route-filtered -> cluster-dedup)...")
    df_ddi = run_ddi_forensics(drug_totals)
    print(f"      Saved {len(df_ddi)} DDI scenarios to results/faers_ddi_forensics.csv.")

    summary = {
        "window": f"{WINDOW_START}-{WINDOW_END}",
        **meta_extra,
        "labels_audited": df_labels[["brand", "generic", "application_number", "original_fda_approval_date", "label_effective_date", "has_boxed_warning", "sec4_cyp3a4_pgp_contraindication"]].to_dict(orient="records"),
        "primary_significant_endpoints_q_lt_0_05": df_ep[df_ep["q_bh_within"] < 0.05][
            ["comparison_id", "endpoint", "n_a_events", "n_a_total", "pct_a", "n_b_events", "n_b_total", "pct_b", "or_reported", "ci95_low", "ci95_high", "fisher_p", "q_bh_within"]
        ].to_dict(orient="records"),
        "ddi_summary": df_ddi[
            ["ddi_id", "a_rf", "n_co_rf", "pct_co_rf", "pct_unexp_rf", "or_rf", "ci95_low_rf", "ci95_high_rf", "fisher_p_rf", "q_bh_rf", "a_dedup", "n_co_dedup", "or_dedup", "fisher_p_dedup", "codrug_faers_bg_pct", "protopathic_bias_flag"]
        ].to_dict(orient="records"),
    }
    (RESULTS_DIR / "faers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! Summary written to results/faers_summary.json")


if __name__ == "__main__":
    main()
