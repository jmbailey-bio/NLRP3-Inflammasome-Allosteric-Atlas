"""Offline unit test suite (34 tests) for hardened OpenFDA fetch_json, fetch_all_records,
safe_fisher_2x2, build_ddi_codrug_expr, build_index_drug_expr, build_query_cache_path,
STATIN_MYOPATHY_LABEL_RE, _record_has_systemic_codrug, _project_lean_faers_record, and _deduplicate_patient_clusters."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import math
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("openfda_mod", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class _DummyResp:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_DummyResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_err(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.fda.gov/drug/event.json?search=test",
        code=code,
        msg=f"HTTP {code}",
        hdrs={},
        fp=io.BytesIO(body.encode("utf-8")),
    )


def test_01_valid_payload_returns_dict(tmp_path: Path) -> None:
    payload = {"meta": {"results": {"total": 2}}, "results": [{"id": 1}, {"id": 2}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(payload)):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=ok", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 2
    assert len(out["results"]) == 2


def test_02_http_404_not_found_no_matches_returns_zero(tmp_path: Path) -> None:
    err = _http_err(404, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 0
    assert out["results"] == []
    assert out["_openfda_not_found"] is True


def test_03_http_404_endpoint_not_found_raises() -> None:
    err = _http_err(404, json.dumps({"error": {"code": "ENDPOINT_NOT_FOUND", "message": "No such endpoint"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
            mod.fetch_json("https://api.fda.gov/drug/bad.json", min_sleep_s=0)


def test_04_http_404_unparseable_body_raises() -> None:
    err = _http_err(404, "<html>404 Not Found</html>")
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="unparseable"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_05_http_503_with_not_found_body_raises_not_zero() -> None:
    err = _http_err(503, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="HTTP 503"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=0, min_sleep_s=0)


def test_06_meta_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": None, "results": []})):
        with pytest.raises(RuntimeError, match="meta"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_07_results_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": 0}}, "results": None})):
        with pytest.raises(RuntimeError, match="results"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_08_list_root_payload_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp([{"id": 1}])):
        with pytest.raises(RuntimeError, match="non-dict"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_09_bool_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": True}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_10_negative_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": -5}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_11_top_level_error_object_in_200_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"error": {"code": "BAD_REQUEST", "message": "oops"}})):
        with pytest.raises(RuntimeError, match="error object"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_12_retries_exhausted_raises() -> None:
    err = _http_err(429, "rate limit")
    with mock.patch("urllib.request.urlopen", side_effect=[err, err]):
        with mock.patch("time.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="HTTP 429"):
                mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=1, min_sleep_s=0)


def test_13_pagination_truncation_100_of_125_raises_and_does_not_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "trunc.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": []}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="truncated"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert not cache_file.exists()


def test_14_pagination_125_multipage_completes_and_caches(tmp_path: Path) -> None:
    cache_file = tmp_path / "full125.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100, 125)]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert len(recs) == 125
    assert cache_file.exists()


def test_15_pagination_exceeding_max_records_raises() -> None:
    p1 = {"meta": {"results": {"total": 30000}}, "results": [{"id": 1}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(p1)):
        with pytest.raises(RuntimeError, match="exceeds max_records"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", max_records=25000, min_sleep_s=0)


def test_16_safe_fisher_zero_zero_returns_nan() -> None:
    res = mod.safe_fisher_2x2(0, 100, 0, 200)
    assert math.isnan(res["or_reported"])
    assert math.isnan(res["proportion_ratio"])
    assert res["or_method"] == "undefined_zero_margin"


def test_17_safe_fisher_zero_exposed_reports_raw_zero_and_ha_tag() -> None:
    res = mod.safe_fisher_2x2(0, 500, 25, 475)
    assert res["or_raw"] == 0.0
    assert res["proportion_ratio"] == 0.0
    assert res["or_method"] == "OR_HA_zero_exposed"
    assert res["or_reported"] > 0 and res["fisher_p"] < 1e-6


def test_18_safe_fisher_zero_unexposed_labels_ha_continuity_corrected() -> None:
    res = mod.safe_fisher_2x2(15, 485, 0, 500)
    assert res["or_method"] == "OR_HA_continuity_corrected"
    assert math.isfinite(res["or_reported"]) and res["or_reported"] > 10.0


def test_19_record_projector_shrinks_pages_without_truncation(tmp_path: Path) -> None:
    cache_file = tmp_path / "proj.json"
    p1 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "1", "junk": "x" * 500}, {"safetyreportid": "2", "junk": "y" * 500}]}
    p2 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "3", "junk": "z" * 500}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records(
            "https://api.fda.gov/drug/event.json?search=x",
            cache_file=cache_file,
            page_size=2,
            min_sleep_s=0,
            record_projector=lambda r: {"safetyreportid": r["safetyreportid"]},
        )
    assert [r["safetyreportid"] for r in recs] == ["1", "2", "3"]
    assert all("junk" not in r for r in recs)


def test_20_gzip_http_404_not_found_returns_zero(tmp_path: Path) -> None:
    gz_body = gzip.compress(json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}).encode("utf-8"))
    err = urllib.error.HTTPError(
        url="https://api.fda.gov/drug/event.json?search=empty_gz",
        code=404,
        msg="HTTP 404",
        hdrs={},
        fp=io.BytesIO(gz_body),
    )
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty_gz", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 0
    assert out["_openfda_not_found"] is True


def test_21_pagination_duplicate_safetyreportid_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "dup_sid.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "10"}, {"safetyreportid": "11"}]}
    p2 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "11"}, {"safetyreportid": "12"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="duplicate safetyreportid"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_22_pagination_changing_total_mid_stream_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "drift_total.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "1"}, {"safetyreportid": "2"}]}
    p2 = {"meta": {"results": {"total": 5}}, "results": [{"safetyreportid": "3"}, {"safetyreportid": "4"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="changed mid-pagination"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_23_total_zero_with_nonempty_results_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "zero_nonempty.json"
    bad = {"meta": {"results": {"total": 0}}, "results": [{"safetyreportid": "1"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(bad)):
        with pytest.raises(RuntimeError, match="total=0 with"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert not cache_file.exists()


def test_24_cache_bool_expected_total_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "bool_cache.json"
    cache_file.write_text(json.dumps({"expected_total": True, "records": [{"safetyreportid": "stale"}]}), encoding="utf-8")
    live = {"meta": {"results": {"total": 2}}, "results": [{"safetyreportid": "fresh1"}, {"safetyreportid": "fresh2"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(live)):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert [r["safetyreportid"] for r in recs] == ["fresh1", "fresh2"]


def test_25_safe_fisher_method_label_log_wald_ci_exact_fisher_p() -> None:
    res = mod.safe_fisher_2x2(10, 90, 20, 80)
    assert res["or_method"] == "sample_or_log_wald_ci_exact_fisher_p"
    assert res["ci95_low"] < res["or_reported"] < res["ci95_high"]


def test_26_systemic_ketoconazole_filter_and_query_alignment() -> None:
    rec_topical = {
        "patient": {
            "drug": [{"medicinalproduct": "NIZORAL", "drugdosageform": "SHAMPOO", "drugadministrationroute": "061", "openfda": {"generic_name": ["KETOCONAZOLE"]}}],
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
        }
    }
    rec_oral = {
        "patient": {
            "drug": [{"medicinalproduct": "KETOCONAZOLE", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {"generic_name": ["KETOCONAZOLE"]}}],
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
        }
    }
    rec_oral_nizoral_brand_only = {
        "patient": {
            "drug": [{"medicinalproduct": "NIZORAL", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {}}],
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
        }
    }
    rec_unspec_nizoral = {
        "patient": {
            "drug": [{"medicinalproduct": "NIZORAL", "openfda": {}}],
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
        }
    }
    assert mod._record_has_systemic_codrug(rec_topical, ["KETOCONAZOLE", "CLARITHROMYCIN"]) == (False, True)
    assert mod._record_has_systemic_codrug(rec_oral, ["KETOCONAZOLE", "CLARITHROMYCIN"]) == (True, False)
    assert mod._record_has_systemic_codrug(rec_oral_nizoral_brand_only, ["KETOCONAZOLE", "CLARITHROMYCIN"]) == (True, False)
    assert mod._record_has_systemic_codrug(rec_unspec_nizoral, ["KETOCONAZOLE", "CLARITHROMYCIN"]) == (False, True)
    expr_keto = mod.build_ddi_codrug_expr(["CLARITHROMYCIN", "KETOCONAZOLE"])
    assert 'patient.drug.medicinalproduct:"NIZORAL"' in expr_keto
    expr_other = mod.build_ddi_codrug_expr(["ATORVASTATIN", "SIMVASTATIN"])
    assert "NIZORAL" not in expr_other


def test_27_patient_cluster_dedup_pt_and_death_flag() -> None:
    dup_recs = [
        {"occurcountry": "FR", "seriousnessdeath": "1", "patient": {"patientonsetage": "74", "patientsex": "1", "reaction": [{"reactionmeddrapt": "PANCYTOPENIA"}, {"reactionmeddrapt": "RHABDOMYOLYSIS"}, {"reactionmeddrapt": "DIARRHOEA"}]}},
        {"occurcountry": "FR", "seriousnessdeath": "1", "patient": {"patientonsetage": "74", "patientsex": "1", "reaction": [{"reactionmeddrapt": "PANCYTOPENIA"}, {"reactionmeddrapt": "RHABDOMYOLYSIS"}, {"reactionmeddrapt": "DIARRHOEA"}]}},
        {"occurcountry": "US", "seriousnessdeath": "", "patient": {"patientonsetage": "62", "patientsex": "2", "reaction": [{"reactionmeddrapt": "NAUSEA"}]}},
    ]
    out_pt = mod._deduplicate_patient_clusters(dup_recs, {"PANCYTOPENIA"}, event_mode="pt_set")
    assert out_pt["n_clusters"] == 2 and out_pt["a_clusters"] == 1 and out_pt["n_collapsed"] == 1 and out_pt["max_cluster_size"] == 2
    out_death = mod._deduplicate_patient_clusters(dup_recs, set(), event_mode="death_flag")
    assert out_death["n_clusters"] == 2 and out_death["a_clusters"] == 1 and out_death["n_collapsed"] == 1


def test_28_rilonacept_arcalyst_harmonization_and_disjoint_guard() -> None:
    rec_arcalyst = {
        "safetyreportid": "9001",
        "patient": {
            "drug": [{"medicinalproduct": "ARCALYST", "drugcharacterization": "1", "drugindication": "Pericarditis", "openfda": {}}],
            "reaction": [{"reactionmeddrapt": "INJECTION SITE REACTION"}],
        },
    }
    assert mod._record_matches_drug(rec_arcalyst, "RILONACEPT") is True
    assert mod._record_matches_indication(rec_arcalyst, "RILONACEPT", mod.PERICARDITIS_INDICATIONS, "drug_entry_suspect_char1") is True
    with pytest.raises(RuntimeError, match="Non-disjoint cohort"):
        mod._run_pairwise_endpoints("TEST", "Test", "RILONACEPT", "COLCHICINE", [rec_arcalyst], [rec_arcalyst], "drug_entry_indication")


def test_29_ddi_query_and_classifier_medicinalproduct_statins_and_ccbs() -> None:
    expr_statins = mod.build_ddi_codrug_expr(["ATORVASTATIN", "SIMVASTATIN", "ROSUVASTATIN", "PRAVASTATIN"])
    for st in ("ATORVASTATIN", "SIMVASTATIN", "ROSUVASTATIN", "PRAVASTATIN"):
        assert f'patient.drug.openfda.generic_name:"{st}"' in expr_statins
        assert f'patient.drug.medicinalproduct:"{st}"' in expr_statins
    expr_ccb = mod.build_ddi_codrug_expr(["VERAPAMIL", "DILTIAZEM"])
    for ccb in ("VERAPAMIL", "DILTIAZEM"):
        assert f'patient.drug.openfda.generic_name:"{ccb}"' in expr_ccb
        assert f'patient.drug.medicinalproduct:"{ccb}"' in expr_ccb

    rec_mp_statin = {
        "patient": {
            "drug": [{"medicinalproduct": "ATORVASTATIN CALCIUM", "openfda": {}}],
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
        }
    }
    rec_mp_ccb = {
        "patient": {
            "drug": [{"medicinalproduct": "DILTIAZEM HYDROCHLORIDE", "openfda": {}}],
            "reaction": [{"reactionmeddrapt": "PANCYTOPENIA"}],
        }
    }
    assert mod._record_has_systemic_codrug(rec_mp_statin, ["ATORVASTATIN", "SIMVASTATIN"]) == (True, False)
    assert mod._record_has_systemic_codrug(rec_mp_ccb, ["VERAPAMIL", "DILTIAZEM"]) == (True, False)


def test_30_projector_preserves_ageunit_and_cluster_dedup_requires_matching_ageunit() -> None:
    raw_rec = {
        "safetyreportid": "777",
        "occurcountry": "US",
        "patient": {
            "patientonsetage": "5",
            "patientonsetageunit": "801",
            "patientsex": "1",
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}],
            "drug": [],
        },
    }
    slim = mod._project_lean_faers_record(raw_rec)
    assert slim["patient"]["patientonsetage"] == "5"
    assert slim["patient"]["patientonsetageunit"] == "801"

    # Two reports with same age number ("5"), same sex, same country, Jaccard = 0.50 (2/4) -> Rule (a) only!
    # Different age units ("801" years vs "802" months) MUST NOT merge!
    rec_yr = {
        "occurcountry": "US",
        "patient": {
            "patientonsetage": "5",
            "patientonsetageunit": "801",
            "patientsex": "1",
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}, {"reactionmeddrapt": "MYALGIA"}, {"reactionmeddrapt": "FATIGUE"}],
        },
    }
    rec_mo = {
        "occurcountry": "US",
        "patient": {
            "patientonsetage": "5",
            "patientonsetageunit": "802",
            "patientsex": "1",
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}, {"reactionmeddrapt": "MYALGIA"}, {"reactionmeddrapt": "FEVER"}],
        },
    }
    out_diff_unit = mod._deduplicate_patient_clusters([rec_yr, rec_mo], {"RHABDOMYOLYSIS"}, event_mode="pt_set")
    assert out_diff_unit["n_clusters"] == 2 and out_diff_unit["n_collapsed"] == 0

    rec_yr2 = {
        "occurcountry": "US",
        "patient": {
            "patientonsetage": "5",
            "patientonsetageunit": "801",
            "patientsex": "1",
            "reaction": [{"reactionmeddrapt": "RHABDOMYOLYSIS"}, {"reactionmeddrapt": "MYALGIA"}, {"reactionmeddrapt": "FEVER"}],
        },
    }
    out_same_unit = mod._deduplicate_patient_clusters([rec_yr, rec_yr2], {"RHABDOMYOLYSIS"}, event_mode="pt_set")
    assert out_same_unit["n_clusters"] == 1 and out_same_unit["n_collapsed"] == 1


def test_31_statin_myopathy_label_regex_matches_lodoco_hmg_co_a_space() -> None:
    assert mod.STATIN_MYOPATHY_LABEL_RE.search("Table 1: HMG-Co A Reductase Inhibitors — monitor for myopathy") is not None
    assert mod.STATIN_MYOPATHY_LABEL_RE.search("HMG-CoA reductase inhibitors") is not None
    assert mod.STATIN_MYOPATHY_LABEL_RE.search("atorvastatin and simvastatin") is not None
    assert mod.STATIN_MYOPATHY_LABEL_RE.search("TNF-blocking agents only") is None


def test_32_query_cache_path_changes_with_query_string(tmp_path: Path) -> None:
    p1 = mod.build_query_cache_path("ddi_colch", 'patient.drug.openfda.generic_name:"ATORVASTATIN"', cache_dir=tmp_path)
    p2 = mod.build_query_cache_path(
        "ddi_colch",
        'patient.drug.openfda.generic_name:"ATORVASTATIN" OR patient.drug.medicinalproduct:"ATORVASTATIN"',
        cache_dir=tmp_path,
    )
    p1_again = mod.build_query_cache_path("ddi_colch", 'patient.drug.openfda.generic_name:"ATORVASTATIN"', cache_dir=tmp_path)
    assert p1 == p1_again
    assert p1 != p2
    assert mod.CACHE_SCHEMA_VERSION in p1.name


def test_33_harmonized_index_drug_expr_covers_generic_and_brand_aliases() -> None:
    for dk, aliases in mod.DRUG_MATCH_TOKENS.items():
        expr = mod.build_index_drug_expr(dk)
        assert f'patient.drug.openfda.generic_name:"{dk}"' in expr
        for a in aliases:
            assert f'patient.drug.medicinalproduct:"{a}"' in expr


def test_34_exact_indication_query_includes_gouty_arthritis_tophus_hyper_igd_cinca() -> None:
    gq = mod._ind_exact_query(mod.EXACT_GOUT_TERMS)
    assert 'patient.drug.drugindication.exact:"Gouty arthritis"' in gq
    assert 'patient.drug.drugindication.exact:"Gouty tophus"' in gq
    sq = mod._ind_exact_query(mod.EXACT_STILLS_PERIODIC_TERMS, extra_clauses=['patient.drug.drugindication:"Still"'])
    assert 'patient.drug.drugindication.exact:"Hyper IgD syndrome"' in sq
    assert 'patient.drug.drugindication.exact:"Chronic infantile neurological cutaneous and articular syndrome"' in sq
    assert 'patient.drug.drugindication:"Still"' in sq
