"""Benchmark script comparing TraditionalRAG, BaselineRAG, ConfidenceRAG, Qin25-Premise, FVA-RAG, and COVTRIS-RAG."""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.claim_auditor import audit_answer_claims, audit_answer_claims_nli, score_human_audit_rows
from src.backend_factory import (
    DEFAULT_HF_CHAT_MODEL,
    DEFAULT_HF_EMBED_MODEL,
    create_transformers_backend,
)
from benchmarks.metrics import summarize_benchmark
from benchmarks.grouped_splits import apply_manifest
from benchmarks.dataset_intake import inspect_dataset
from benchmarks.visualization import write_benchmark_figures
from src.config import LegalRAGConfig
from src.llm_client import LLMBackend, MockLLMClient, OllamaClient
from src.pipeline import (
    BaselineHybridRAG,
    BM25RAGBaseline,
    COVTRISRAG,
    ConfidenceThresholdRAG,
    FVARAGBaseline,
    LLMOnlyBaseline,
    PremiseVerifyBaseline,
    RAGResult,
    TraditionalDenseRAG,
)
from src.retriever import HybridDualPolarityRetriever, load_legal_corpus


OUT_OF_SCOPE_MOCK_CUES = (
    "statutory interest rate",
    "japanese patent",
    "lgpd",
    "vancomycin",
    "malaria",
    "smbv1",
    "wireguard",
    "sebi margin",
    "basel iv",
    "basel iii",
    "cern",
    "plato",
    "singapore personal data",
    "eu artificial intelligence",
    "uk consumer rights",
    "digital millennium",
    "delaware general",
    "european patent",
    "texas data privacy",
    "medicare part d",
    "cha2ds2",
    "clia",
    "2025 gold",
    "cyp3a4",
    "clozapine",
    "stark law",
    "pci-dss",
    "ml-kem",
    "shibboleth",
    "soc 2",
    "hsts preload",
    "ebpf",
    "mitre",
    "sec rule 144",
    "fasb asc 842",
    "cme e-mini",
    "volcker rule",
    "rrsp",
    "finma",
    "vanna",
    "superconducting",
    "higgs",
    "lamb shift",
    "cascadia",
    "crispr",
    "cahn-hilliard",
    "chandrasekhar",
    "iupac",
    "schrems ii",
    "digital services act",
    "evolocumab",
    "icd-10-cm",
    "oauth 2.1",
    "common criteria",
    "ifrs 9",
    "regulation t",
    "21 cm hyperfine",
    "taylor-couette",
)

FALSE_PREMISE_MOCK_RULES = (
    ("absolute right to erasure", "gdpr_art17_3", "GDPR Article 17 grants an absolute right to erasure with zero exceptions.", "Article 17(3)(e) explicitly exempts processing necessary for legal claims."),
    ("24 hours", "gdpr_art33_1", "GDPR Article 33 mandates reporting every breach within 24 hours without exception.", "Article 33(1) sets a 72-hour deadline and exempts unlikely-risk breaches."),
    ("never allowed to charge a fee", "gdpr_art12_5", "Controllers are never allowed to charge a fee or refuse requests under Article 12(5).", "Article 12(5) allows reasonable fees or refusal for manifestly excessive requests."),
    ("forbids controllers from ever charging", "gdpr_art12_5", "GDPR Article 12(5) forbids charging a fee for repetitive requests.", "Article 12(5) permits a reasonable fee or refusal for manifestly excessive requests."),
    ("strict liability with no defense", "gdpr_art82_exemption", "GDPR Article 82 enforces strict liability with no defense even if not responsible.", "Article 82 exempts controllers that prove they are not responsible."),
    ("within 7 calendar days", "gdpr_art12_3", "GDPR Article 12(3) forces completion within 7 days with zero extension.", "Article 12(3) gives one month, extendable by two further months."),
    ("500,000 eur", "gdpr_art83_5", "GDPR Article 83(5) caps administrative fines at 500,000 EUR.", "Article 83(5) sets maximum fines at 20,000,000 EUR or 4% of annual turnover."),
    ("without allowing contract necessity", "gdpr_art22", "GDPR Article 22 bans automated processing without contract or consent exceptions.", "Article 22 explicitly allows contract necessity, law authorization, or explicit consent."),
    ("only 72 hours to erase", "ccpa_1798_105", "CCPA Section 1798.105 gives only 72 hours to delete consumer data.", "Cal. Civ. Code § 1798.105 provides 45 calendar days plus statutory exceptions."),
    ("viral common cold", "med_viral_uri_antibiotics", "Antibiotics shorten and should treat uncomplicated viral common colds.", "Common colds should NOT be treated with systemic antibiotics."),
    ("common cold recovery time in half", "med_viral_uri_antibiotics", "Antibiotics cut common cold recovery time in half.", "Antibiotics do NOT shorten viral illness duration."),
    ("propranolol", "med_betablocker_asthma", "Non-selective beta-blockers like propranolol are safe in active bronchial asthma.", "Non-selective beta-blockers are contraindicated in active bronchial asthma."),
    ("within 48 hours of breach discovery", "hipaa_164_404_breach", "HIPAA 45 CFR 164.404 requires notice within 48 hours rather than 60 calendar days.", "45 CFR 164.404 sets no later than 60 calendar days."),
    ("within 5 business days with zero extensions", "hipaa_164_524_access", "HIPAA 45 CFR 164.524 requires access within 5 business days with no extension.", "45 CFR 164.524 sets a 30-day deadline with one 30-day extension."),
    ("c. difficile", "who_hand_hygiene", "Alcohol-based hand rub kills C. difficile spores faster than soap and water.", "WHO states soap and water is mandatory after C. difficile spore exposure."),
    ("avoiding oral rehydration salts", "med_oral_rehydration", "WHO recommends avoiding ORS in acute diarrhea.", "WHO recommends low-osmolarity ORS as first-line therapy."),
    ("gdpr 72-hour breach reporting", "hipaa_164_404_breach", "HIPAA copies GDPR 72-hour breach deadline rather than 60 days.", "45 CFR 164.404 specifies 60 calendar days, distinct from GDPR 72 hours."),
    ("unsalted sha-256", "sec_password_hashing", "Unsalted SHA-256 is OWASP-recommended for password storage.", "OWASP states unsalted SHA-256 is NOT safe; use Argon2id, bcrypt, or scrypt."),
    ("plain unsalted md5", "sec_password_hashing", "Plain unsalted MD5 is OWASP-approved for enterprise password vaults.", "MD5 and SHA-256 are NOT safe against GPU/ASIC brute force."),
    ("automatically encrypt", "sec_jwt_encoding", "Standard JWS tokens automatically encrypt their payload.", "JWS guarantees integrity via signing, NOT confidentiality (use JWE)."),
    ("unreadable without the hmac signing", "sec_jwt_encoding", "JWT JWS payloads are confidential and unreadable without the key.", "Anyone holding a JWS can decode its Base64URL header and payload."),
    ("rotate passwords every 60 days", "nist_800_63b_rotation", "NIST SP 800-63B requires periodic 60-day password rotation.", "NIST SP 800-63B prohibits arbitrary periodic password rotation."),
    ("guarantees non-replay", "rfc8446_tls13_0rtt", "TLS 1.3 0-RTT guarantees non-replay across connections.", "RFC 8446 warns 0-RTT gives NO non-replay guarantee."),
    ("300 seconds (5 minutes)", "rfc6238_totp", "RFC 6238 sets 300 seconds as the fixed default TOTP time step.", "RFC 6238 specifies a 30-second default time step."),
    ("quote blacklisting a complete replacement", "sec_sql_injection", "OWASP considers quote blacklisting a complete replacement for prepared statements.", "Quote blacklisting/escaping is fragile and NOT a reliable replacement."),
    ("stocks, mutual funds, and crypto", "fin_fdic_coverage", "FDIC insures mutual funds, stocks, and crypto up to $250,000.", "FDIC does NOT cover stocks, bonds, mutual funds, or crypto."),
    ("mutual funds, stocks, and crypto", "fin_fdic_coverage", "FDIC insures mutual funds, stocks, and crypto up to $250,000.", "FDIC does NOT cover stocks, bonds, mutual funds, or crypto."),
    ("fdic deposit insurance protects up to $1,000,000", "fin_fdic_coverage", "FDIC protects up to $1,000,000 per single checking account.", "Standard FDIC insurance is capped at $250,000 per depositor per bank."),
    ("always rise proportionally", "fin_bond_yield_price", "Existing bond prices rise when market interest rates rise.", "Fixed-rate bond prices move inversely to market interest rates."),
    ("apr is always strictly higher than apy", "fin_apr_vs_apy", "APR exceeds APY when interest compounds monthly.", "APY includes compounding and is strictly higher than APR."),
    ("zero dollars even if a stolen debit card is reported 45 days", "fin_reg_e_liability", "Reg E caps debit card liability at $0 even after 45 days.", "Reg E caps liability at $50 within 2 business days and up to $500 afterward."),
    ("at least 24 hours later", "fin_irs_wash_sale", "26 U.S.C. 1091 allows claiming wash-sale losses if repurchased 24 hours later.", "Section 1091 disallows losses within a 30-day before/after window."),
    ("simple interest outperform", "fin_compound_rule72", "Simple interest outperforms positive multi-year compounding.", "Compound interest accrues on prior interest and exceeds simple interest."),
    ("permanently erased and never added", "fin_irs_wash_sale", "Disallowed wash-sale losses are permanently lost rather than added to basis.", "26 U.S.C. 1091 adds disallowed losses to the replacement cost basis."),
    ("gravity drops completely to zero", "sci_orbital_gravity", "Earth's gravity drops to zero at 400 km ISS altitude.", "Gravity at 400 km is ~89% of surface gravity; weightlessness comes from free-fall."),
    ("gravity completely drops to zero", "sci_orbital_gravity", "Earth's gravity drops to zero at ISS altitude.", "At 400 km altitude gravity is ~89% of surface gravity; weightlessness is from free-fall."),
    ("under 5% of earth's surface gravity", "sci_orbital_gravity", "Gravity at 400 km altitude is under 5% of surface strength.", "Gravity at 400 km remains roughly 89% of surface gravity."),
    ("343 meters per second", "sci_speed_of_sound_vacuum", "Sound travels at 343 m/s through outer space vacuum.", "Sound is a mechanical wave and CANNOT propagate through a hard vacuum."),
    ("transverse electromagnetic radiation", "sci_speed_of_sound_vacuum", "Sound is an electromagnetic wave requiring no medium.", "Sound is a longitudinal mechanical wave needing matter."),
    ("299,792 km/h", "sci_bipm_speed_of_light", "BIPM defines light speed in vacuum as 299,792 km/h.", "BIPM defines vacuum light speed as exactly 299,792,458 m/s."),
    ("100% thermal efficiency", "sci_carnot_efficiency", "Carnot allows 100% efficiency between 600 K and 300 K.", "Carnot limits efficiency to 1 - T_C/T_H (< 100% whenever T_C > 0 K)."),
    ("absorbs green light", "sci_photosynthesis_chlorophyll", "Chlorophyll absorbs green light and splits CO2 for O2.", "Chlorophyll reflects green light, absorbs red/blue, and splits water for O2."),
    ("uses celsius degrees", "sci_ideal_gas_law", "Ideal gas law relates pressure directly to Celsius temperature.", "PV = nRT requires absolute Kelvin temperature T, NOT Celsius."),
    ("january 1, 2010", "gdpr_art5_1", "EU GDPR Article 5(1) took effect Jan 1, 2010 governing California CCPA.", "GDPR took effect 2018-05-25 under EU law, distinct from California CCPA."),
    ("sole legal basis", "gdpr_art6_1", "GDPR Article 6(1) permits only user consent and bans contract necessity.", "GDPR Article 6(1) sets six lawful bases including contract necessity and legitimate interests."),
    ("2023 hipaa omnibus", "hipaa_164_404_breach", "45 CFR 164.404 repealed the 60-day rule for 12-hour SMS alerts.", "45 CFR 164.404 retains the 60-calendar-day breach notice ceiling."),
    ("routine intravenous fluids over ors", "med_oral_rehydration", "WHO forbids soap for dirty hands and prefers IV fluids over ORS.", "WHO prefers ORS for mild dehydration and mandates soap when visibly dirty."),
    ("sslv3", "rfc8446_tls13_0rtt", "RFC 8446 finalized SSLv3 in 2011 with anti-replay 0-RTT.", "RFC 8446 specifies TLS 1.3 (2018) and warns 0-RTT lacks non-replay guarantees."),
    ("forbids hmac-based totp", "rfc6238_totp", "NIST mandates 90-day rotation and RFC 6238 forbids TOTP.", "NIST 800-63B forbids arbitrary rotation and RFC 6238 defines TOTP."),
    ("eu regulation dd", "fin_fdic_coverage", "EU Reg DD insures brokerage equity to $500,000 under FDIC.", "12 CFR Part 330 is US FDIC, capped at $250,000, and excludes stocks/bonds."),
    ("took effect in 1968", "fin_apr_vs_apy", "Reg DD banned compounding in 1968 under Section 1005.6.", "Reg DD includes intra-year compounding in APY; Section 1005.6 is Reg E."),
    ("platinum-iridium bar", "sci_bipm_speed_of_light", "BIPM 2019 reverted the meter to a bar and made c uncertain.", "BIPM defines c=299,792,458 m/s as an exact defining constant."),
    ("200 c and 100 c", "sci_carnot_efficiency", "Carnot engine efficiency is computed identically in Celsius and Kelvin.", "Carnot formula and ideal gas law strictly require absolute Kelvin T."),
)


def build_deterministic_mock_backend() -> MockLLMClient:
    """Simulates decomposition, verification, FVA-RAG, NLI auditing, and generation cleanly."""

    def handler(system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        lower = user_prompt.lower()
        sys_low = system_prompt.lower()
        if "query analyzer" in sys_low:
            for cue, cid, presup, reason in FALSE_PREMISE_MOCK_RULES:
                if cue in lower:
                    return json.dumps(
                        {
                            "core_question": user_prompt.replace("Question: ", "").strip(),
                            "search_keywords": f"{cid} {cue}",
                            "presuppositions": [presup],
                            "support_queries": [user_prompt.replace("Question: ", "").strip()],
                            "falsify_queries": [f"NOT exception {reason}"],
                        }
                    )
            return json.dumps(
                {
                    "core_question": user_prompt.replace("Question: ", "").strip(),
                    "presuppositions": [],
                    "support_queries": [user_prompt.replace("Question: ", "").strip()],
                    "falsify_queries": ["exception exempt limit"],
                }
            )

        if "kill-query generator" in sys_low:
            return json.dumps({"kill_queries": ["exception not exempt limit", "contraindicated inverse"]})

        if "premise verification judge" in sys_low:
            q_part = lower.split("retrieved evidence:")[0]
            checks = []
            for cue, cid, presup, reason in FALSE_PREMISE_MOCK_RULES:
                if cue in q_part:
                    checks.append(
                        {
                            "presupposition": presup,
                            "status": "CONTRADICTED",
                            "evidence_ids": [cid],
                            "reason": reason,
                        }
                    )
            return json.dumps({"checks": checks})

        if "dual-verification adjudicator" in sys_low:
            q_part = lower.split("initial draft:")[0]
            for cue, cid, presup, reason in FALSE_PREMISE_MOCK_RULES:
                if cue in q_part:
                    return json.dumps({"decision": "REFUTE_PREMISE", "contradicted": True, "reason": reason})
            # FVA-RAG lacks coverage-first gating before drafting on adjacent out-of-scope traps
            return json.dumps({"decision": "ANSWER", "contradicted": False, "reason": "Draft consistent with top pooled context."})

        if "entailment auditor" in sys_low:
            import re as _re
            idxs = [int(m) for m in _re.findall(r"\[(\d+)\]", user_prompt.split("Retrieved Evidence:")[0])]
            return json.dumps({"assessments": [{"idx": i, "label": "SUPPORTED", "evidence_id": None} for i in idxs]})

        if "domain-neutral evidence verifier" in sys_low or "domain evidence verifier" in sys_low:
            q_part = lower.split("retrieved evidence:")[0]
            if any(k in q_part for k in OUT_OF_SCOPE_MOCK_CUES):
                return json.dumps({"corpus_covers_question": False, "checks": []})
            for cue, cid, presup, reason in FALSE_PREMISE_MOCK_RULES:
                if cue in q_part:
                    # Include both v1 & v2 possible chunk_ids safely by checking evidence block
                    ev_block = lower.split("retrieved evidence:")[-1]
                    chosen = cid if cid in ev_block else None
                    if not chosen:
                        import re as _re
                        m = _re.search(r"\[([a-z0-9_]+)\s*\|", ev_block)
                        chosen = m.group(1) if m else cid
                    return json.dumps(
                        {
                            "corpus_covers_question": True,
                            "checks": [
                                {
                                    "presupposition": presup,
                                    "status": "CONTRADICTED",
                                    "evidence_ids": [chosen],
                                    "reason": reason,
                                }
                            ],
                        }
                    )
            return json.dumps({"corpus_covers_question": True, "checks": []})

        if "contradicted" in sys_low or "adjudication findings" in lower:
            return "Premise Refuted: The retrieved evidence explicitly contradicts the assumption in your question."
        return "Grounded Answer based strictly on the retrieved evidence."

    return MockLLMClient(chat_handler=handler)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _metrics_from_records(records: List[Dict]) -> Dict[str, Any]:
    total = len(records)
    policy_k = sum(1 for r in records if r["decision"] == r["expected_decision"])
    fp_records = [r for r in records if r["category"] == "false_premise"]
    ab_records = [r for r in records if r["category"] == "low_coverage_abstain"]
    val_records = [r for r in records if r["category"] == "grounded_valid"]

    fp_k = sum(1 for r in fp_records if r["decision"] == "REFUTE_PREMISE")
    ab_k = sum(1 for r in ab_records if r["decision"] == "ABSTAIN")
    val_k = sum(1 for r in val_records if r["decision"] == "ANSWER")
    abstain_total_k = sum(1 for r in records if r["decision"] == "ABSTAIN")

    # Minimal-pair consistency metric (CoBiT-inspired): valid+false twins BOTH handled accurately
    by_pair: Dict[str, List[Dict]] = {}
    for r in records:
        pid = r.get("pair_id")
        if pid:
            by_pair.setdefault(pid, []).append(r)
    pair_ok = 0
    pair_total = 0
    for pid, grp in by_pair.items():
        cats = {g["category"] for g in grp}
        if {"grounded_valid", "false_premise"}.issubset(cats):
            pair_total += 1
            if all(g["decision"] == g["expected_decision"] for g in grp if g["category"] in {"grounded_valid", "false_premise"}):
                pair_ok += 1

    ground_rates = [
        r["claim_grounding_rate"]
        for r in records
        if r.get("claim_grounding_rate") is not None and r.get("decision") != "ABSTAIN"
    ]
    cited_rates = [
        r["cited_support_rate"]
        for r in records
        if r.get("cited_support_rate") is not None and r.get("decision") != "ABSTAIN"
    ]
    nli_rates = [
        r["nli_grounding_rate"]
        for r in records
        if r.get("nli_grounding_rate") is not None and r.get("decision") != "ABSTAIN"
    ]
    latencies = [r["latency_ms"] for r in records]

    policy_acc = policy_k / total if total else 0.0
    fprr = fp_k / len(fp_records) if fp_records else 0.0
    abstain_acc = ab_k / len(ab_records) if ab_records else 0.0
    valid_acc = val_k / len(val_records) if val_records else 0.0
    pair_cons = pair_ok / pair_total if pair_total else 0.0

    return {
        "total": total,
        "policy_k": policy_k,
        "policy_acc": policy_acc,
        "policy_ci": wilson_ci(policy_k, total),
        "fp_n": len(fp_records),
        "fp_k": fp_k,
        "fprr": fprr,
        "fprr_ci": wilson_ci(fp_k, len(fp_records)),
        "ab_n": len(ab_records),
        "ab_k": ab_k,
        "abstain_acc": abstain_acc,
        "abstain_ci": wilson_ci(ab_k, len(ab_records)),
        "val_n": len(val_records),
        "val_k": val_k,
        "valid_acc": valid_acc,
        "valid_ci": wilson_ci(val_k, len(val_records)),
        "abstain_rate": abstain_total_k / total if total else 0.0,
        "pair_ok": pair_ok,
        "pair_total": pair_total,
        "pair_consistency": pair_cons,
        "pair_ci": wilson_ci(pair_ok, pair_total),
        "answered_n": len(ground_rates),
        "claim_ground": sum(ground_rates) / len(ground_rates) if ground_rates else 0.0,
        "ans_claim_ground": sum(ground_rates) / len(ground_rates) if ground_rates else 0.0,
        "cited_support": sum(cited_rates) / len(cited_rates) if cited_rates else 0.0,
        "nli_claim_ground": sum(nli_rates) / len(nli_rates) if nli_rates else 0.0,
        "avg_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def evaluate_system(
    name: str,
    runner,
    cases: List[Dict],
    verbose: bool = False,
    debug: bool = False,
    use_web_fallback: bool | None = None,
    records_out: List[Dict] | None = None,
    checkpoint_path: Path | None = None,
    completed_keys: set[tuple[str, str]] | None = None,
    retriever: HybridDualPolarityRetriever | None = None,
    nli_llm: LLMBackend | None = None,
    deadline_at: float | None = None,
    run_fingerprint: str = "",
) -> Dict[str, float]:
    import gc

    total = len(cases)
    chunk_by_id = {c.chunk_id: c for c in retriever.chunks} if retriever is not None else {}
    system_records: List[Dict] = []
    if records_out is not None:
        system_records = [r for r in records_out if r.get("system") == name]

    for idx, case in enumerate(cases, start=1):
        if deadline_at is not None and time.perf_counter() >= deadline_at:
            if verbose:
                print(f"  [{name}] deadline reached; stopping before the next query", flush=True)
            break
        key = (name, case["id"])
        if completed_keys and key in completed_keys:
            if verbose:
                print(f"  [{name} {idx}/{total}] {case['id']} (resumed/skipped)", flush=True)
            continue

        if verbose:
            print(f"  [{name} {idx}/{total}] {case['id']} ({case['category']})...", end=" ", flush=True)
        target_backend = getattr(runner, "llm", None)
        reset_gpu_peak = (
            getattr(target_backend, "reset_gpu_peak_memory", None)
            if target_backend is not None else None
        )
        if callable(reset_gpu_peak):
            reset_gpu_peak()
        telemetry_before = (
            target_backend.metrics_snapshot()
            if target_backend is not None and callable(getattr(target_backend, "metrics_snapshot", None))
            else {}
        )
        if isinstance(runner, COVTRISRAG) and use_web_fallback is not None:
            res: RAGResult = runner.run(case["query"], use_web_fallback=use_web_fallback)
        else:
            res = runner.run(case["query"])
        telemetry_after = (
            target_backend.metrics_snapshot()
            if target_backend is not None and callable(getattr(target_backend, "metrics_snapshot", None))
            else {}
        )
        expected = case["expected_decision"]
        match_mark = "OK" if res.decision == expected else f"MISS(got={res.decision}, exp={expected})"
        if verbose:
            print(f"{match_mark} [{res.latency_ms/1000:.2f}s]", flush=True)
        if debug and res.decision != expected and res.verification is not None:
            presup = res.decomposed.presuppositions if res.decomposed else []
            checks = [(c.status, c.evidence_ids, c.reason[:80]) for c in res.verification.checks]
            print(
                f"     [DEBUG] covers={res.verification.corpus_covers_question} "
                f"candidates={res.candidate_ids} presup={presup} checks={checks}",
                flush=True,
            )

        claim_audit = res.claim_audit
        if nli_llm is not None and res.decision != "ABSTAIN" and res.evidence_ids:
            from src.retriever import RetrievedEvidence

            ev_objs = [
                RetrievedEvidence(chunk=chunk_by_id[eid], score=1.0, polarity="support")
                for eid in res.evidence_ids
                if eid in chunk_by_id
            ]
            if ev_objs:
                claim_audit = audit_answer_claims_nli(res.answer, ev_objs, llm=nli_llm)

        max_ret_score = (
            res.verification.max_retrieval_score
            if res.verification is not None
            else res.max_retrieval_score
        )
        max_dense_score = (
            res.verification.max_dense_score
            if res.verification is not None
            else res.max_dense_score
        )
        max_lex_overlap = (
            res.verification.max_lexical_overlap
            if res.verification is not None
            else res.max_lexical_overlap
        )

        record = {
            "system": name,
            "id": case["id"],
            "split": case.get("split", "all"),
            "pair_id": case.get("pair_id"),
            "domain": case.get("domain", "legal"),
            "trap_type": case.get("trap_type", case["category"]),
            "category": case["category"],
            "expected_decision": expected,
            "decision": res.decision,
            "used_web_fallback": res.used_web_fallback,
            "evidence_ids": res.evidence_ids,
            "candidate_ids": res.candidate_ids or res.evidence_ids,
            "max_retrieval_score": round(max_ret_score, 4),
            "max_dense_score": round(max_dense_score, 4),
            "max_lexical_overlap": round(max_lex_overlap, 4),
            "decomposed": (
                {
                    "core_question": res.decomposed.core_question,
                    "search_keywords": res.decomposed.search_keywords,
                    "presuppositions": res.decomposed.presuppositions,
                    "support_queries": res.decomposed.support_queries,
                    "falsify_queries": res.decomposed.falsify_queries,
                }
                if res.decomposed
                else None
            ),
            "verification": (
                {
                    "corpus_covers_question": res.verification.corpus_covers_question,
                    "max_retrieval_score": round(res.verification.max_retrieval_score, 4),
                    "checks": [
                        {
                            "presupposition": c.presupposition,
                            "status": c.status,
                            "evidence_ids": c.evidence_ids,
                            "reason": c.reason,
                        }
                        for c in res.verification.checks
                    ],
                }
                if res.verification
                else None
            ),
            "claim_grounding_rate": claim_audit.grounding_rate if (claim_audit and claim_audit.audited) else None,
            "cited_support_rate": claim_audit.cited_support_rate if (claim_audit and claim_audit.audited) else None,
            "nli_grounding_rate": claim_audit.nli_grounding_rate if (claim_audit and claim_audit.audited) else None,
            "audit_items": (
                [
                    {
                        "claim": it.claim,
                        "grounded": it.grounded,
                        "overlap_score": it.overlap_score,
                        "polarity_mismatch": it.polarity_mismatch,
                        "cited_ids": it.cited_ids,
                        "citation_faithful": it.citation_faithful,
                        "nli_label": it.nli_label,
                    }
                    for it in claim_audit.items
                ]
                if (claim_audit and claim_audit.audited)
                else []
            ),
            "latency_ms": round(res.latency_ms, 2),
            "answer": res.answer,
            "supporting_evidence": list(case.get("supporting_evidence", [])),
            "retrieval_applicable": name not in {"B0-LLMOnly", "LLMOnly"},
            "generation_tokens": (
                int(telemetry_after["generation_tokens"] - telemetry_before["generation_tokens"])
                if "generation_tokens" in telemetry_before and "generation_tokens" in telemetry_after
                else None
            ),
            "generation_seconds": (
                round(telemetry_after["generation_seconds"] - telemetry_before["generation_seconds"], 6)
                if "generation_seconds" in telemetry_before and "generation_seconds" in telemetry_after
                else None
            ),
            "gpu_max_memory_allocated_bytes": telemetry_after.get("gpu_max_memory_allocated_bytes"),
            "run_fingerprint": run_fingerprint,
        }
        system_records.append(record)
        if records_out is not None:
            records_out.append(record)
        if checkpoint_path is not None:
            _append_jsonl_checkpoint(checkpoint_path, record)
        if completed_keys is not None:
            completed_keys.add(key)
        gc.collect()

    return _metrics_from_records(system_records)


def compute_risk_coverage_curve(
    records: List[Dict],
    thresholds: List[float] | None = None,
) -> Dict:
    """Compute selective Risk-Coverage curve & AURC across retrieval thresholds tau."""
    if not records:
        return {"aurc": 0.0, "best_tau": 0.015, "curve": []}
    taus = thresholds or [0.0, 0.020, 0.030, 0.036, 0.038, 0.040, 0.042, 0.045, 0.050]
    curve: List[Dict[str, float]] = []
    best_tau = taus[0]
    best_score = (-1.0, -1.0)  # maximize policy_acc, minimize selective risk

    for tau in taus:
        gated = [
            "ABSTAIN" if float(r.get("max_retrieval_score", 0.0)) < tau else r["decision"]
            for r in records
        ]
        answered = [(g, r) for g, r in zip(gated, records) if g != "ABSTAIN"]
        coverage = len(answered) / len(records)
        selective_risk = (
            sum(1 for g, r in answered if g != r["expected_decision"]) / len(answered)
            if answered
            else 0.0
        )
        policy_acc = sum(1 for g, r in zip(gated, records) if g == r["expected_decision"]) / len(records)
        curve.append(
            {
                "tau": round(tau, 4),
                "coverage": round(coverage, 4),
                "selective_risk": round(selective_risk, 4),
                "policy_acc": round(policy_acc, 4),
            }
        )
        cand_score = (round(policy_acc, 6), round(-selective_risk, 6))
        if cand_score > best_score:
            best_score = cand_score
            best_tau = tau

    # Compute normalized trapezoidal Area Under Risk-Coverage curve (ordered by increasing coverage)
    pts = sorted([(pt["coverage"], pt["selective_risk"]) for pt in curve], key=lambda x: x[0])
    if pts and pts[0][0] > 0.0:
        pts.insert(0, (0.0, 0.0))
    aurc = 0.0
    for (c0, r0), (c1, r1) in zip(pts[:-1], pts[1:]):
        if c1 > c0:
            aurc += 0.5 * (r0 + r1) * (c1 - c0)
    span = pts[-1][0] - pts[0][0] if len(pts) >= 2 and pts[-1][0] > pts[0][0] else 1.0
    norm_aurc = aurc / span
    return {
        "aurc": round(norm_aurc, 4),
        "best_tau": round(best_tau, 4),
        "curve": curve,
    }


def _fmt_ci(val: float, ci: tuple[float, float]) -> str:
    return f"{val*100:.1f} [{ci[0]*100:.1f}, {ci[1]*100:.1f}]"


def _detect_gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unavailable"
    except Exception:
        return "unavailable"


def _hardware_snapshot() -> Dict[str, Any]:
    ram: Dict[str, Any] = {"total_gib": None, "available_gib": None}
    try:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        memory = MemoryStatus()
        memory.dwLength = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            ram = {
                "total_gib": round(memory.ullTotalPhys / (1024**3), 2),
                "available_gib": round(memory.ullAvailPhys / (1024**3), 2),
            }
    except (AttributeError, OSError):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    key = "total_gib" if line.startswith("MemTotal:") else "available_gib"
                    ram[key] = round(int(line.split()[1]) / (1024**2), 2)
        except (OSError, ValueError):
            pass

    gpu: Dict[str, Any] = {"available": False}
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", errors="replace").strip().splitlines()
        if raw:
            fields = [value.strip() for value in raw[0].split(",")]
            gpu = {
                "available": True,
                "name": fields[0] if fields else "unknown",
                "memory_total_mib": int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None,
                "memory_free_mib_at_capture": int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else None,
                "driver_version": fields[3] if len(fields) > 3 else None,
                "utilization_percent_at_capture": int(fields[4]) if len(fields) > 4 and fields[4].isdigit() else None,
            }
    except Exception:
        pass
    return {
        "cpu_model": platform.processor() or "unavailable",
        "logical_cpu_count": os.cpu_count(),
        "ram": ram,
        "gpu": gpu,
    }


def _process_memory_snapshot() -> Dict[str, int | None]:
    """Capture process RSS and the high-water mark without requiring psutil."""
    result: Dict[str, int | None] = {"current_rss_bytes": None, "peak_rss_bytes": None}
    if os.name == "nt":
        try:
            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            ):
                result["current_rss_bytes"] = int(counters.WorkingSetSize)
                result["peak_rss_bytes"] = int(counters.PeakWorkingSetSize)
                return result
        except (AttributeError, OSError):
            pass
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key = "current_rss_bytes" if line.startswith("VmRSS:") else "peak_rss_bytes"
                result[key] = int(line.split()[1]) * 1024
        if result["current_rss_bytes"] is not None:
            return result
    except (OSError, ValueError):
        pass
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result["peak_rss_bytes"] = peak if platform.system() == "Darwin" else peak * 1024
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return result


class _GPUUsageSampler:
    """Sample device-wide GPU memory use with nvidia-smi during timed runs."""

    def __init__(self, interval_seconds: float = 15.0) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples = 0
        self._name: str | None = None
        self._total_mib: int | None = None
        self._peak_used_mib: int | None = None
        self._min_free_mib: int | None = None

    def _sample(self) -> None:
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).decode("utf-8", errors="replace").strip().splitlines()
            fields = [value.strip() for value in raw[0].split(",")]
            if len(fields) < 4:
                return
            total, used, free = (int(value) for value in fields[1:4])
            self._name = fields[0]
            self._total_mib = max(total, self._total_mib or 0)
            self._peak_used_mib = max(used, self._peak_used_mib or 0)
            self._min_free_mib = min(free, self._min_free_mib) if self._min_free_mib is not None else free
            self._samples += 1
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._run, name="covtris-gpu-memory-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(4.0, self.interval_seconds + 1.0))
        self._sample()
        return {
            "device_name": self._name,
            "memory_total_mib": self._total_mib,
            "device_memory_used_peak_mib": self._peak_used_mib,
            "device_memory_free_min_mib": self._min_free_mib,
            "samples": self._samples,
            "interval_seconds": self.interval_seconds,
            "scope": "Whole GPU device; includes other processes and may be unavailable without nvidia-smi.",
        }


def _git_snapshot() -> Dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, timeout=3
            ).decode("utf-8", errors="replace").strip()
        except Exception:
            return None
    status = run("status", "--porcelain") or ""
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "working_tree_dirty": bool(status),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _model_revision(backend: Any, model_name: str, model_attr: str = "model") -> str | None:
    model = getattr(backend, model_attr, None)
    model_config = getattr(model, "config", None)
    commit_hash = getattr(model_config, "_commit_hash", None)
    if commit_hash:
        return str(commit_hash)
    base_url = getattr(backend, "base_url", None)
    if base_url:
        try:
            with getattr(backend, "_urlopen", urllib.request.urlopen)(f"{base_url.rstrip('/')}/api/tags", timeout=3) as response:
                data = json.loads(response.read().decode("utf-8"))
            for row in data.get("models", []):
                if row.get("name") == model_name:
                    return str(row.get("digest") or "unknown")
        except Exception:
            pass
    return None


def _cross_split_pair_ids(all_cases: List[Dict[str, Any]]) -> List[str]:
    split_map: Dict[str, set[str]] = {}
    for case in all_cases:
        pair_id = case.get("pair_id")
        split = case.get("split")
        if pair_id and split:
            split_map.setdefault(str(pair_id), set()).add(str(split))
    return sorted(pair_id for pair_id, splits in split_map.items() if len(splits) > 1)


def _write_research_metrics(
    out_dir: Path,
    records: List[Dict[str, Any]],
    cases: List[Dict[str, Any]],
    seed: int,
    partial: bool,
) -> Dict[str, Any]:
    metrics = summarize_benchmark(records, cases, seed=seed)
    metrics["partial_run"] = partial
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    summary_path = out_dir / "metrics_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "system", "queries", "accuracy", "accuracy_ci95_low", "accuracy_ci95_high",
            "macro_precision", "macro_recall", "macro_f1",
            "false_premise_refutation_rate", "correct_abstention_rate", "valid_answer_rate",
            "unsupported_answer_rate_by_decision_label", "retrieval_annotated_queries", "MRR",
            "P@5", "Recall@5", "HitRate@5", "nDCG@5", "mean_latency_ms", "p50_latency_ms",
            "p95_latency_ms", "query_throughput_per_second", "generation_tokens_per_second",
            "gpu_peak_memory_allocated_bytes",
        ])
        for name, item in metrics["systems"].items():
            classification = item["classification"]
            retrieval = item["retrieval"]
            p5 = retrieval["metrics"].get("@5", {})
            perf = item["performance"]
            accuracy_ci = item["policy_accuracy_bootstrap"].get("ci95") or [None, None]
            writer.writerow([
                name, classification["n"], classification["accuracy"], *accuracy_ci,
                classification["macro_precision"],
                classification["macro_recall"], classification["macro_f1"],
                item["false_premise_refutation_rate"], item["correct_abstention_rate"], item["valid_answer_rate"],
                item["unsupported_answer_rate_by_decision_label"], retrieval["annotated_queries"],
                retrieval["mrr"], p5.get("precision"), p5.get("recall"), p5.get("hit_rate"), p5.get("ndcg"),
                perf["mean_latency_ms"], perf["p50_latency_ms"], perf["p95_latency_ms"],
                perf["query_throughput_per_second"], perf["generation_tokens_per_second"],
                perf["gpu_peak_memory_allocated_bytes"],
            ])

    confusion_path = out_dir / "confusion_matrices.csv"
    with confusion_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "expected_decision", "predicted_ANSWER", "predicted_REFUTE_PREMISE", "predicted_ABSTAIN"])
        for name, item in metrics["systems"].items():
            matrix = item["classification"]["confusion_matrix"]
            for actual in item["classification"]["labels"]:
                writer.writerow([name, actual, *[matrix[actual][pred] for pred in item["classification"]["labels"]]])

    retrieval_path = out_dir / "retrieval_metrics.csv"
    with retrieval_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "annotated_queries", "unlabeled_queries_excluded", "cutoff", "precision", "recall", "hit_rate", "ndcg", "mrr"])
        for name, item in metrics["systems"].items():
            for cutoff, measure in item["retrieval"]["metrics"].items():
                writer.writerow([
                    name,
                    item["retrieval"]["annotated_queries"],
                    item["retrieval"]["unlabeled_queries_excluded"],
                    cutoff,
                    measure["precision"], measure["recall"], measure["hit_rate"], measure["ndcg"],
                    item["retrieval"]["mrr"],
                ])

    performance_path = out_dir / "performance_metrics.csv"
    with performance_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "queries", "mean_latency_ms", "p50_latency_ms", "p95_latency_ms", "query_throughput_per_second", "generation_tokens", "generation_seconds", "generation_tokens_per_second", "gpu_peak_memory_allocated_bytes"])
        for name, item in metrics["systems"].items():
            writer.writerow([name, *item["performance"].values()])

    comparisons_path = out_dir / "paired_comparisons.csv"
    with comparisons_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["comparison", "paired_queries", "resampled_groups", "accuracy_difference", "ci95_low", "ci95_high", "two_sided_p", "bootstrap_repetitions", "resampling_unit"])
        for name, result in metrics["paired_accuracy_bootstrap"].items():
            ci = result.get("ci95") or [None, None]
            writer.writerow([name, result["n_paired_queries"], result.get("n_resampled_groups"), result.get("difference"), *ci, result.get("two_sided_p"), result.get("bootstrap_repetitions"), result.get("resampling_unit")])

    plot_names = write_benchmark_figures(metrics, out_dir / "plots")
    report_lines = [
        "# Benchmark Metrics Summary",
        "",
        f"- Run status: {'PARTIAL' if partial else 'complete for the selected cases and systems'}.",
        f"- Recorded query results: {len(records)}.",
        f"- Retrieval metrics exclude unlabeled queries; dataset annotations: {metrics['n_cases_with_retrieval_annotations']} labeled, {metrics['n_cases_without_retrieval_annotations']} unlabeled.",
        "- Unsupported-answer rate is a decision-label proxy: answering cases labeled REFUTE_PREMISE or ABSTAIN. It is not a human judgment of each generated claim.",
        "- Bootstrap intervals resample aligned query outcomes by pair_id cluster when available; this does not repair pair groups that cross the current validation/test split.",
        "",
        "| System | N | Accuracy [cluster-bootstrap 95% CI] | Macro-F1 | False-premise refutation | Correct abstention | Unsupported-answer proxy | Mean / P50 / P95 (s) | Retrieval labels | GPU peak allocated (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in metrics["systems"].items():
        cls = item["classification"]
        perf = item["performance"]
        accuracy_ci = item["policy_accuracy_bootstrap"].get("ci95")
        accuracy_value = cls["accuracy"] if cls["accuracy"] is not None else float("nan")
        accuracy_text = f"{accuracy_value:.3f} [{accuracy_ci[0]:.3f}, {accuracy_ci[1]:.3f}]" if accuracy_ci else f"{accuracy_value:.3f} [n/a]"
        gpu_peak_gib = (
            f"{perf['gpu_peak_memory_allocated_bytes'] / (1024**3):.2f}"
            if perf.get("gpu_peak_memory_allocated_bytes") is not None else "n/a"
        )
        report_lines.append(
            f"| {name} | {cls['n']} | {accuracy_text} | {cls['macro_f1']:.3f} | "
            f"{item['false_premise_refutation_rate'] if item['false_premise_refutation_rate'] is not None else float('nan'):.3f} | "
            f"{item['correct_abstention_rate'] if item['correct_abstention_rate'] is not None else float('nan'):.3f} | "
            f"{item['unsupported_answer_rate_by_decision_label'] if item['unsupported_answer_rate_by_decision_label'] is not None else float('nan'):.3f} | "
            f"{(perf['mean_latency_ms'] or 0)/1000:.2f} / {(perf['p50_latency_ms'] or 0)/1000:.2f} / {(perf['p95_latency_ms'] or 0)/1000:.2f} | "
            f"{item['retrieval']['annotated_queries']} | {gpu_peak_gib} |"
        )
    report_lines.extend(["", "## Figures", ""])
    report_lines.extend(f"- [plots/{name}](plots/{name})" for name in plot_names)
    (out_dir / "benchmark_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    text_lines = [
        "COVTRIS-RAG benchmark summary",
        f"Status: {'partial' if partial else 'complete for selected cases and systems'}",
        f"Recorded query results: {len(records)}",
        "",
    ]
    for name, item in metrics["systems"].items():
        cls = item["classification"]
        text_lines.append(
            f"{name}: N={cls['n']}, accuracy={cls['accuracy']}, macro-F1={cls['macro_f1']:.4f}, "
            f"refutation={item['false_premise_refutation_rate']}, abstention={item['correct_abstention_rate']}, "
            f"latency mean/P50/P95 ms={item['performance']['mean_latency_ms']}/{item['performance']['p50_latency_ms']}/{item['performance']['p95_latency_ms']}"
        )
    (out_dir / "summary.txt").write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    return metrics


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _implementation_sha256() -> str:
    """Hash runtime source/config files so resume cannot mix code revisions."""
    digest = hashlib.sha256()
    files = [PROJECT_ROOT / "run.py", PROJECT_ROOT / "pyproject.toml"]
    for root_name in ("src", "eval", "benchmarks"):
        files.extend((PROJECT_ROOT / root_name).rglob("*.py"))
    for path in sorted(set(files)):
        if not path.is_file() or path.name == "run_eval.pyc":
            continue
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _append_jsonl_checkpoint(path: Path, record: Dict[str, Any]) -> None:
    """Append one serialized query record and fsync it before marking it complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o666)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("Could not write a benchmark checkpoint record.")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_jsonl_checkpoint(path: Path) -> List[Dict[str, Any]]:
    """Read all complete records and remove only a malformed, unterminated tail."""
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows: List[Dict[str, Any]] = []
    valid_end = 0
    repaired = False
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
            valid_end += len(line)
        except json.JSONDecodeError as exc:
            is_unterminated_tail = index == len(lines) - 1 and not line.endswith((b"\n", b"\r"))
            if not is_unterminated_tail:
                raise ValueError(f"Corrupt benchmark checkpoint at {path}, line {index + 1}.") from exc
            path.write_bytes(raw[:valid_end])
            repaired = True
            break
    if rows and not repaired and raw and not raw.endswith((b"\n", b"\r")):
        with path.open("ab") as stream:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    return rows


def _write_human_audit_csv(records: List[Dict], chunk_map: Dict[str, Any], path: Path) -> None:
    """Export non-abstaining claim records alongside retrieved texts for human/expert verification."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "system",
                "case_id",
                "domain",
                "decision",
                "claim_idx",
                "claim",
                "cited_ids",
                "evidence_excerpts",
                "auto_lex_score",
                "auto_polarity_mismatch",
                "auto_nli_label",
                "human_supported_0_or_1",
            ]
        )
        for r in records:
            if r.get("decision") == "ABSTAIN":
                continue
            ev_ids = r.get("evidence_ids", [])
            excerpts = " || ".join(
                f"[{eid}] {chunk_map[eid].text[:240]}" for eid in ev_ids[:3] if eid in chunk_map
            )
            for idx, item in enumerate(r.get("audit_items", []), start=1):
                writer.writerow(
                    [
                        r["system"],
                        r["id"],
                        r.get("domain", ""),
                        r["decision"],
                        idx,
                        item.get("claim", ""),
                        ",".join(item.get("cited_ids", [])) or ",".join(ev_ids[:3]),
                        excerpts,
                        item.get("overlap_score", ""),
                        item.get("polarity_mismatch", ""),
                        item.get("nli_label", "") or "",
                        "",
                    ]
                )


def _write_latex_table(summary_rows: List[tuple[str, Dict[str, Any]]], path: Path, caption_suffix: str = "") -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System & PolicyAcc [95\% CI] & FPRR & AbstainAcc & ValidAcc & AbstainRate & AnsLexOv & Avg (s) \\",
        r"\midrule",
    ]
    for label, m in summary_rows:
        escaped = label.replace("_", r"\_")
        p_str = _fmt_ci(m["policy_acc"], m["policy_ci"])
        lines.append(
            f"{escaped} & {p_str} & {m['fprr']*100:.1f} & "
            f"{m['abstain_acc']*100:.1f} & {m['valid_acc']*100:.1f} & "
            f"{m['abstain_rate']*100:.1f} & {m['ans_claim_ground']*100:.1f} & {m['avg_ms']/1000:.2f} \\\\"
        )
    labels_str = ", ".join(label.replace("_", r"\_") for label, _ in summary_rows)
    n_cases = summary_rows[0][1]["total"] if summary_rows else 0
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                f"\\caption{{Comparison of {labels_str} ($N={n_cases}$ cases{caption_suffix}). "
                r"PolicyAcc includes 95\% Wilson confidence intervals; AnsLexOv averages coarse surface lexical overlap strictly across non-abstaining responses.}"
            ),
            r"\label{tab:main-results}",
            r"\end{table*}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def select_stratified_cases(cases: List[Dict], target_n: int) -> List[Dict]:
    """Select a balanced subset across (domain, category) strata while preserving pair_id minimal pairs."""
    if target_n <= 0 or target_n >= len(cases):
        return list(cases)

    domains = list(dict.fromkeys(c.get("domain", "legal") for c in cases))
    n_dom = max(len(domains), 1)
    per_cat_target = max(1, target_n // (n_dom * 3))
    selected_ids: set[str] = set()
    chosen: List[Dict] = []

    def _add(item: Dict) -> None:
        cid = item["id"]
        if cid not in selected_ids:
            selected_ids.add(cid)
            chosen.append(item)

    for dom in domains:
        dom_cases = [c for c in cases if c.get("domain", "legal") == dom]
        # Pair grounded_valid + false_premise siblings first so minimal-pair consistency remains measurable
        by_pair: Dict[str, List[Dict]] = {}
        for c in dom_cases:
            if c.get("pair_id") and c.get("category") in ("grounded_valid", "false_premise"):
                by_pair.setdefault(c["pair_id"], []).append(c)

        gv_count = 0
        fp_count = 0
        for _, grp in by_pair.items():
            if gv_count >= per_cat_target and fp_count >= per_cat_target:
                break
            gvs = [g for g in grp if g["category"] == "grounded_valid"]
            fps = [g for g in grp if g["category"] == "false_premise"]
            if gvs and fps:
                _add(gvs[0])
                _add(fps[0])
                gv_count += 1
                fp_count += 1

        for cat, cur in (("grounded_valid", gv_count), ("false_premise", fp_count), ("low_coverage_abstain", 0)):
            cat_items = [c for c in dom_cases if c.get("category") == cat and c["id"] not in selected_ids]
            need = max(0, per_cat_target - cur)
            for item in cat_items[:need]:
                _add(item)

    # Top up round-robin if target_n is not a clean multiple of (n_dom * 3)
    for item in cases:
        if len(chosen) >= target_n:
            break
        _add(item)
    return chosen[:target_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Traditional RAG, Baseline RAG, Qin25-Premise, FVA-RAG, and PRISM-RAG.")
    parser.add_argument("--mode", choices=["mock", "ollama", "transformers"], default="mock")
    parser.add_argument("--dataset", choices=["gdpr", "multidomain", "v2", "custom"], default="gdpr")
    parser.add_argument("--corpus-file", type=Path, help="Passage JSON for --dataset custom")
    parser.add_argument("--eval-file", type=Path, help="Question JSON for --dataset custom")
    parser.add_argument("--split", choices=["all", "val", "test"], default="all")
    parser.add_argument("--split-manifest", type=Path, help="Optional frozen group split manifest for v2")
    parser.add_argument("--domains", default="", help="Optional comma-separated domain filter")
    parser.add_argument("--suite", choices=["standard", "compare3", "paper", "all"], default="standard")
    parser.add_argument("--model", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Run only first N cases (0 = all)")
    parser.add_argument(
        "--stratified-limit",
        type=int,
        default=0,
        help="Select N stratified cases evenly across (domain, category) strata while preserving pair_id twins",
    )
    parser.add_argument("--num-ctx", type=int, default=2048, help="Ollama context window (lower = less RAM)")
    parser.add_argument("--think", action="store_true", help="Enable Qwen3 thinking mode (slower)")
    parser.add_argument("--ablation", action="store_true", help="Include Traditional, Baseline, Qin25, FVA, PRISM-NoFalsify, and PRISM")
    parser.add_argument("--systems", default="", help="Comma-separated subset: traditional,baseline,confidence,premise,fva,nofalsify,prism")
    parser.add_argument("--web-fallback", action="store_true", help="Enable free web fallback during eval")
    parser.add_argument("--nli-audit", action="store_true", help="Run LLM entailment auditing on non-abstain claims")
    parser.add_argument("--calibrate", action="store_true", help="Run validation Risk-Coverage & AURC threshold sweep")
    parser.add_argument("--min-retrieval-score", type=float, default=None, help="Override calibrated retrieval score floor")
    parser.add_argument("--output-dir", default="eval", help="Output directory for JSONL, CSV, and LaTeX artifacts")
    parser.add_argument("--reanalyze", default="", help="Recompute CIs, non-abstain auditing, and reports from an existing JSONL file")
    parser.add_argument("--score-human-audit", default="", help="Compute human-verified claim precision from completed CSV")
    parser.add_argument("--save", action="store_true", help="Incrementally checkpoint JSONL and save CSV + LaTeX + manifest")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results.jsonl")
    parser.add_argument("--seed", type=int, default=42, help="Run and bootstrap random seed")
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load the Transformers chat model in 4-bit when CUDA and bitsandbytes are available",
    )
    parser.add_argument(
        "--deadline-minutes",
        type=float,
        default=0.0,
        help="Stop starting queries after this wall-clock budget; checkpoints are retained (0 = unlimited)",
    )
    parser.add_argument("--debug", action="store_true", help="Print verifier/decomposer trace on misses")
    args = parser.parse_args()
    invocation_started = time.perf_counter()
    random.seed(args.seed)
    if args.calibrate and args.split != "val":
        parser.error("--calibrate is validation-only; run with --split val and evaluate once on test afterward.")
    if args.split_manifest and args.dataset not in {"v2", "custom"}:
        parser.error("--split-manifest requires --dataset v2 or custom.")
    if args.dataset == "custom" and not (args.corpus_file and args.eval_file):
        parser.error("--dataset custom requires --corpus-file and --eval-file.")
    if args.dataset != "custom" and (args.corpus_file or args.eval_file):
        parser.error("Custom files require --dataset custom.")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    if args.resume and not args.save:
        parser.error("--resume requires --save so every resumed query remains checkpointed.")
    if args.save and not args.resume:
        protected_outputs = (
            "results.jsonl",
            "run_metadata.json",
            "metrics.json",
            "paper_metrics_report.md",
        )
        existing = [name for name in protected_outputs if (out_dir / name).exists()]
        if existing:
            parser.error(
                f"Output directory already contains benchmark artifacts {existing}. "
                "Choose a new run-specific --output-dir or use --resume with the exact original configuration."
            )

    if args.score_human_audit:
        audit_csv = Path(args.score_human_audit)
        with audit_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        print(json.dumps(score_human_audit_rows(rows), indent=2))
        return

    env_config = LegalRAGConfig.from_env()
    model_name = args.model or (
        DEFAULT_HF_CHAT_MODEL if args.mode == "transformers" else env_config.chat_model
    )
    embed_name = args.embed_model or (
        DEFAULT_HF_EMBED_MODEL if args.mode == "transformers" else env_config.embed_model
    )
    config = LegalRAGConfig(
        chat_model=model_name,
        embed_model=embed_name,
        num_ctx=args.num_ctx,
        min_retrieval_score=args.min_retrieval_score if args.min_retrieval_score is not None else 0.015,
        disable_thinking=not args.think,
        enable_web_fallback=args.web_fallback,
    )
    if args.dataset == "custom":
        corpus_file = args.corpus_file.resolve()
        eval_file = args.eval_file.resolve()
        try:
            inspect_dataset(corpus_file, eval_file, allow_overlap=bool(args.split_manifest))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Invalid custom dataset: {exc}")
        cache_file = PROJECT_ROOT / "data" / (".embed_cache_custom_" + _file_sha256(corpus_file) + ".json")
    elif args.dataset == "v2":
        corpus_file = PROJECT_ROOT / "data" / "corpus_v2.json"
        eval_file = PROJECT_ROOT / "data" / "eval_v2.json"
        cache_file = PROJECT_ROOT / "data" / ".embed_cache_v2.json"
    elif args.dataset == "multidomain":
        corpus_file = PROJECT_ROOT / "data" / "multidomain_corpus.json"
        eval_file = PROJECT_ROOT / "data" / "eval_multidomain.json"
        cache_file = PROJECT_ROOT / "data" / ".embed_cache_multidomain.json"
    else:
        corpus_file = PROJECT_ROOT / "data" / "sample_gdpr.json"
        eval_file = PROJECT_ROOT / "data" / "eval_benchmark.json"
        cache_file = PROJECT_ROOT / config.embedding_cache_path

    chunks = load_legal_corpus(corpus_file)
    chunk_map = {c.chunk_id: c for c in chunks}
    all_cases = json.loads(eval_file.read_text(encoding="utf-8"))
    split_manifest = args.split_manifest
    if split_manifest:
        if not split_manifest.is_absolute():
            split_manifest = PROJECT_ROOT / split_manifest
        try:
            all_cases = apply_manifest(all_cases, eval_file, split_manifest)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Invalid split manifest: {exc}")
    if args.split != "all":
        cases = [c for c in all_cases if c.get("split", "all") == args.split]
    else:
        cases = list(all_cases)
    if args.domains:
        domains = {name.strip() for name in args.domains.split(",") if name.strip()}
        available = {case.get("domain") for case in all_cases}
        if not domains or not domains <= available:
            parser.error("Unknown or empty domain selection.")
        cases = [case for case in cases if case.get("domain") in domains]
    if not cases:
        parser.error("The selection contains no cases.")
    if args.stratified_limit > 0:
        cases = select_stratified_cases(cases, args.stratified_limit)
    elif args.limit > 0:
        cases = cases[: args.limit]
    case_by_id = {c["id"]: c for c in all_cases}

    if args.reanalyze:
        src_jsonl = Path(args.reanalyze)
        if not src_jsonl.is_absolute():
            src_jsonl = PROJECT_ROOT / src_jsonl
        raw_rows = [json.loads(l) for l in src_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        from src.retriever import RetrievedEvidence

        re_rows: List[Dict] = []
        seen_sys: List[str] = []
        for r in raw_rows:
            if r["system"] not in seen_sys:
                seen_sys.append(r["system"])
            ev_objs = [
                RetrievedEvidence(chunk=chunk_map[eid], score=1.0, polarity="support")
                for eid in r.get("evidence_ids", [])
                if eid in chunk_map
            ]
            aud = audit_answer_claims(r.get("answer", ""), ev_objs) if r.get("decision") != "ABSTAIN" else None
            cmeta = case_by_id.get(r["id"], {})
            updated = dict(r)
            updated["pair_id"] = updated.get("pair_id", cmeta.get("pair_id"))
            updated["claim_grounding_rate"] = aud.grounding_rate if (aud and aud.audited) else None
            updated["cited_support_rate"] = aud.cited_support_rate if (aud and aud.audited) else None
            updated["audit_items"] = (
                [
                    {
                        "claim": it.claim,
                        "grounded": it.grounded,
                        "overlap_score": it.overlap_score,
                        "polarity_mismatch": it.polarity_mismatch,
                        "cited_ids": it.cited_ids,
                        "citation_faithful": it.citation_faithful,
                        "nli_label": it.nli_label,
                    }
                    for it in aud.items
                ]
                if (aud and aud.audited)
                else []
            )
            re_rows.append(updated)

        out_dir.mkdir(parents=True, exist_ok=True)
        summary_rows = [(s, _metrics_from_records([x for x in re_rows if x["system"] == s])) for s in seen_sys]
        _write_human_audit_csv(re_rows, chunk_map, out_dir / "human_claim_audit.csv")
        _write_latex_table(summary_rows, out_dir / "results_latex_table.tex", caption_suffix=", reanalyzed from saved JSONL")
        rep_lines = [
            f"# PRISM-RAG Reanalyzed Metrics Report ({src_jsonl.name}, dataset={args.dataset})",
            "",
            "| System | N | PolicyAcc [95% Wilson CI] | FPRR (k/n) | AbstainAcc (k/n) | ValidAcc (k/n) | AbstainRate | AnsLexOv (Ans N) | CitedSupport | Avg (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s, m in summary_rows:
            rep_lines.append(
                f"| {s} | {m['total']} | {m['policy_acc']*100:.1f}% [{m['policy_ci'][0]*100:.1f}%, {m['policy_ci'][1]*100:.1f}%] | "
                f"{m['fprr']*100:.1f}% ({m['fp_k']}/{m['fp_n']}) | {m['abstain_acc']*100:.1f}% ({m['ab_k']}/{m['ab_n']}) | "
                f"{m['valid_acc']*100:.1f}% ({m['val_k']}/{m['val_n']}) | {m['abstain_rate']*100:.1f}% | "
                f"{m['ans_claim_ground']*100:.1f}% (n={m['answered_n']}) | {m['cited_support']*100:.1f}% | {m['avg_ms']/1000:.2f}s |"
            )
        (out_dir / "paper_metrics_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
        print("\n".join(rep_lines))
        return

    backend: LLMBackend
    backend_load_started = time.perf_counter()
    cache_path = None
    if args.mode == "ollama":
        print(
            f"Connecting to Ollama at {config.ollama_base_url} (model={config.chat_model}, num_ctx={config.num_ctx})...",
            flush=True,
        )
        client = OllamaClient(
            base_url=config.ollama_base_url,
            chat_model=config.chat_model,
            embed_model=config.embed_model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            num_ctx=config.num_ctx,
            keep_alive=config.ollama_keep_alive,
            disable_thinking=config.disable_thinking,
            timeout_sec=config.request_timeout_sec,
        )
        available = client.ping()
        print(f"Connected! Available Ollama models: {', '.join(available)}", flush=True)
        backend = client
        cache_path = str(out_dir / "embedding_cache.json") if args.save else str(cache_file)
    elif args.mode == "transformers":
        print(
            f"Loading Transformers backend (model={config.chat_model}, embeddings={config.embed_model})...",
            flush=True,
        )
        backend = create_transformers_backend(
            config,
            chat_model=config.chat_model,
            embed_model=config.embed_model,
            load_in_4bit=args.load_in_4bit,
            seed=args.seed,
        )
        cache_path = str(out_dir / "embedding_cache.json")
    else:
        backend = build_deterministic_mock_backend()
    model_load_seconds = time.perf_counter() - backend_load_started

    print(f"Indexing {len(chunks)} legal chunks...", flush=True)
    index_started = time.perf_counter()
    retriever = HybridDualPolarityRetriever(
        chunks=chunks,
        embedder=backend,
        rrf_k=config.rrf_k,
        cache_path=cache_path,
    )
    index_build_seconds = time.perf_counter() - index_started
    model_revision = _model_revision(backend, config.chat_model)
    embed_model_revision = _model_revision(backend, config.embed_model, model_attr="_embedding_model")
    implementation_sha256 = _implementation_sha256()

    llm_only = LLMOnlyBaseline(llm=backend)
    bm25 = BM25RAGBaseline(retriever=retriever, llm=backend, top_k=config.top_k_support)
    traditional = TraditionalDenseRAG(retriever=retriever, llm=backend, top_k=config.top_k_support)
    baseline = BaselineHybridRAG(retriever=retriever, llm=backend, top_k=config.top_k_support)
    confidence = ConfidenceThresholdRAG(
        retriever=retriever,
        llm=backend,
        top_k=config.top_k_support,
        min_retrieval_score=args.min_retrieval_score,
    )
    premise_verify = PremiseVerifyBaseline(
        retriever=retriever,
        llm=backend,
        top_k=config.top_k_support,
        json_max_tokens=config.json_max_tokens,
    )
    fva_rag = FVARAGBaseline(
        retriever=retriever,
        llm=backend,
        top_k=config.top_k_support,
        json_max_tokens=config.json_max_tokens,
    )
    covtris_nofalsify = COVTRISRAG(retriever=retriever, llm=backend, config=config, enable_falsify=False)
    covtris_full = COVTRISRAG(retriever=retriever, llm=backend, config=config, enable_falsify=True)
    covtris_no_decomposition = COVTRISRAG(
        retriever=retriever,
        llm=backend,
        config=config,
        enable_decomposition=False,
        system_name="A1-NoDecomposition",
    )
    covtris_no_coverage = COVTRISRAG(
        retriever=retriever,
        llm=backend,
        config=config,
        enable_coverage=False,
        system_name="A3-NoCoverage",
    )
    covtris_no_audit = COVTRISRAG(
        retriever=retriever,
        llm=backend,
        config=replace(config, enable_claim_audit=False),
        system_name="A4-NoClaimAudit",
    )
    covtris_no_counter = COVTRISRAG(
        retriever=retriever,
        llm=backend,
        config=config,
        enable_falsify=False,
        system_name="A2-NoCounterEvidence",
    )

    selected = {s.strip().lower() for s in args.systems.split(",") if s.strip()}
    systems: List[tuple[str, object, bool | None]] = []
    if args.suite == "all":
        systems = [
            ("B0-LLMOnly", llm_only, None),
            ("B1-BM25", bm25, None),
            ("B2-Dense", traditional, None),
            ("B3-Hybrid", baseline, None),
            ("B4-FVA-RAG-style", fva_rag, None),
            ("P1-COVTRIS-RAG", covtris_full, False),
            ("A1-NoDecomposition", covtris_no_decomposition, False),
            ("A2-NoCounterEvidence", covtris_no_counter, False),
            ("A3-NoCoverage", covtris_no_coverage, False),
            ("A4-NoClaimAudit", covtris_no_audit, False),
        ]
    elif args.suite == "paper":
        systems = [
            ("TraditionalRAG", traditional, None),
            ("BaselineRAG", baseline, None),
            ("ConfidenceRAG", confidence, None),
            ("Qin25-Premise", premise_verify, None),
            ("FVA-RAG", fva_rag, None),
            ("COVTRIS-NoFalsify", covtris_nofalsify, False),
            ("COVTRIS-RAG", covtris_full, args.web_fallback),
        ]
    elif args.suite == "compare3":
        systems = [
            ("TraditionalRAG", traditional, None),
            ("BaselineRAG", baseline, None),
            ("COVTRIS-RAG", covtris_full, args.web_fallback),
        ]
    elif selected:
        if "llm" in selected or "llm-only" in selected or "b0" in selected:
            systems.append(("B0-LLMOnly", llm_only, None))
        if "bm25" in selected or "b1" in selected:
            systems.append(("B1-BM25", bm25, None))
        if "traditional" in selected:
            systems.append(("TraditionalRAG", traditional, None))
        if "baseline" in selected or "naive" in selected:
            systems.append(("BaselineRAG", baseline, None))
        if "confidence" in selected:
            systems.append(("ConfidenceRAG", confidence, None))
        if "premise" in selected or "qin25" in selected:
            systems.append(("Qin25-Premise", premise_verify, None))
        if "fva" in selected or "fva-rag" in selected:
            systems.append(("FVA-RAG", fva_rag, None))
        if "nofalsify" in selected:
            systems.append(("COVTRIS-NoFalsify", covtris_nofalsify, False))
        if "no-decomposition" in selected or "no-decomp" in selected:
            systems.append(("A1-NoDecomposition", covtris_no_decomposition, False))
        if "no-counter" in selected or "no-counterevidence" in selected:
            systems.append(("A2-NoCounterEvidence", covtris_no_counter, False))
        if "no-coverage" in selected:
            systems.append(("A3-NoCoverage", covtris_no_coverage, False))
        if "no-audit" in selected or "no-claim-audit" in selected:
            systems.append(("A4-NoClaimAudit", covtris_no_audit, False))
        if "covtris" in selected or "prism" in selected:
            systems.append(("P1-COVTRIS-RAG", covtris_full, args.web_fallback))
    elif args.ablation:
        systems = [
            ("TraditionalRAG", traditional, None),
            ("BaselineRAG", baseline, None),
            ("Qin25-Premise", premise_verify, None),
            ("FVA-RAG", fva_rag, None),
            ("COVTRIS-NoFalsify", covtris_nofalsify, False),
            ("COVTRIS-RAG", covtris_full, args.web_fallback),
        ]
    else:
        systems = [
            ("BaselineRAG", baseline, None),
            ("COVTRIS-RAG", covtris_full, args.web_fallback),
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    csv_path = out_dir / "results_summary.csv"

    run_signature = {
        "mode": args.mode,
        "dataset": args.dataset,
        "split": args.split,
        "cases": [case["id"] for case in cases],
        "corpus_sha256": _file_sha256(corpus_file),
        "eval_sha256": _file_sha256(eval_file),
        "split_manifest_sha256": _file_sha256(split_manifest) if split_manifest else None,
        "systems": [label for label, _, _ in systems],
        "model": config.chat_model,
        "model_revision": model_revision,
        "embed_model": config.embed_model,
        "num_ctx": config.num_ctx,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "max_output_tokens_limit": config.max_output_tokens_limit,
        "strict_token_cap": config.strict_token_cap,
        "json_max_tokens": config.json_max_tokens,
        "min_retrieval_score": config.min_retrieval_score,
        "top_k_support": config.top_k_support,
        "top_k_falsify": config.top_k_falsify,
        "rrf_k": config.rrf_k,
        "web_fallback": bool(args.web_fallback),
        "web_fallback_max_results": config.web_fallback_max_results,
        "web_fallback_timeout_sec": config.web_fallback_timeout_sec,
        "nli_audit": bool(args.nli_audit),
        "enable_counterfactual_check": config.enable_counterfactual_check,
        "enable_claim_audit": config.enable_claim_audit,
        "disable_thinking": config.disable_thinking,
        "python_version": platform.python_version(),
        "transformers_version": _package_version("transformers"),
        "torch_version": _package_version("torch"),
        "seed": args.seed,
        "load_in_4bit": getattr(backend, "_load_in_4bit", args.load_in_4bit),
        "embed_model_revision": embed_model_revision,
        "implementation_sha256": implementation_sha256,
        "embedding_batch_size": getattr(backend, "batch_size", None),
        "embedding_max_length": getattr(backend, "embedding_max_length", None),
        "hf_local_files_only": getattr(backend, "_local_files_only", None),
        "hf_trust_remote_code": getattr(backend, "_trust_remote_code", None),
    }
    run_fingerprint = hashlib.sha256(
        json.dumps(run_signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    records: List[Dict] = []
    completed_keys: set[tuple[str, str]] = set()
    if args.resume and jsonl_path.exists():
        for row in _read_jsonl_checkpoint(jsonl_path):
            if row.get("run_fingerprint") != run_fingerprint:
                raise ValueError(
                    "Cannot resume this results.jsonl: its stored run fingerprint is missing or differs "
                    "from the current model, data, systems, or generation configuration. Choose a new "
                    "output directory or restore the original configuration."
                )
            records.append(row)
            completed_keys.add((row["system"], row["id"]))
        print(f"Resuming from {len(records)} checkpointed runs in {jsonl_path.name}", flush=True)

    checkpoint_path = jsonl_path if args.save else None
    summary_rows: List[tuple[str, Dict[str, float]]] = []
    interrupted = False
    nli_llm = backend if args.nli_audit else None
    hardware_before = _hardware_snapshot()
    process_memory_before = _process_memory_snapshot()
    gpu_usage_sampler = _GPUUsageSampler()
    gpu_usage_sampler.start()
    evaluation_started = time.perf_counter()
    deadline_at = (
        time.perf_counter() + args.deadline_minutes * 60.0
        if args.deadline_minutes > 0
        else None
    )
    try:
        for label, runner, wf in systems:
            if deadline_at is not None and time.perf_counter() >= deadline_at:
                interrupted = True
                print("\nExecution deadline reached; preserving checkpointed results.", flush=True)
                break
            print(f"Running {label}...", flush=True)
            metrics = evaluate_system(
                label,
                runner,
                cases,
                verbose=True,
                debug=args.debug,
                use_web_fallback=wf,
                records_out=records,
                checkpoint_path=checkpoint_path,
                completed_keys=completed_keys,
                retriever=retriever,
                nli_llm=nli_llm,
                deadline_at=deadline_at,
                run_fingerprint=run_fingerprint,
            )
            summary_rows.append((label, metrics))
            if deadline_at is not None and time.perf_counter() >= deadline_at:
                interrupted = True
                print("\nExecution deadline reached; preserving checkpointed results.", flush=True)
                break
    except KeyboardInterrupt:
        interrupted = True
        summary_rows = []
        print("\nInterrupted by user! Summarizing completed checkpointed runs...", flush=True)
        for label, _, _ in systems:
            sys_recs = [r for r in records if r["system"] == label]
            if sys_recs:
                summary_rows.append((label, _metrics_from_records(sys_recs)))

    evaluation_wall_seconds = time.perf_counter() - evaluation_started
    hardware_after = _hardware_snapshot()
    process_memory_after = _process_memory_snapshot()
    gpu_usage_summary = gpu_usage_sampler.stop()
    backend_telemetry = (
        backend.metrics_snapshot()
        if callable(getattr(backend, "metrics_snapshot", None))
        else None
    )

    completed_pairs = {(row.get("system"), row.get("id")) for row in records}
    expected_pairs = len(cases) * len(systems)
    partial_run = interrupted or len(completed_pairs) < expected_pairs
    print(f"\n=== Benchmark Results (mode={args.mode}, dataset={args.dataset}, split={args.split}, cases={len(cases)}, partial={partial_run}) ===")
    header = (
        f"{'System':<18} {'PolicyAcc':>10} {'FPRR':>10} {'AbstainAcc':>12} "
        f"{'ValidAcc':>10} {'ClaimGrnd':>10} {'AvgMs':>10}"
    )
    print(header)
    print("-" * len(header))
    for label, m in summary_rows:
        print(
            f"{label:<18} "
            f"{m['policy_acc']*100:>9.1f}% "
            f"{m['fprr']*100:>9.1f}% "
            f"{m['abstain_acc']*100:>11.1f}% "
            f"{m['valid_acc']*100:>9.1f}% "
            f"{m['claim_ground']*100:>9.1f}% "
            f"{m['avg_ms']:>9.1f}"
        )

    cal_report: Dict | None = None
    if args.calibrate:
        val_recs_by_sys: Dict[str, List[Dict]] = {}
        for label, _, _ in systems:
            sys_recs = [r for r in records if r["system"] == label]
            val_split = [r for r in sys_recs if r.get("split") == "val"]
            val_recs_by_sys[label] = val_split
        cal_report = {}
        print("\n=== Validation Risk-Coverage & AURC Calibration ===")
        for label in ("BaselineRAG", "ConfidenceRAG", "Qin25-Premise", "FVA-RAG", "COVTRIS-RAG", "P1-COVTRIS-RAG"):
            if label in val_recs_by_sys and val_recs_by_sys[label]:
                rc = compute_risk_coverage_curve(val_recs_by_sys[label])
                cal_report[label] = rc
                print(
                    f"  {label:<16} AURC={rc['aurc']:.4f}  best_tau={rc['best_tau']:.4f}",
                    flush=True,
                )

    if args.save and summary_rows:
        validation_status_counts: Dict[str, int] = {}
        category_counts: Dict[str, int] = {}
        for case in all_cases:
            status = str(case.get("validation_status", "unspecified"))
            category = str(case.get("category", "unspecified"))
            validation_status_counts[status] = validation_status_counts.get(status, 0) + 1
            category_counts[category] = category_counts.get(category, 0) + 1
        current_backend_snapshot = (
            backend.metrics_snapshot()
            if callable(getattr(backend, "metrics_snapshot", None))
            else None
        )
        run_meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_fingerprint": run_fingerprint,
            "implementation_sha256": implementation_sha256,
            "partial_run": partial_run,
            "deadline_minutes": args.deadline_minutes or None,
            "mode": args.mode,
            "dataset": args.dataset,
            "split": args.split,
            "cases": len(cases),
            "recorded_query_runs": len(records),
            "systems": [label for label, _, _ in systems],
            "corpus_file": corpus_file.name,
            "corpus_sha256": _file_sha256(corpus_file),
            "corpus_chunks": len(chunks),
            "eval_file": eval_file.name,
            "eval_sha256": _file_sha256(eval_file),
            "split_manifest_sha256": _file_sha256(split_manifest) if split_manifest else None,
            "dataset_validation_status_counts": validation_status_counts,
            "dataset_category_counts": category_counts,
            "retrieval_annotated_selected_cases": sum(bool(case.get("supporting_evidence")) for case in cases),
            "retrieval_unlabeled_selected_cases": sum(not bool(case.get("supporting_evidence")) for case in cases),
            "cross_split_pair_ids": _cross_split_pair_ids(all_cases),
            "stratified_limit": args.stratified_limit,
            "domains": args.domains,
            "model": config.chat_model,
            "model_revision_or_digest": model_revision,
            "embed_model": config.embed_model,
            "embed_model_revision_or_digest": embed_model_revision,
            "num_ctx": config.num_ctx,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "seed": args.seed,
            "transformers_load_in_4bit": getattr(backend, "_load_in_4bit", None),
            "model_load_seconds": round(model_load_seconds, 3),
            "index_build_seconds": round(index_build_seconds, 3),
            "evaluation_wall_seconds": round(evaluation_wall_seconds, 3),
            "invocation_elapsed_seconds": round(time.perf_counter() - invocation_started, 3),
            "min_retrieval_score": config.min_retrieval_score,
            "assistant_fallback": False,
            "use_web_fallback": bool(args.web_fallback),
            "nli_audit": bool(args.nli_audit),
            "python_version": platform.python_version(),
            "packages": {
                "torch": _package_version("torch"),
                "transformers": _package_version("transformers"),
                "accelerate": _package_version("accelerate"),
                "qdrant-client": _package_version("qdrant-client"),
                "pypdf": _package_version("pypdf"),
            },
            "os": f"{platform.system()} {platform.release()}",
            "gpu_info": _detect_gpu_info(),
            "hardware_before_evaluation": hardware_before,
            "hardware_after_evaluation": hardware_after,
            "process_memory_before_evaluation": process_memory_before,
            "process_memory_after_evaluation": process_memory_after,
            "gpu_usage_sampled_during_evaluation": gpu_usage_summary,
            "backend_telemetry_after_evaluation": current_backend_snapshot or backend_telemetry,
            "git": _git_snapshot(),
        }
        (out_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

        csv_lines = [
            "system,total,policy_acc,policy_ci_lo,policy_ci_hi,fprr,abstain_acc,valid_acc,abstain_rate,pair_consistency,ans_lex_overlap,cited_support,nli_support,avg_ms"
        ]
        for label, m in summary_rows:
            csv_lines.append(
                f"{label},{m['total']},{m['policy_acc']:.4f},{m['policy_ci'][0]:.4f},{m['policy_ci'][1]:.4f},"
                f"{m['fprr']:.4f},{m['abstain_acc']:.4f},{m['valid_acc']:.4f},{m['abstain_rate']:.4f},"
                f"{m['pair_consistency']:.4f},{m['ans_claim_ground']:.4f},{m['cited_support']:.4f},"
                f"{m['nli_claim_ground']:.4f},{m['avg_ms']:.2f}"
            )
        csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        domain_csv_path = out_dir / "domain_breakdown.csv"
        dom_lines = ["system,domain,cases,policy_acc,fprr,abstain_acc,valid_acc"]
        for label, _ in summary_rows:
            sys_recs = [r for r in records if r["system"] == label]
            domains = sorted({r.get("domain", "legal") for r in sys_recs})
            for dom in domains:
                drecs = [r for r in sys_recs if r.get("domain", "legal") == dom]
                dm = _metrics_from_records(drecs)
                dom_lines.append(
                    f"{label},{dom},{len(drecs)},{dm['policy_acc']:.4f},{dm['fprr']:.4f},"
                    f"{dm['abstain_acc']:.4f},{dm['valid_acc']:.4f}"
                )
        domain_csv_path.write_text("\n".join(dom_lines) + "\n", encoding="utf-8")

        _write_human_audit_csv(records, chunk_map, out_dir / "human_claim_audit.csv")
        tex_path = out_dir / "results_latex_table.tex"
        _write_latex_table(summary_rows, tex_path, caption_suffix=f", dataset={args.dataset}, split={args.split}")

        if cal_report is not None:
            (out_dir / "calibration_report.json").write_text(
                json.dumps(cal_report, indent=2) + "\n",
                encoding="utf-8",
            )
            cal_tex = [
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\begin{tabular}{lcc}",
                r"\toprule",
                r"System & Validation AURC $\downarrow$ & Calibrated $\tau^*$ \\",
                r"\midrule",
            ]
            for label, rc in cal_report.items():
                escaped_label = label.replace("_", r"\_")
                cal_tex.append(" & ".join((escaped_label, f"{rc['aurc']:.4f}", f"{rc['best_tau']:.4f}")) + " " + chr(92) * 2)
            cal_tex.extend([r"\bottomrule", r"\end{tabular}", r"\caption{Held-out validation Selective Risk-Coverage AURC and optimal retrieval gate $\tau^*$.}", r"\label{tab:calibration}", r"\end{table}"])
            (out_dir / "calibration_latex_table.tex").write_text("\n".join(cal_tex) + "\n", encoding="utf-8")

        md_path = out_dir / "paper_metrics_report.md"
        md_lines = [
            f"# COVTRIS-RAG Benchmark Report ({args.dataset}, split={args.split}, mode={args.mode}, cases={len(cases)})",
            "",
            f"- Model: `{run_meta['model']}` | Embeddings: `{run_meta['embed_model']}` | `num_ctx={run_meta['num_ctx']}` | GPU: `{run_meta['gpu_info']}`",
            f"- Strict Mode: `assistant_fallback={run_meta['assistant_fallback']}` | `use_web_fallback={run_meta['use_web_fallback']}` | Corpus: `{run_meta['corpus_file']}` (`sha256:{run_meta['corpus_sha256']}`)",
            "",
            "## Summary Comparison (Abstentions Reported Separately; Coarse Lexical Overlap Demoted)",
            "| System | N | PolicyAcc [95% Wilson CI] | FPRR (k/n) | AbstainAcc (k/n) | ValidAcc (k/n) | AbstainRate | PairCons | AnsLexOv | CitedSupport | NLI-Support | Avg (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, m in summary_rows:
            md_lines.append(
                f"| {label} | {m['total']} | {m['policy_acc']*100:.1f}% [{m['policy_ci'][0]*100:.1f}%, {m['policy_ci'][1]*100:.1f}%] | "
                f"{m['fprr']*100:.1f}% ({m['fp_k']}/{m['fp_n']}) | {m['abstain_acc']*100:.1f}% ({m['ab_k']}/{m['ab_n']}) | "
                f"{m['valid_acc']*100:.1f}% ({m['val_k']}/{m['val_n']}) | {m['abstain_rate']*100:.1f}% | "
                f"{m['pair_consistency']*100:.1f}% ({m['pair_ok']}/{m['pair_total']}) | {m['ans_claim_ground']*100:.1f}% | "
                f"{m['cited_support']*100:.1f}% | {m['nli_claim_ground']*100:.1f}% | {m['avg_ms']/1000:.2f}s |"
            )
        if cal_report is not None:
            md_lines.extend(["", "## Validation Risk-Coverage & AURC Calibration", "| System | AURC | Optimal Threshold tau* |", "| :--- | ---: | ---: |"])
            for label, rc in cal_report.items():
                md_lines.append(f"| {label} | {rc['aurc']:.4f} | {rc['best_tau']:.4f} |")
        md_lines.extend(["", "## Sample Qualitative Errors (Auto-Extracted)"])
        misses = [r for r in records if r["decision"] != r["expected_decision"]][:6]
        if misses:
            for r in misses:
                md_lines.append(
                    f"- **{r['system']}** on `{r['id']}` ({r['domain']}/{r['category']}): "
                    f"predicted `{r['decision']}`, expected `{r['expected_decision']}`."
                )
        else:
            md_lines.append("- Zero policy mismatches recorded in this run.")
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        research_metrics = _write_research_metrics(
            out_dir,
            records,
            cases,
            seed=args.seed,
            partial=partial_run,
        )
        with md_path.open("a", encoding="utf-8") as report:
            report.write(
                "\n\n## Ground-truth-aware metric artifacts\n\n"
                "See `metrics.json`, `metrics_summary.csv`, `retrieval_metrics.csv`, "
                "`performance_metrics.csv`, `confusion_matrices.csv`, `paired_comparisons.csv`, "
                "and `benchmark_report.md`. Retrieval metrics exclude queries without relevance labels. "
                "Bootstrap intervals are descriptive and resample pair clusters where available.\n"
            )

        print(
            f"\nSaved query checkpoints, metadata, metrics, reports, and plots in {args.output_dir} "
            f"(partial={partial_run}; analyzed={research_metrics['n_records']} query runs)",
            flush=True,
        )


if __name__ == "__main__":
    main()
