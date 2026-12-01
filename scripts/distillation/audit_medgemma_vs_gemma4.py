"""
MedGemma vs. Gemma 4 Ground Truth Comparative Audit Testbed.
Evaluates MedGemma 27B, MedGemma 4B, and Gemma 4 12B on a stratified 500-record
MAUDE narrative pilot corpus across:
1. Verbatim Span Grounding Fidelity (% exact substring match).
2. Clinical Adverse Event Sensitivity (Annex E/F).
3. Mechanical Problem Sensitivity (Annex A/C).
4. Negation Scope Resolution on Hard Disclaimers ("no patient injury").
5. IMDRF Regulatory Ontology Concordance.
6. Processing Latency & Token Efficiency.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import json
import os
import sys
import time
import re
import argparse
import urllib.request
from pydantic import BaseModel, Field

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


class ExtractedFinding(BaseModel):
    verbatim_span: str = Field(description="Exact verbatim quote from the narrative")
    category: str = Field(description="ADVERSE_EVENT, OPERATIONAL_PROBLEM, CLINICAL_INTERVENTIONS, MANUFACTURING_ISSUE, or BENIGN")
    imdrf_code: Optional[str] = Field(default=None, description="IMDRF code (e.g. E0101, A0401)")
    imdrf_term: Optional[str] = Field(default=None, description="IMDRF preferred term")
    is_negated: bool = Field(default=False, description="True if harm or problem was explicitly disclaimed/ruled out")
    reasoning: Optional[str] = Field(default=None, description="Brief clinical rationale")


class ModelExtractionResult(BaseModel):
    mdr_report_key: str
    model_name: str
    latency_sec: float
    raw_response: str
    findings: List[ExtractedFinding]
    json_parse_success: bool
    verbatim_fidelity_rate: float
    has_positive_adverse_event: bool
    has_positive_problem: bool
    has_positive_intervention: bool


SYSTEM_PROMPT = """You are an expert FDA post-market medical device safety auditor and clinical terminology annotator.
Your mission is to read the provided medical device narrative and extract clinical adverse events, mechanical device problems, clinical interventions, and manufacturing issues.

STRICT EXTRACTION RULES:
1. VERBATIM SPAN: Every extracted verbatim_span MUST be an EXACT, literal substring from the narrative text. Do not paraphrase or summarize quotes.
2. CATEGORIES:
   - "ADVERSE_EVENT": Actual patient harm, injury, clinical complication, or death resulting from or related to the device.
   - "OPERATIONAL_PROBLEM": Mechanical failure, breakage, occlusion, leak, electrical fault, or malfunction of the device during use.
   - "CLINICAL_INTERVENTIONS": Medical/surgical procedures performed to treat the patient, retrieve broken pieces, or mitigate consequences.
   - "MANUFACTURING_ISSUE": Packaging defect, labeling error, pre-use defect noted out-of-box.
   - "BENIGN": Normal operation, harmless observations, pre-existing patient conditions unrelated to device, or disclaimed events.
3. NEGATION: If a statement explicitly denies or disclaims an event (e.g., "no patient injury or harm was reported", "no complications occurred"), set is_negated to true.
4. IMDRF CODES: If known, assign the corresponding IMDRF code (Annex A/C for device problems, Annex E for adverse health effects, Annex F for health impacts/interventions).

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this exact structure:
{
  "findings": [
    {
      "verbatim_span": "exact quote from text",
      "category": "ADVERSE_EVENT",
      "imdrf_code": "E0101",
      "imdrf_term": "Arrhythmia",
      "is_negated": false,
      "reasoning": "brief justification"
    }
  ]
}
"""


def build_pilot_corpus(
    source_master_path: str = "data/distillation/gold_ground_truth_34k_12b.jsonl",
    target_pilot_path: str = "data/distillation/pilot_500_medgemma_eval.jsonl",
    target_injuries: int = 150,
    target_problems: int = 200,
    target_hard_negatives: int = 150,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Constructs a stratified 500-record pilot evaluation corpus."""
    os.makedirs(os.path.dirname(os.path.abspath(target_pilot_path)), exist_ok=True)

    if os.path.exists(target_pilot_path):
        records = []
        with open(target_pilot_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        if len(records) >= (target_injuries + target_problems + target_hard_negatives):
            print(f"[+] Found existing {len(records):,} pilot records in {target_pilot_path}.", flush=True)
            return records

    print(f"[*] Building stratified pilot corpus from {source_master_path}...", flush=True)
    disclaimers = [
        "no patient injury", "no patient harm", "no injury", "no adverse event",
        "no complications", "no adverse effect", "no harm", "no clinically significant",
        "no report of death or injury", "no adverse patient", "no known adverse",
        "patient was not harmed", "no patient sequela"
    ]

    injuries = []
    problems = []
    hard_negatives = []

    with open(source_master_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            narrative = r.get("narrative", "")
            if len(narrative.split()) < 35:
                continue

            text_lower = narrative.lower()
            findings = r.get("findings", [])

            has_pos_ae = any(f.get("category") == "ADVERSE_EVENT" and not f.get("is_negated", False) for f in findings)
            has_pos_prob = any(f.get("category") in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE") and not f.get("is_negated", False) for f in findings)
            has_disclaimer = any(d in text_lower for d in disclaimers)

            # Subset 1: Hard Negatives (Hardware problem + explicit 'no injury' disclaimer + zero true AE)
            if has_pos_prob and has_disclaimer and not has_pos_ae and len(hard_negatives) < target_hard_negatives:
                r["audit_subset"] = "HARD_NEGATIVE_DISCLAIMER"
                hard_negatives.append(r)
            # Subset 2: Complex Injury Narratives (True positive AE + interventions or multiple findings)
            elif has_pos_ae and len(findings) >= 2 and len(injuries) < target_injuries:
                r["audit_subset"] = "COMPLEX_ADVERSE_EVENT"
                injuries.append(r)
            # Subset 3: Pure Mechanical Malfunctions (True problem, zero AE, no disclaimer)
            elif has_pos_prob and not has_pos_ae and not has_disclaimer and len(problems) < target_problems:
                r["audit_subset"] = "PURE_MECHANICAL_PROBLEM"
                problems.append(r)

            if len(injuries) == target_injuries and len(problems) == target_problems and len(hard_negatives) == target_hard_negatives:
                break

    all_pilot = injuries + problems + hard_negatives
    print(f"[+] Stratified Pilot Sample Complete: {len(injuries)} Injuries | {len(problems)} Problems | {len(hard_negatives)} Hard Negatives (Total: {len(all_pilot)})", flush=True)

    with open(target_pilot_path, "w", encoding="utf-8") as f:
        for r in all_pilot:
            f.write(json.dumps(r) + "\n")
    print(f"[+] Saved pilot corpus to {target_pilot_path}.", flush=True)
    return all_pilot


class ModelExtractionRunner:
    """Interacts with local Ollama or llama-server instances."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        request_timeout: int = 120,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout

    def query_model(self, narrative: str) -> Tuple[str, float]:
        """Queries model with post-market narrative text and measures latency."""
        prompt = f"Analyze the following medical device report narrative and extract findings according to instructions:\n\n\"\"\"\n{narrative}\n\"\"\""
        
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": 768,
            },
        }

        t0 = time.perf_counter()
        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={"Content-Type": "application/json", "User-Agent": "SpotlightAudit/1.0"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                res_obj = json.loads(resp.read().decode("utf-8"))
                content = res_obj.get("message", {}).get("content", "").strip()
                latency = time.perf_counter() - t0
                return content, latency
        except Exception as ex:
            latency = time.perf_counter() - t0
            return f"ERROR: {str(ex)}", latency

    def extract_and_parse(self, record: Dict[str, Any]) -> ModelExtractionResult:
        """Runs extraction, parses JSON, and performs verbatim grounding validation."""
        narrative = record.get("narrative", "")
        raw_text, latency = self.query_model(narrative)
        mdr_key = record.get("mdr_report_key", "UNKNOWN")

        findings_list: List[ExtractedFinding] = []
        parse_success = False

        try:
            parsed = json.loads(raw_text)
            raw_findings = parsed.get("findings", [])
            for item in raw_findings:
                if isinstance(item, dict) and "verbatim_span" in item and "category" in item:
                    findings_list.append(
                        ExtractedFinding(
                            verbatim_span=str(item.get("verbatim_span", "")).strip(),
                            category=str(item.get("category", "BENIGN")).strip().upper(),
                            imdrf_code=item.get("imdrf_code"),
                            imdrf_term=item.get("imdrf_term"),
                            is_negated=bool(item.get("is_negated", False)),
                            reasoning=item.get("reasoning"),
                        )
                    )
            parse_success = True
        except Exception:
            # Fallback regex extraction if json has trailing tokens
            m = re.search(r"\{[\s\S]*\}", raw_text)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    raw_findings = parsed.get("findings", [])
                    for item in raw_findings:
                        if isinstance(item, dict) and "verbatim_span" in item and "category" in item:
                            findings_list.append(
                                ExtractedFinding(
                                    verbatim_span=str(item.get("verbatim_span", "")).strip(),
                                    category=str(item.get("category", "BENIGN")).strip().upper(),
                                    imdrf_code=item.get("imdrf_code"),
                                    imdrf_term=item.get("imdrf_term"),
                                    is_negated=bool(item.get("is_negated", False)),
                                    reasoning=item.get("reasoning"),
                                )
                            )
                    parse_success = True
                except Exception:
                    pass

        # Verbatim Span Grounding Check: Is the extracted span an exact substring?
        text_lower = narrative.lower()
        grounded_count = 0
        for f in findings_list:
            clean_span = f.verbatim_span.lower().strip().strip("\"'")
            if clean_span and clean_span in text_lower:
                grounded_count += 1

        fidelity_rate = round(grounded_count / max(1, len(findings_list)), 4) if findings_list else 1.0

        has_pos_ae = any(f.category == "ADVERSE_EVENT" and not f.is_negated for f in findings_list)
        has_pos_prob = any(f.category in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE") and not f.is_negated for f in findings_list)
        has_pos_int = any(f.category == "CLINICAL_INTERVENTIONS" and not f.is_negated for f in findings_list)

        return ModelExtractionResult(
            mdr_report_key=mdr_key,
            model_name=self.model_name,
            latency_sec=round(latency, 2),
            raw_response=raw_text,
            findings=findings_list,
            json_parse_success=parse_success,
            verbatim_fidelity_rate=fidelity_rate,
            has_positive_adverse_event=has_pos_ae,
            has_positive_problem=has_pos_prob,
            has_positive_intervention=has_pos_int,
        )


def evaluate_model_on_corpus(
    model_name: str,
    corpus: List[Dict[str, Any]],
    base_url: str = "http://127.0.0.1:11434",
    output_dir: str = "data/distillation",
) -> Dict[str, Any]:
    """Runs complete 500-record audit for a specified model."""
    from spotlight.ontology import OntologyMatcher

    matcher = OntologyMatcher(enable_dense=True)
    runner = ModelExtractionRunner(model_name=model_name, base_url=base_url)

    clean_name = model_name.replace(":", "_").replace("/", "_")
    out_file = os.path.join(output_dir, f"audit_{clean_name}_results.jsonl")
    print("\n" + "=" * 80)
    print(f"RUNNING AUDIT ON {len(corpus)} RECORDS: MODEL = {model_name}")
    print(f"Output File: {out_file}")
    print("=" * 80, flush=True)

    results: List[ModelExtractionResult] = []
    t_start = time.perf_counter()

    with open(out_file, "w", encoding="utf-8") as f_out:
        for idx, rec in enumerate(corpus):
            res = runner.extract_and_parse(rec)
            results.append(res)
            f_out.write(res.model_dump_json() + "\n")
            f_out.flush()

            if (idx + 1) % 25 == 0 or (idx + 1) == len(corpus):
                elapsed = time.perf_counter() - t_start
                rate = (idx + 1) / max(elapsed, 0.001)
                eta_min = (len(corpus) - (idx + 1)) / max(rate, 0.001) / 60.0
                print(
                    f"    Progress: {idx+1}/{len(corpus)} ({(idx+1)/len(corpus)*100:.1f}%) | "
                    f"Avg Latency: {res.latency_sec:.2f}s | Rate: {rate:.2f} rec/s | ETA: {eta_min:.1f} min",
                    flush=True,
                )

    # Compute Aggregate Audit Metrics
    total = len(results)
    parse_successes = sum(1 for r in results if r.json_parse_success)
    mean_fidelity = sum(r.verbatim_fidelity_rate for r in results) / max(1, total)
    mean_latency = sum(r.latency_sec for r in results) / max(1, total)

    injury_subset = [r for r, orig in zip(results, corpus) if orig.get("audit_subset") == "COMPLEX_ADVERSE_EVENT"]
    problem_subset = [r for r, orig in zip(results, corpus) if orig.get("audit_subset") == "PURE_MECHANICAL_PROBLEM"]
    hard_neg_subset = [r for r, orig in zip(results, corpus) if orig.get("audit_subset") == "HARD_NEGATIVE_DISCLAIMER"]

    injury_recall = sum(1 for r in injury_subset if r.has_positive_adverse_event) / max(1, len(injury_subset))
    problem_recall = sum(1 for r in problem_subset if r.has_positive_problem) / max(1, len(problem_subset))
    
    # False Escalation on Hard Negatives: Did model flag positive AE when text disclaimed injury?
    false_escalations = sum(1 for r in hard_neg_subset if r.has_positive_adverse_event)
    false_escalation_rate = false_escalations / max(1, len(hard_neg_subset))

    # IMDRF Ontology Concordance
    annex_matches = 0
    total_findings_evaluated = 0
    for r in results:
        for f in r.findings:
            if f.category in ("ADVERSE_EVENT", "OPERATIONAL_PROBLEM", "CLINICAL_INTERVENTIONS"):
                total_findings_evaluated += 1
                matches = matcher.match_span(f.verbatim_span, threshold=0.25)
                if matches:
                    annex_matches += 1
    annex_concordance = annex_matches / max(1, total_findings_evaluated)

    summary = {
        "model_name": model_name,
        "total_records_evaluated": total,
        "json_parse_success_rate": round(parse_successes / max(1, total), 4),
        "mean_verbatim_grounding_fidelity": round(mean_fidelity, 4),
        "mean_latency_sec": round(mean_latency, 2),
        "injury_subset_size": len(injury_subset),
        "injury_ae_recall": round(injury_recall, 4),
        "problem_subset_size": len(problem_subset),
        "problem_recall": round(problem_recall, 4),
        "hard_negative_subset_size": len(hard_neg_subset),
        "false_escalations_on_disclaimers": false_escalations,
        "false_escalation_rate_on_disclaimers": round(false_escalation_rate, 4),
        "total_clinical_mechanical_findings": total_findings_evaluated,
        "imdrf_annex_concordance": round(annex_concordance, 4),
    }

    print("\n--- Model Audit Summary ---")
    print(f"  Model:                            {model_name}")
    print(f"  JSON Parse Success:               {summary['json_parse_success_rate']*100:.1f}%")
    print(f"  Verbatim Grounding Fidelity:      {summary['mean_verbatim_grounding_fidelity']*100:.2f}% (Exact Substrings)")
    print(f"  Injury AE Recall:                 {summary['injury_ae_recall']*100:.2f}% ({sum(1 for r in injury_subset if r.has_positive_adverse_event)}/{len(injury_subset)})")
    print(f"  Mechanical Problem Recall:        {summary['problem_recall']*100:.2f}% ({sum(1 for r in problem_subset if r.has_positive_problem)}/{len(problem_subset)})")
    print(f"  False Escalation on Disclaimers:  {summary['false_escalation_rate_on_disclaimers']*100:.2f}% ({false_escalations}/{len(hard_neg_subset)}) [Lower is better]")
    print(f"  IMDRF Annex Concordance:          {summary['imdrf_annex_concordance']*100:.2f}%")
    print(f"  Average Processing Latency:       {summary['mean_latency_sec']:.2f} s / record")

    return summary


def main():
    parser = argparse.ArgumentParser(description="MedGemma vs Gemma 4 Ground Truth Comparative Audit")
    parser.add_argument("--prepare_corpus_only", action="store_true", help="Only build the 500-record pilot corpus and exit")
    parser.add_argument("--dry_run", action="store_true", help="Test a single record without running full benchmark")
    parser.add_argument("--models", type=str, default="gemma4:12b,medgemma:27b,medgemma:4b", help="Comma-separated model tags to audit")
    parser.add_argument("--ollama_url", type=str, default="http://127.0.0.1:11434", help="Ollama API base URL")
    parser.add_argument("--source_master", type=str, default="data/distillation/gold_ground_truth_34k_12b.jsonl", help="Master gold JSONL source for sampling pilot records")
    parser.add_argument("--pilot_path", type=str, default="data/distillation/pilot_500_medgemma_eval.jsonl", help="Stratified 500-record pilot corpus path")
    parser.add_argument("--max_records", type=int, default=500, help="Max records from pilot corpus to audit")
    args = parser.parse_args()

    corpus = build_pilot_corpus(
        source_master_path=args.source_master,
        target_pilot_path=args.pilot_path,
    )

    if args.prepare_corpus_only:
        print(f"[+] Prepared 500-record pilot corpus at {args.pilot_path}. Exiting.")
        return

    models_to_test = [m.strip() for m in args.models.split(",") if m.strip()]
    eval_slice = corpus[:args.max_records]

    if args.dry_run:
        print(f"[*] DRY RUN: Testing 1 sample record on {models_to_test[0]}...")
        runner = ModelExtractionRunner(model_name=models_to_test[0], base_url=args.ollama_url)
        res = runner.extract_and_parse(eval_slice[0])
        print(f"Raw Response:\n{res.raw_response}\n")
        print(f"Parsed Findings: {len(res.findings)} | Fidelity: {res.verbatim_fidelity_rate*100:.1f}% | Latency: {res.latency_sec}s")
        return

    scorecard_path = "data/distillation/medgemma_vs_gemma4_scorecard.json"
    scorecard: Dict[str, Any] = {}
    if os.path.exists(scorecard_path):
        try:
            with open(scorecard_path, "r", encoding="utf-8") as f:
                scorecard = json.load(f)
        except Exception:
            pass

    for m in models_to_test:
        summary = evaluate_model_on_corpus(
            model_name=m,
            corpus=eval_slice,
            base_url=args.ollama_url,
        )
        scorecard[m] = summary

        with open(scorecard_path, "w", encoding="utf-8") as f:
            json.dump(scorecard, f, indent=2)
        print(f"[+] Saved intermediate audit scorecard to {scorecard_path}.", flush=True)

    print("\n" + "=" * 80)
    print("ALL AUDITS COMPLETED! Final Scorecard saved to:", scorecard_path)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
