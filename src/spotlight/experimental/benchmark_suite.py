"""
Experimental Benchmark Suite: Comparing Baseline Regex vs. Dense Semantic Extraction
on Real-World Novel Wording and Unseen MAUDE Phrasings.
"""

from typing import List, Dict, Any
from spotlight.pipeline import MAUDEExtractionPipeline
from spotlight.schemas import MAUDERecordInput, CategoryType
from spotlight.experimental.semantic_matcher import SemanticOntologyMatcher
from spotlight.experimental.semantic_extractor import SemanticCandidateExtractor


BENCHMARK_CASES = [
    {
        "id": "CASE_1_AORTIC_FALSE_LUMEN",
        "description": "Vascular Dissection described without using the word 'dissection'",
        "narrative": "During stent delivery, fluoroscopy revealed a false lumen formed along the ascending aorta with intimal flap separation.",
        "expected_category": CategoryType.ADVERSE_EVENT,
        "expected_code": "E2401",  # Vascular Dissection
        "expected_concept": "Vascular Dissection",
    },
    {
        "id": "CASE_2_B_FORM_STAPLE_FAILURE",
        "description": "Stapler failure described through surgical outcome rather than keyword 'misfire'",
        "narrative": "Upon clamping and actuating the endocutter, tissue was transected without B-form staple closure across the bowel wall.",
        "expected_category": CategoryType.OPERATIONAL_PROBLEM,
        "expected_code": "A050501",  # Failure to Fire / Formation
        "expected_concept": "Failure to Fire / Actuate",
    },
    {
        "id": "CASE_3_MICRO_BREACH_PACKAGING",
        "description": "Compromised sterile barrier described with novel industrial terms 'micro-breach' and 'tyvek'",
        "narrative": "Prior to surgery, circulating nurse discovered a micro-breach in the tyvek backing of the inner sterile tray.",
        "expected_category": CategoryType.MANUFACTURING_ISSUE,
        "expected_code": "C0202",  # Seal Integrity / Sterile Barrier Compromised
        "expected_concept": "Sterile Barrier Compromised",
    },
    {
        "id": "CASE_4_GEAR_SEIZURE_JAM",
        "description": "Mechanical jam described as 'gear seized mid-stroke' without the word 'jammed'",
        "narrative": "During distal articulation, the steering gear mechanism seized mid-stroke and refused to articulate or retract.",
        "expected_category": CategoryType.OPERATIONAL_PROBLEM,
        "expected_code": "A0506",  # Mechanical Jam
        "expected_concept": "Mechanical Jam",
    },
    {
        "id": "CASE_5_COPIOUS_EXTRAVASATION",
        "description": "Hemorrhage described with clinical phrasing 'copious extravasation of blood'",
        "narrative": "Catheter tip migration resulted in copious extravasation of blood into the pericardial space.",
        "expected_category": CategoryType.ADVERSE_EVENT,
        "expected_code": "E0506",  # Hemorrhage / Bleeding
        "expected_concept": "Hemorrhage / Bleeding",
    },
    {
        "id": "CASE_6_BAILOUT_REVASCULARIZATION",
        "description": "Emergency intervention described as 'emergent bail-out revascularization'",
        "narrative": "Vessel compromise required emergent bail-out revascularization and placement of a rescue covered stent.",
        "expected_category": CategoryType.CLINICAL_INTERVENTIONS,
        "expected_code": "F1905",  # Rescue / Bailout Percutaneous Stenting
        "expected_concept": "Rescue / Bailout Stenting",
    },
    {
        "id": "CASE_7_BALLOON_ATMOSPHERIC_LOSS",
        "description": "Balloon rupture described using passive structural failure phrasing",
        "narrative": "During nominal balloon dilatation, balloon integrity was lost with instantaneous pressure drop.",
        "expected_category": CategoryType.OPERATIONAL_PROBLEM,
        "expected_code": "A0414",  # Material Split / Rupture
        "expected_concept": "Material Split, Cut or Torn",
    },
    {
        "id": "CASE_8_MIXED_NEGATION_CONTRASTIVE",
        "description": "Malfunction with contrastive negated injury in a single sentence",
        "narrative": "The snare catheter broke inside the atrium, but no patient injury or pericardial effusion was observed.",
        "expected_category": CategoryType.OPERATIONAL_PROBLEM,
        "expected_code": "A040101",  # Fracture / Break
        "expected_concept": "Fracture / Break",
    },
]


def run_comparison_benchmark(verbose: bool = True) -> List[Dict[str, Any]]:
    """
    Runs both the Baseline Regex Pipeline and the Experimental Semantic Engine
    over the benchmark cases and prints a side-by-side scorecard.
    """
    baseline_pipeline = MAUDEExtractionPipeline(use_mock_slm=False)
    semantic_matcher = SemanticOntologyMatcher()
    semantic_extractor = SemanticCandidateExtractor(semantic_matcher=semantic_matcher, min_semantic_score=0.60)

    results = []

    for case in BENCHMARK_CASES:
        narrative = case["narrative"]
        exp_code = case["expected_code"]
        exp_cat = case["expected_category"]

        # 1. Baseline Regex Run
        rec_input = MAUDERecordInput(
            mdr_report_key=case["id"],
            brand_name="TestDevice",
            narrative_text=narrative,
        )
        base_out = baseline_pipeline.process_record(rec_input)
        base_findings = (
            base_out.operational_problems +
            base_out.manufacturing_issues +
            base_out.adverse_events +
            base_out.clinical_interventions +
            base_out.other
        )

        base_matched_codes = [
            t.code for f in base_findings for t in f.normalized_terms
        ]
        base_success = any(c == exp_code or c.startswith(exp_code[:3]) for c in base_matched_codes)

        # 2. Experimental Semantic Run
        sem_findings = semantic_extractor.extract(narrative)
        sem_matched_codes = [
            t.code for f in sem_findings for t in f.normalized_terms
        ]
        sem_success = any(c == exp_code or c.startswith(exp_code[:3]) for c in sem_matched_codes)

        case_res = {
            "id": case["id"],
            "description": case["description"],
            "narrative": narrative,
            "expected_concept": case["expected_concept"],
            "expected_code": exp_code,
            "baseline_success": base_success,
            "baseline_codes": base_matched_codes,
            "baseline_spans": [f.verbatim_span for f in base_findings],
            "semantic_success": sem_success,
            "semantic_codes": sem_matched_codes,
            "semantic_spans": [f.verbatim_span for f in sem_findings],
            "semantic_terms": [
                f"{t.code}: {t.preferred_term} ({f.confidence})"
                for f in sem_findings for t in f.normalized_terms
            ],
        }
        results.append(case_res)

    if verbose:
        print("\n" + "=" * 80)
        print("EXPERIMENTAL BENCHMARK REPORT: BASELINE REGEX VS. DENSE SEMANTIC MATCHER")
        print("=" * 80)

        for res in results:
            print(f"\n[{res['id']}] {res['description']}")
            print(f"Narrative: \"{res['narrative']}\"")
            print(f"Target Concept: {res['expected_concept']} (IMDRF Code: {res['expected_code']})")
            print(f"  - Baseline Regex:    {'PASS' if res['baseline_success'] else 'FAIL (Missed / Incorrect)'}")
            print(f"    Extracted Spans:   {res['baseline_spans'] or 'NONE'}")
            print(f"    Matched Codes:     {res['baseline_codes'] or 'NONE'}")
            print(f"  - Dense Semantic:    {'PASS' if res['semantic_success'] else 'FAIL'}")
            print(f"    Extracted Spans:   {res['semantic_spans'] or 'NONE'}")
            print(f"    Grounded Terms:    {res['semantic_terms'] or 'NONE'}")

        base_total = sum(1 for r in results if r["baseline_success"])
        sem_total = sum(1 for r in results if r["semantic_success"])
        total_cases = len(results)

        print("\n" + "-" * 80)
        print(f"OVERALL ACCURACY ON NOVEL / UNSEEN PHRASINGS:")
        print(f"Baseline Regex Pipeline:         {base_total}/{total_cases} ({base_total/total_cases*100:.1f}%)")
        print(f"Experimental Semantic Pipeline:  {sem_total}/{total_cases} ({sem_total/total_cases*100:.1f}%)")
        print("=" * 80 + "\n")

    return results


if __name__ == "__main__":
    run_comparison_benchmark(verbose=True)
