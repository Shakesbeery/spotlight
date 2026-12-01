"""
GLiNER2 Medical Device Vigilance Solution and Evaluator.

Integrates Fastino's GLiNER2 architecture for:
1. Zero-shot & LoRA fine-tuned multi-task information extraction (NER + Classification).
2. Direct verbatim span extraction for adverse events and operational malfunctions.
3. IMDRF ontological concept grounding via OntologyMatcher.
4. Production vigilance benchmarking across held-out MAUDE surveillance records.
"""

from typing import List, Dict, Any, Optional
import os
import time
import numpy as np
import torch

try:
    from gliner2 import AutoExtractor
    from gliner2.training.data import InputExample, Classification
    _HAS_GLINER2 = True
except ImportError:
    AutoExtractor = None  # type: ignore[assignment]
    InputExample = Any  # type: ignore[assignment,misc]
    Classification = None  # type: ignore[assignment]
    _HAS_GLINER2 = False

from spotlight.ontology import OntologyMatcher
from spotlight.schemas import CategoryType


GLINER2_TASKS = {
    "regulatory_category": [
        "ADVERSE_EVENT",
        "OPERATIONAL_PROBLEM",
        "CLINICAL_INTERVENTIONS",
        "MANUFACTURING_ISSUE",
        "BENIGN",
    ]
}

GLINER2_ENTITY_TYPES = [
    "adverse_event",
    "operational_problem",
    "clinical_intervention",
    "manufacturing_issue",
]


class GLiNER2VigilanceClassifier:
    """
    Wrapper around GLiNER2 for unified vigilance surveillance.
    Supports both zero-shot and LoRA fine-tuned inference.
    """

    def __init__(
        self,
        model_name_or_path: str = "fastino/gliner2-base-v1",
        adapter_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        matcher: Optional[OntologyMatcher] = None,
    ):
        if not _HAS_GLINER2:
            raise ImportError(
                "gliner2 is required for GLiNER2VigilanceClassifier. "
                "Install it via 'pip install gliner2'."
            )
        self.device = device
        self.model = AutoExtractor.from_pretrained(model_name_or_path)
        if adapter_path and os.path.exists(adapter_path):
            print(f"[*] Loading GLiNER2 LoRA adapter from {adapter_path}...")
            self.model.load_adapter(adapter_path)
        self.model.to(self.device)
        self.matcher = matcher or OntologyMatcher()

    def classify_narrative(
        self,
        text: str,
        extract_entities: bool = True,
    ) -> Dict[str, Any]:
        """Classifies a single narrative and optionally extracts entity spans."""
        # Document category classification
        cls_res = self.model.classify_text(
            text,
            GLINER2_TASKS,
            include_confidence=True,
        )
        cat_info = cls_res.get("regulatory_category", {})
        if isinstance(cat_info, dict):
            pred_cat = cat_info.get("label", "BENIGN")
            confidence = cat_info.get("confidence", 0.0)
        else:
            pred_cat = str(cat_info)
            confidence = 1.0

        entities = {}
        if extract_entities:
            ner_res = self.model.extract_entities(text, GLINER2_ENTITY_TYPES)
            entities = ner_res.get("entities", {})

        has_ae_entity = len(entities.get("adverse_event", [])) > 0
        has_prob_entity = (
            len(entities.get("operational_problem", [])) > 0
            or len(entities.get("manufacturing_issue", [])) > 0
        )

        has_ae = (pred_cat == "ADVERSE_EVENT") or has_ae_entity
        has_prob = (
            (pred_cat in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE"))
            or has_prob_entity
        )

        return {
            "predicted_category": pred_cat,
            "confidence": confidence,
            "has_adverse_event": has_ae,
            "has_operational_problem": has_prob,
            "extracted_entities": entities,
        }

    def batch_classify_narratives(
        self,
        texts: List[str],
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Batch processes narratives using vectorized inference."""
        cls_results = self.model.batch_classify_text(
            texts,
            GLINER2_TASKS,
            batch_size=batch_size,
            include_confidence=True,
        )
        ner_results = self.model.batch_extract_entities(
            texts,
            GLINER2_ENTITY_TYPES,
            batch_size=batch_size,
        )

        outputs = []
        for i in range(len(texts)):
            cat_info = cls_results[i].get("regulatory_category", {})
            if isinstance(cat_info, dict):
                pred_cat = cat_info.get("label", "BENIGN")
                conf = cat_info.get("confidence", 0.0)
            else:
                pred_cat = str(cat_info)
                conf = 1.0

            ents = ner_results[i].get("entities", {})
            has_ae_ent = len(ents.get("adverse_event", [])) > 0
            has_prob_ent = (
                len(ents.get("operational_problem", [])) > 0
                or len(ents.get("manufacturing_issue", [])) > 0
            )

            has_ae = (pred_cat == "ADVERSE_EVENT") or has_ae_ent
            has_prob = (
                (pred_cat in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE"))
                or has_prob_ent
            )

            outputs.append({
                "predicted_category": pred_cat,
                "confidence": conf,
                "has_adverse_event": has_ae,
                "has_operational_problem": has_prob,
                "extracted_entities": ents,
            })
        return outputs


def convert_records_to_gliner_examples(
    records: List[Dict[str, Any]],
    max_char_len: int = 1500,
) -> List[InputExample]:
    """Converts distilled ground truth records into GLiNER2 InputExample training format."""
    if not _HAS_GLINER2:
        raise ImportError("gliner2 is required for convert_records_to_gliner_examples.")
    examples = []
    category_map = {
        "ADVERSE_EVENT": "adverse_event",
        "OPERATIONAL_PROBLEM": "operational_problem",
        "CLINICAL_INTERVENTIONS": "clinical_intervention",
        "MANUFACTURING_ISSUE": "manufacturing_issue",
    }

    for r in records:
        narrative = r.get("narrative", "")
        if not narrative.strip():
            continue

        trunc_text = narrative[:max_char_len]
        findings = r.get("findings", [])

        entities: Dict[str, List[str]] = {
            "adverse_event": [],
            "operational_problem": [],
            "clinical_intervention": [],
            "manufacturing_issue": [],
        }

        # Track category existence for document label
        has_pos_ae = False
        has_pos_prob = False
        has_pos_interv = False
        has_pos_mfg = False

        for f in findings:
            if f.get("is_negated", False):
                continue

            cat = f.get("category", "")
            if cat == "ADVERSE_EVENT":
                has_pos_ae = True
            elif cat == "OPERATIONAL_PROBLEM":
                has_pos_prob = True
            elif cat == "CLINICAL_INTERVENTIONS":
                has_pos_interv = True
            elif cat == "MANUFACTURING_ISSUE":
                has_pos_mfg = True

            v_span = f.get("verbatim_span", "").strip()
            # GLiNER2 requires exact substring matching for entity spans
            if v_span and v_span in trunc_text:
                ent_key = category_map.get(cat)
                if ent_key and v_span not in entities[ent_key]:
                    entities[ent_key].append(v_span)

        if has_pos_ae:
            doc_label = "ADVERSE_EVENT"
        elif has_pos_prob:
            doc_label = "OPERATIONAL_PROBLEM"
        elif has_pos_interv:
            doc_label = "CLINICAL_INTERVENTIONS"
        elif has_pos_mfg:
            doc_label = "MANUFACTURING_ISSUE"
        else:
            doc_label = "BENIGN"

        ex = InputExample(
            text=trunc_text,
            entities=entities,
            classifications=[
                Classification(
                    task="regulatory_category",
                    labels=[
                        "ADVERSE_EVENT",
                        "OPERATIONAL_PROBLEM",
                        "CLINICAL_INTERVENTIONS",
                        "MANUFACTURING_ISSUE",
                        "BENIGN",
                    ],
                    true_label=doc_label,
                )
            ],
        )
        examples.append(ex)

    return examples


def evaluate_gliner2_vigilance(
    classifier: GLiNER2VigilanceClassifier,
    test_records: List[Dict[str, Any]],
    matcher: OntologyMatcher,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Evaluates GLiNER2 on the production vigilance benchmark:
    - AE Recall, AE Precision, False Escalation Rate, Problem Recall
    - IMDRF Exact Code and Annex Grounding Concordance
    - CPU Latency (4 threads) & GPU Latency
    """
    texts = [r.get("narrative", "")[:1500] for r in test_records]
    total_narratives = len(test_records)

    ae_true_reports = 0
    non_ae_reports = 0
    problem_true_reports = 0

    ae_tp = 0
    ae_fp = 0
    non_ae_escalations = 0
    problem_tp = 0

    total_grounded = 0
    imdrf_exact_matches = 0
    imdrf_annex_matches = 0

    print(f"[*] Running batch GLiNER2 inference across {total_narratives:,} narratives...")
    t0_eval = time.perf_counter()
    predictions = classifier.batch_classify_narratives(texts, batch_size=batch_size)
    eval_elapsed = time.perf_counter() - t0_eval

    for idx, rec in enumerate(test_records):
        findings = rec.get("findings", [])
        gold_has_ae = any(
            f.get("category") == "ADVERSE_EVENT" and not f.get("is_negated", False)
            for f in findings
        )
        gold_has_prob = any(
            f.get("category") in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE")
            and not f.get("is_negated", False)
            for f in findings
        )

        true_codes = {
            f.get("imdrf_code", "").upper().strip()
            for f in findings
            if f.get("imdrf_code") and not f.get("is_negated", False)
        }
        true_annexes = {c[0] for c in true_codes if len(c) > 0}

        if gold_has_ae:
            ae_true_reports += 1
        else:
            non_ae_reports += 1

        if gold_has_prob:
            problem_true_reports += 1

        pred = predictions[idx]
        pred_ae = pred["has_adverse_event"]
        pred_prob = pred["has_operational_problem"]

        if pred_ae:
            if gold_has_ae:
                ae_tp += 1
            else:
                ae_fp += 1
                non_ae_escalations += 1

        if pred_prob and gold_has_prob:
            problem_tp += 1

        # Grounding: Use extracted entities directly
        ents = pred["extracted_entities"]
        all_extracted_spans = []
        for cat_name, spans in ents.items():
            for sp in spans:
                all_extracted_spans.append((sp, cat_name))

        for span_text, cat_name in all_extracted_spans:
            cat_enum = CategoryType.ADVERSE_EVENT if cat_name == "adverse_event" else CategoryType.OPERATIONAL_PROBLEM
            grounded = matcher.match_span(span_text, category=cat_enum, threshold=0.35)
            if grounded:
                total_grounded += 1
                pred_code = grounded[0].code.upper().strip()
                pred_annex = pred_code[0] if len(pred_code) > 0 else ""
                if pred_code in true_codes:
                    imdrf_exact_matches += 1
                if pred_annex in true_annexes:
                    imdrf_annex_matches += 1

    ae_recall = ae_tp / max(1, ae_true_reports)
    ae_precision = ae_tp / max(1, (ae_tp + ae_fp))
    false_escalation = non_ae_escalations / max(1, non_ae_reports)
    prob_recall = problem_tp / max(1, problem_true_reports)
    exact_concordance = imdrf_exact_matches / max(1, total_grounded)
    annex_concordance = imdrf_annex_matches / max(1, total_grounded)

    # CPU Latency Benchmark on 4 threads (over 50 test samples)
    print("    Benchmarking GLiNER2 CPU latency on 4 threads...", flush=True)
    bench_samples = texts[:50]
    classifier.model.to("cpu")
    torch.set_num_threads(4)

    bench_lats = []
    for s in bench_samples:
        t0 = time.perf_counter()
        classifier.model.classify_text(s, GLINER2_TASKS)
        classifier.model.extract_entities(s, GLINER2_ENTITY_TYPES)
        bench_lats.append((time.perf_counter() - t0) * 1000.0)

    # Restore to original device
    classifier.model.to(classifier.device)

    p50_lat = float(np.median(bench_lats))
    p95_lat = float(np.percentile(bench_lats, 95))
    mean_lat = float(np.mean(bench_lats))

    return {
        "narrative_adverse_event_recall": round(ae_recall, 4),
        "narrative_ae_precision": round(ae_precision, 4),
        "narrative_false_escalation_rate": round(false_escalation, 4),
        "narrative_problem_recall": round(prob_recall, 4),
        "imdrf_exact_code_concordance": round(exact_concordance, 4),
        "imdrf_annex_concordance": round(annex_concordance, 4),
        "narratives_with_adverse_events": ae_true_reports,
        "narratives_without_adverse_events": non_ae_reports,
        "narratives_with_problems": problem_true_reports,
        "narrative_ae_true_positives": ae_tp,
        "narrative_false_escalations": non_ae_escalations,
        "narrative_problem_true_positives": problem_tp,
        "total_grounded_predictions": total_grounded,
        "imdrf_exact_code_matches": imdrf_exact_matches,
        "imdrf_annex_matches": imdrf_annex_matches,
        "elapsed_evaluation_sec": round(eval_elapsed, 2),
        "latency": {
            "p50_latency_ms": round(p50_lat, 2),
            "p95_latency_ms": round(p95_lat, 2),
            "mean_latency_ms": round(mean_lat, 2),
        },
    }
