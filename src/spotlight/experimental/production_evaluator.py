"""
Production-Aligned Vigilance Evaluator for Medical Device Adverse Event Surveillance.

Computes report-level vigilance metrics across raw, ontology-gated, and calibrated pooling tiers:
- Narrative Adverse Event Recall (report-level injury detection sensitivity)
- Narrative Operational Problem Recall (report-level malfunction detection sensitivity)
- Narrative False Escalation Rate & Precision (false-positive alert rate on non-injury reports)
- IMDRF Code Concordance (exact and Annex-level grounding agreement via OntologyMatcher)
- Calibrated Narrative Pooling (thresholding tau, margin delta, and multi-clause consensus)
"""

from typing import List, Dict, Any, Optional, Tuple, Sequence
import time
from pydantic import BaseModel, Field

from spotlight.preprocessor import MAUDEPreprocessor
from spotlight.ontology import OntologyMatcher
from spotlight.schemas import CategoryType

CATEGORIES = [
    "BENIGN",
    "OPERATIONAL_PROBLEM",
    "ADVERSE_EVENT",
    "CLINICAL_INTERVENTIONS",
    "MANUFACTURING_ISSUE",
]
CAT2ID = {c: i for i, c in enumerate(CATEGORIES)}
ID2CAT = {i: c for i, c in enumerate(CATEGORIES)}


class NarrativePoolingDecision(BaseModel):
    """Calibrated narrative-level alert decision."""
    has_adverse_event: bool
    has_device_problem: bool
    ae_confidence: float = 0.0
    problem_confidence: float = 0.0
    pooling_mechanism: str = "negative"
    qualifying_clause_indices: List[int] = Field(default_factory=list)


class CalibratedNarrativePooler:
    """
    Calibrated narrative-level aggregator for clause probability distributions.
    Replaces naive Boolean any() pooling with multi-clause calibrated rules:
    - High-Confidence Single Clause: P(AE) >= tau_high (0.85) and passes negation boilerplate.
    - Calibrated Margin Thresholding: P(AE) >= tau_ae (0.70) and P(AE) - max(P(OP), P(MFG), P(BENIGN)) >= delta (0.15).
    - Multi-Clause Consensus: Multiple clauses (>= 2) with moderate AE evidence (P(AE) >= 0.50).
    - Gated Semantic Consensus: Clause has P(AE) >= tau_ae (0.70) and grounds to an official IMDRF Annex E/F term.
    """

    def __init__(
        self,
        tau_high: float = 0.85,
        tau_ae: float = 0.70,
        margin_delta: float = 0.15,
        consensus_threshold: float = 0.50,
        consensus_min_clauses: int = 2,
        problem_threshold: float = 0.50,
        matcher: Optional[OntologyMatcher] = None,
    ):
        self.tau_high = tau_high
        self.tau_ae = tau_ae
        self.margin_delta = margin_delta
        self.consensus_threshold = consensus_threshold
        self.consensus_min_clauses = consensus_min_clauses
        self.problem_threshold = problem_threshold
        self.matcher = matcher or OntologyMatcher()
        self.negation_boilerplate = [
            "no adverse", "no patient injury", "no patient harm",
            "no complications", "no adverse effect", "no harm",
            "no patient sequela", "no injury", "no clinically significant",
            "no report of death or injury", "no known adverse",
        ]

    def pool_narrative(
        self,
        segment_texts: List[str],
        segment_probs: Sequence[Any],
    ) -> NarrativePoolingDecision:
        """
        Evaluates segment probability distributions and texts for a narrative
        to determine calibrated narrative-level AE and Problem alerts.
        """
        if not segment_texts or not segment_probs:
            return NarrativePoolingDecision(
                has_adverse_event=False,
                has_device_problem=False,
                ae_confidence=0.0,
                problem_confidence=0.0,
                pooling_mechanism="empty",
            )

        ae_idx = CAT2ID.get("ADVERSE_EVENT", 2)
        op_idx = CAT2ID.get("OPERATIONAL_PROBLEM", 1)
        mfg_idx = CAT2ID.get("MANUFACTURING_ISSUE", 4)
        benign_idx = CAT2ID.get("BENIGN", 0)
        int_idx = CAT2ID.get("CLINICAL_INTERVENTIONS", 3)

        max_ae_conf = 0.0
        max_prob_conf = 0.0
        qualifying_indices: List[int] = []
        moderate_ae_clauses: List[int] = []

        has_ae = False
        mechanism = "negative"

        for idx, (text, probs) in enumerate(zip(segment_texts, segment_probs)):
            p_ae = float(probs[ae_idx])
            p_op = float(probs[op_idx])
            p_mfg = float(probs[mfg_idx]) if len(probs) > mfg_idx else 0.0
            p_benign = float(probs[benign_idx])
            p_int = float(probs[int_idx]) if len(probs) > int_idx else 0.0

            max_ae_conf = max(max_ae_conf, p_ae)
            max_prob_conf = max(max_prob_conf, p_op, p_mfg)

            text_lower = text.lower()
            is_negated = any(b in text_lower for b in self.negation_boilerplate)
            if is_negated:
                continue

            # Track moderate evidence for multi-clause consensus
            if p_ae >= self.consensus_threshold or (p_ae >= 0.40 and p_int >= 0.40):
                moderate_ae_clauses.append(idx)

            # Rule 1: High Confidence Single Clause
            if p_ae >= self.tau_high:
                has_ae = True
                mechanism = "single_clause_high_confidence"
                qualifying_indices.append(idx)
                continue

            # Rule 2: Margin Thresholding
            other_max = max(p_op, p_mfg, p_benign)
            if p_ae >= self.tau_ae and (p_ae - other_max) >= self.margin_delta:
                has_ae = True
                if mechanism == "negative":
                    mechanism = "margin_thresholding"
                qualifying_indices.append(idx)
                continue

            # Rule 3: Gated Semantic Consensus (moderate confidence confirmed by official IMDRF code)
            if p_ae >= self.tau_ae:
                m_e = self.matcher.match_span(text, category=CategoryType.ADVERSE_EVENT, threshold=0.30)
                m_f = self.matcher.match_span(text, category=CategoryType.CLINICAL_INTERVENTIONS, threshold=0.30)
                if m_e or m_f:
                    has_ae = True
                    if mechanism == "negative":
                        mechanism = "gated_semantic_consensus"
                    qualifying_indices.append(idx)

        # Rule 4: Multi-Clause Consensus (>= consensus_min_clauses clauses with moderate AE evidence)
        if not has_ae and len(moderate_ae_clauses) >= self.consensus_min_clauses:
            has_ae = True
            mechanism = "multi_clause_consensus"
            qualifying_indices = moderate_ae_clauses

        # Problem alert: operational problem or manufacturing defect >= threshold
        has_problem = max_prob_conf >= self.problem_threshold

        return NarrativePoolingDecision(
            has_adverse_event=has_ae,
            has_device_problem=has_problem,
            ae_confidence=round(max_ae_conf, 4),
            problem_confidence=round(max_prob_conf, 4),
            pooling_mechanism=mechanism,
            qualifying_clause_indices=qualifying_indices,
        )


class ProductionVigilanceScorecard(BaseModel):
    """Production evaluation metrics aligned with FDA post-market surveillance."""
    total_test_narratives: int
    narratives_with_adverse_events: int
    narratives_with_problems: int
    narratives_without_adverse_events: int

    # Narrative Adverse Event Recall (Raw Student)
    narrative_adverse_event_recall: float
    narrative_ae_true_positives: int
    narrative_ae_false_negatives: int

    # Narrative Operational Problem Recall
    narrative_problem_recall: float
    narrative_problem_true_positives: int
    narrative_problem_false_negatives: int

    # Narrative False Escalation Rate & Precision (Raw Student)
    narrative_false_escalation_rate: float
    narrative_false_escalations: int
    narrative_ae_precision: float

    # IMDRF Code Concordance
    total_grounded_predictions: int
    imdrf_exact_code_matches: int
    imdrf_exact_code_concordance: float
    imdrf_annex_matches: int
    imdrf_annex_concordance: float

    # Semantic Ontology-Gated Surveillance Metrics
    gated_narrative_ae_recall: Optional[float] = None
    gated_narrative_ae_precision: Optional[float] = None
    gated_narrative_false_escalation_rate: Optional[float] = None
    gated_narrative_ae_true_positives: Optional[int] = None
    gated_narrative_ae_false_negatives: Optional[int] = None
    gated_narrative_false_escalations: Optional[int] = None

    # Calibrated Narrative Pooling Surveillance Metrics
    calibrated_narrative_ae_recall: Optional[float] = None
    calibrated_narrative_ae_precision: Optional[float] = None
    calibrated_narrative_false_escalation_rate: Optional[float] = None
    calibrated_narrative_ae_true_positives: Optional[int] = None
    calibrated_narrative_ae_false_negatives: Optional[int] = None
    calibrated_narrative_false_escalations: Optional[int] = None
    calibrated_narrative_problem_recall: Optional[float] = None

    elapsed_evaluation_sec: float


class ProductionVigilanceEvaluator:
    """Evaluates student models against production report-level regulatory objectives."""

    def __init__(
        self,
        model_or_session: Any,
        tokenizer: Any,
        preprocessor: Optional[MAUDEPreprocessor] = None,
        matcher: Optional[OntologyMatcher] = None,
        pooler: Optional[CalibratedNarrativePooler] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
    ):
        self.model = model_or_session
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor or MAUDEPreprocessor()
        self.matcher = matcher or OntologyMatcher()
        self.pooler = pooler or CalibratedNarrativePooler(matcher=self.matcher)
        self.batch_size = batch_size
        self.is_onnx = hasattr(self.model, "run")

        if device is None and not self.is_onnx:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device or "cpu"

        if not self.is_onnx and hasattr(self.model, "to"):
            self.model.to(self.device)
            self.model.eval()

    def evaluate_narratives(
        self,
        test_records: List[Dict[str, Any]],
    ) -> ProductionVigilanceScorecard:
        """
        Runs complete production evaluation on held-out MAUDE narratives:
        1. Segments each narrative.
        2. Runs batch forward inference on clauses with softmax probabilities.
        3. Aggregates predictions across Raw, Gated, and Calibrated Pooling tiers.
        4. Grounds positive findings via OntologyMatcher to evaluate code concordance.
        """
        t0 = time.perf_counter()

        narrative_segment_slices: List[Tuple[int, int]] = []
        all_segments_text: List[str] = []

        for rec in test_records:
            text = rec.get("narrative", "")
            segments = self.preprocessor.segment_text(text)
            valid_segs = [s.text.strip() for s in segments if len(s.text.strip()) >= 10]
            start_idx = len(all_segments_text)
            all_segments_text.extend(valid_segs)
            end_idx = len(all_segments_text)
            narrative_segment_slices.append((start_idx, end_idx))

        print(f"[*] Running inference on {len(all_segments_text)} segments from {len(test_records)} narratives...")
        pred_labels, pred_probs = self._predict_segments_with_probs(all_segments_text)

        total_narratives = len(test_records)
        true_ae_narratives = 0
        true_op_narratives = 0
        no_ae_narratives = 0

        # Raw Student Counters
        ae_true_positives = 0
        ae_false_negatives = 0
        op_true_positives = 0
        op_false_negatives = 0
        false_escalations = 0
        predicted_ae_narratives = 0

        # Grounding metrics (Metric 5)
        total_grounded_pred = 0
        exact_code_matches = 0
        annex_matches = 0

        # Gated AE Counters
        gated_ae_true_positives = 0
        gated_ae_false_negatives = 0
        gated_false_escalations = 0
        gated_predicted_ae_narratives = 0

        # Calibrated Pooling Counters
        calibrated_ae_true_positives = 0
        calibrated_ae_false_negatives = 0
        calibrated_false_escalations = 0
        calibrated_predicted_ae_narratives = 0
        calibrated_op_true_positives = 0
        calibrated_op_false_negatives = 0

        negation_boilerplate = [
            "no adverse", "no patient injury", "no patient harm", 
            "no complications", "no adverse effect", "no harm", 
            "no patient sequela", "no injury", "no clinically significant",
            "no report of death or injury", "no known adverse"
        ]

        for i, rec in enumerate(test_records):
            findings = rec.get("findings", [])
            has_true_ae = any(f.get("category") == "ADVERSE_EVENT" and not f.get("is_negated", False) for f in findings)
            has_true_op = any(f.get("category") in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE") and not f.get("is_negated", False) for f in findings)

            true_codes = {f.get("imdrf_code", "").upper().strip() for f in findings if f.get("imdrf_code") and not f.get("is_negated", False)}
            true_annexes = {c[0] for c in true_codes if len(c) > 0}

            if has_true_ae:
                true_ae_narratives += 1
            else:
                no_ae_narratives += 1

            if has_true_op:
                true_op_narratives += 1

            start_idx, end_idx = narrative_segment_slices[i]
            rec_preds = pred_labels[start_idx:end_idx] if end_idx > start_idx else []
            rec_probs = pred_probs[start_idx:end_idx] if end_idx > start_idx else []
            rec_texts = all_segments_text[start_idx:end_idx] if end_idx > start_idx else []

            # 1. Raw Student Predictions
            has_pred_ae = any(ID2CAT[p] == "ADVERSE_EVENT" for p in rec_preds)
            has_pred_op = any(ID2CAT[p] in ("OPERATIONAL_PROBLEM", "MANUFACTURING_ISSUE") for p in rec_preds)

            if has_pred_ae:
                predicted_ae_narratives += 1

            if has_true_ae:
                if has_pred_ae:
                    ae_true_positives += 1
                else:
                    ae_false_negatives += 1
            else:
                if has_pred_ae:
                    false_escalations += 1

            if has_true_op:
                if has_pred_op:
                    op_true_positives += 1
                else:
                    op_false_negatives += 1

            # 2. Gated Student Predictions
            has_gated_ae = False
            for seg_idx, p in enumerate(rec_preds):
                if ID2CAT[p] == "ADVERSE_EVENT":
                    seg_text = rec_texts[seg_idx]
                    seg_lower = seg_text.lower()
                    if any(b in seg_lower for b in negation_boilerplate):
                        continue
                    m_e = self.matcher.match_span(seg_text, category=CategoryType.ADVERSE_EVENT, threshold=0.30)
                    m_f = self.matcher.match_span(seg_text, category=CategoryType.CLINICAL_INTERVENTIONS, threshold=0.30)
                    if m_e or m_f:
                        has_gated_ae = True
                        break

            if has_gated_ae:
                gated_predicted_ae_narratives += 1

            if has_true_ae:
                if has_gated_ae:
                    gated_ae_true_positives += 1
                else:
                    gated_ae_false_negatives += 1
            else:
                if has_gated_ae:
                    gated_false_escalations += 1

            # 3. Calibrated Pooling
            pool_decision = self.pooler.pool_narrative(rec_texts, rec_probs)
            if pool_decision.has_adverse_event:
                calibrated_predicted_ae_narratives += 1

            if has_true_ae:
                if pool_decision.has_adverse_event:
                    calibrated_ae_true_positives += 1
                else:
                    calibrated_ae_false_negatives += 1
            else:
                if pool_decision.has_adverse_event:
                    calibrated_false_escalations += 1

            if has_true_op:
                if pool_decision.has_device_problem:
                    calibrated_op_true_positives += 1
                else:
                    calibrated_op_false_negatives += 1

            # IMDRF Grounding Concordance
            for seg_idx, p in enumerate(rec_preds):
                cat_name = ID2CAT[p]
                if cat_name != "BENIGN":
                    seg_text = rec_texts[seg_idx]
                    category_enum = getattr(CategoryType, cat_name, CategoryType.OTHER)
                    grounded_terms = self.matcher.match_span(seg_text, category=category_enum, threshold=0.35)

                    if grounded_terms:
                        total_grounded_pred += 1
                        pred_code = grounded_terms[0].code.upper().strip()
                        pred_annex = pred_code[0] if len(pred_code) > 0 else ""

                        if pred_code in true_codes:
                            exact_code_matches += 1
                        if pred_annex in true_annexes:
                            annex_matches += 1

        elapsed = time.perf_counter() - t0

        ae_recall = round(ae_true_positives / max(1, true_ae_narratives), 4)
        op_recall = round(op_true_positives / max(1, true_op_narratives), 4)
        false_esc_rate = round(false_escalations / max(1, no_ae_narratives), 4)
        ae_precision = round(ae_true_positives / max(1, predicted_ae_narratives), 4)

        exact_concordance = round(exact_code_matches / max(1, total_grounded_pred), 4)
        annex_concordance = round(annex_matches / max(1, total_grounded_pred), 4)

        gated_recall = round(gated_ae_true_positives / max(1, true_ae_narratives), 4)
        gated_precision = round(gated_ae_true_positives / max(1, gated_predicted_ae_narratives), 4)
        gated_false_esc = round(gated_false_escalations / max(1, no_ae_narratives), 4)

        cal_recall = round(calibrated_ae_true_positives / max(1, true_ae_narratives), 4)
        cal_precision = round(calibrated_ae_true_positives / max(1, calibrated_predicted_ae_narratives), 4)
        cal_false_esc = round(calibrated_false_escalations / max(1, no_ae_narratives), 4)
        cal_op_recall = round(calibrated_op_true_positives / max(1, true_op_narratives), 4)

        return ProductionVigilanceScorecard(
            total_test_narratives=total_narratives,
            narratives_with_adverse_events=true_ae_narratives,
            narratives_with_problems=true_op_narratives,
            narratives_without_adverse_events=no_ae_narratives,
            narrative_adverse_event_recall=ae_recall,
            narrative_ae_true_positives=ae_true_positives,
            narrative_ae_false_negatives=ae_false_negatives,
            narrative_problem_recall=op_recall,
            narrative_problem_true_positives=op_true_positives,
            narrative_problem_false_negatives=op_false_negatives,
            narrative_false_escalation_rate=false_esc_rate,
            narrative_false_escalations=false_escalations,
            narrative_ae_precision=ae_precision,
            total_grounded_predictions=total_grounded_pred,
            imdrf_exact_code_matches=exact_code_matches,
            imdrf_exact_code_concordance=exact_concordance,
            imdrf_annex_matches=annex_matches,
            imdrf_annex_concordance=annex_concordance,
            gated_narrative_ae_recall=gated_recall,
            gated_narrative_ae_precision=gated_precision,
            gated_narrative_false_escalation_rate=gated_false_esc,
            gated_narrative_ae_true_positives=gated_ae_true_positives,
            gated_narrative_ae_false_negatives=gated_ae_false_negatives,
            gated_narrative_false_escalations=gated_false_escalations,
            calibrated_narrative_ae_recall=cal_recall,
            calibrated_narrative_ae_precision=cal_precision,
            calibrated_narrative_false_escalation_rate=cal_false_esc,
            calibrated_narrative_ae_true_positives=calibrated_ae_true_positives,
            calibrated_narrative_ae_false_negatives=calibrated_ae_false_negatives,
            calibrated_narrative_false_escalations=calibrated_false_escalations,
            calibrated_narrative_problem_recall=cal_op_recall,
            elapsed_evaluation_sec=round(elapsed, 2),
        )

    def _predict_segments_with_probs(self, texts: List[str]) -> Tuple[List[int], List[Any]]:
        if not texts:
            return [], []

        import numpy as np

        # ONNX Runtime Branch
        if self.is_onnx:
            all_preds = []
            all_probs = []
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i : i + self.batch_size]
                enc = self.tokenizer(chunk, max_length=128, padding="longest", truncation=True, return_tensors="np")
                ort_in = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
                logits = self.model.run(None, ort_in)[0]
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                preds = np.argmax(logits, axis=-1).tolist()
                all_preds.extend(preds)
                all_probs.extend([p for p in probs])
            return all_preds, all_probs

        # PyTorch Branch
        import torch
        from torch.utils.data import DataLoader
        from spotlight.experimental.student_trainer import DynamicBatchCollator

        collator = DynamicBatchCollator(pad_token_id=self.tokenizer.pad_token_id or 0)
        encodings = self.tokenizer(texts, max_length=128, truncation=True, padding=False)
        samples = [
            {"input_ids": encodings["input_ids"][i], "attention_mask": encodings["attention_mask"][i], "label": 0}
            for i in range(len(texts))
        ]

        loader = DataLoader(samples, batch_size=self.batch_size, shuffle=False, collate_fn=collator)
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                preds = np.argmax(probs, axis=-1).tolist()
                all_preds.extend(preds)
                all_probs.extend([p for p in probs])

        return all_preds, all_probs
