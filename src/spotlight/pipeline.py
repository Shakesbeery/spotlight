"""
Orchestrator and end-to-end cascaded pipeline for FDA MAUDE records.
Coordinates preprocessing, deterministic fast triage or optional ONNX student classification,
calibrated ambiguity routing, optional Gemma 4 SLM fallback, ontology grounding, and synthesis.
"""

import os
import time
import warnings
from typing import List, Optional, Union, Generator, Any

from spotlight.schemas import (
    MAUDERecordInput,
    MAUDEExtractionOutput,
    CategoryType,
    ExecutionPath,
    ExtractedFinding,
)
from spotlight.preprocessor import MAUDEPreprocessor
from spotlight.fast_triage import FastTriageEngine
from spotlight.llm_fallback import Gemma4FallbackEngine
from spotlight.component_linker import ComponentLinker, EntityResolver
from spotlight.experimental.honest_router import HonestRouter
from spotlight.ontology import OntologyMatcher


class MAUDEExtractionPipeline:
    """
    Cascaded extraction pipeline for FDA MAUDE narratives.
    Supports deterministic fast-path extraction as well as optional distilled INT8 ONNX
    student classification with calibrated ambiguity routing to Gemma 4 SLM,
    component linkage, and coreference reconciliation.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.80,
        gemma4_endpoint: Optional[str] = None,
        use_mock_slm: bool = True,
        student_model_path: Optional[str] = None,
        student_tokenizer_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        honest_router: Optional[HonestRouter] = None,
    ):
        self.preprocessor = MAUDEPreprocessor()
        self.fast_triage = FastTriageEngine(confidence_threshold=confidence_threshold)
        self.gemma4_fallback = Gemma4FallbackEngine(endpoint_url=gemma4_endpoint)
        self.component_linker = ComponentLinker()
        self.honest_router = honest_router or HonestRouter()
        self.ontology_matcher = OntologyMatcher()
        self.use_mock_slm = use_mock_slm

        # Optional quantized INT8 ONNX student classifier (DeBERTa-v3, DistilBERT, or PubMedBERT)
        self.student_session = None
        self.student_tokenizer = None
        if student_model_path and os.path.exists(student_model_path):
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                self.student_session = ort.InferenceSession(student_model_path, opts, providers=["CPUExecutionProvider"])
                try:
                    self.student_tokenizer = AutoTokenizer.from_pretrained(student_tokenizer_name, local_files_only=True)
                except Exception:
                    self.student_tokenizer = AutoTokenizer.from_pretrained(student_tokenizer_name)
            except Exception as e:
                warnings.warn(
                    f"Failed to load student ONNX model from {student_model_path}: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.student_session = None

    def _bucket_findings(
        self, findings: List[ExtractedFinding]
    ) -> dict:
        """Categorizes a list of findings into target output buckets with IDs and causal links."""
        buckets = {
            CategoryType.OPERATIONAL_PROBLEM: [],
            CategoryType.MANUFACTURING_ISSUE: [],
            CategoryType.ADVERSE_EVENT: [],
            CategoryType.CLINICAL_INTERVENTIONS: [],
            CategoryType.OTHER: [],
        }

        # Deduplicate findings by verbatim_span and category
        seen = set()
        counters = {cat: 1 for cat in CategoryType}
        prefix_map = {
            CategoryType.OPERATIONAL_PROBLEM: "OP",
            CategoryType.MANUFACTURING_ISSUE: "MFG",
            CategoryType.ADVERSE_EVENT: "AE",
            CategoryType.CLINICAL_INTERVENTIONS: "INT",
            CategoryType.OTHER: "OTH",
        }

        for f in findings:
            key = (f.category, f.verbatim_span.lower().strip())
            if key not in seen:
                seen.add(key)
                fid = f.id or f"{prefix_map[f.category]}-{counters[f.category]}"
                counters[f.category] += 1

                # Causal attribution for interventions
                trig = f.triggered_by
                if f.category == CategoryType.CLINICAL_INTERVENTIONS and not trig:
                    if buckets[CategoryType.ADVERSE_EVENT]:
                        trig = buckets[CategoryType.ADVERSE_EVENT][-1].id
                    elif buckets[CategoryType.OPERATIONAL_PROBLEM]:
                        trig = buckets[CategoryType.OPERATIONAL_PROBLEM][-1].id

                finding_with_id = ExtractedFinding(
                    id=fid,
                    category=f.category,
                    verbatim_span=f.verbatim_span,
                    start_char=f.start_char,
                    end_char=f.end_char,
                    temporal_timing=f.temporal_timing,
                    confidence=f.confidence,
                    affected_component=f.affected_component,
                    failure_mode=f.failure_mode,
                    aliases=f.aliases,
                    triggered_by=trig,
                    normalized_terms=f.normalized_terms,
                    details=f.details,
                )
                buckets[f.category].append(finding_with_id)

        return buckets

    def process_record(self, record: MAUDERecordInput) -> MAUDEExtractionOutput:
        """
        Executes cascaded extraction for a single MAUDE report record:
        - Preprocessing & boilerplate stripping
        - Fast triage or optional distilled INT8 ONNX student classification
        - Calibrated three-zone ambiguity routing to Gemma 4 SLM fallback
        - Device component linkage and duplicate reconciliation
        """
        start_time = time.perf_counter()

        # Step 1: Preprocessing & Boilerplate Stripping
        cleaned_narrative = self.preprocessor.strip_boilerplate(record.narrative_text)
        segments = self.preprocessor.segment_text(cleaned_narrative, is_cleaned=True)

        findings = []
        execution_path = ExecutionPath.FAST_PATH_MODERNBERT

        # Step 2: Branch between optional ONNX student classifier and deterministic fast triage
        if self.student_session is not None and len(segments) > 0:
            valid_texts = [s.text.strip() for s in segments if len(s.text.strip()) >= 10]
            if valid_texts:
                import numpy as np

                enc = self.student_tokenizer(
                    valid_texts, max_length=128, padding="longest", truncation=True, return_tensors="np"
                )
                ort_in = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
                logits = self.student_session.run(None, ort_in)[0]
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                preds = np.argmax(logits, axis=-1)

                cat_names = [
                    "BENIGN", "OPERATIONAL_PROBLEM", "ADVERSE_EVENT",
                    "CLINICAL_INTERVENTIONS", "MANUFACTURING_ISSUE"
                ]
                student_findings = []
                for seg_text, p_id, p_dist in zip(valid_texts, preds, probs):
                    cat_name = cat_names[p_id]
                    if cat_name != "BENIGN":
                        cat_enum = getattr(CategoryType, cat_name, CategoryType.OTHER)
                        terms = self.ontology_matcher.match_span(seg_text, category=cat_enum, threshold=0.35)
                        student_findings.append(ExtractedFinding(
                            category=cat_enum,
                            verbatim_span=seg_text,
                            confidence=round(float(p_dist[p_id]), 4),
                            normalized_terms=terms,
                        ))

                # Step 3: Three-Zone Calibrated Ambiguity Routing
                decision = self.honest_router.evaluate_student(
                    narrative=cleaned_narrative,
                    student_findings=student_findings,
                    segment_probs=[p for p in probs],
                    event_type=record.event_type,
                )

                if decision.route_to_slm:
                    slm_findings = self.gemma4_fallback.extract_with_gemma4(
                        narrative=cleaned_narrative,
                        use_mock=self.use_mock_slm,
                    )
                    findings = slm_findings if slm_findings else student_findings
                    execution_path = ExecutionPath.SLM_FALLBACK_GEMMA4
                else:
                    findings = student_findings
                    execution_path = ExecutionPath.STUDENT_PUBMEDBERT_INT8
            else:
                findings, requires_fallback = self.fast_triage.process_segments(segments)
                execution_path = ExecutionPath.FAST_PATH_MODERNBERT
        else:
            # Baseline Fast Triage Path
            findings, requires_fallback = self.fast_triage.process_segments(segments)
            execution_path = ExecutionPath.FAST_PATH_MODERNBERT

            if requires_fallback:
                slm_findings = self.gemma4_fallback.extract_with_gemma4(
                    narrative=cleaned_narrative,
                    use_mock=self.use_mock_slm
                )
                if slm_findings:
                    findings = slm_findings
                    execution_path = ExecutionPath.SLM_FALLBACK_GEMMA4

        # Step 4: Link Named Device Components to Failures
        findings = self.component_linker.link_components_to_findings(cleaned_narrative, findings)

        # Step 5: Reconcile True Coreferent Duplicates (while preserving distinct manifestations)
        findings = EntityResolver.reconcile_duplicates(findings, cleaned_narrative)

        # Step 6: Group findings into discrete categories with IDs
        bucketed = self._bucket_findings(findings)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return MAUDEExtractionOutput(
            mdr_report_key=record.mdr_report_key,
            brand_name=record.brand_name,
            product_code=record.product_code,
            event_type=record.event_type,
            operational_problems=bucketed[CategoryType.OPERATIONAL_PROBLEM],
            manufacturing_issues=bucketed[CategoryType.MANUFACTURING_ISSUE],
            adverse_events=bucketed[CategoryType.ADVERSE_EVENT],
            clinical_interventions=bucketed[CategoryType.CLINICAL_INTERVENTIONS],
            other=bucketed[CategoryType.OTHER],
            execution_path=execution_path,
            processing_time_ms=round(elapsed_ms, 2),
            cleaned_narrative=cleaned_narrative,
        )

    def process_narrative(
        self,
        narrative_text: str,
        mdr_report_key: str = "ADHOC-RECORD",
        brand_name: Optional[str] = None,
        product_code: Optional[str] = None,
        event_type: str = "Unknown",
    ) -> MAUDEExtractionOutput:
        """
        Convenience method to process a raw clinical or device narrative string directly.
        """
        record = MAUDERecordInput(
            mdr_report_key=mdr_report_key,
            brand_name=brand_name,
            product_code=product_code,
            event_type=event_type,
            narrative_text=narrative_text,
        )
        return self.process_record(record)

    def process_batch(
        self, records: Any
    ) -> List[MAUDEExtractionOutput]:
        """Processes a batch of records (raw strings or MAUDERecordInput instances)."""
        outputs = []
        for r in records:
            if isinstance(r, str):
                outputs.append(self.process_narrative(r))
            else:
                outputs.append(self.process_record(r))
        return outputs

    def process_stream(
        self, records: Any
    ) -> Generator[MAUDEExtractionOutput, None, None]:
        """
        Lazily processes and streams extraction outputs one by one.
        Maintains constant memory overhead (<100MB) even across millions of records.
        """
        for r in records:
            if isinstance(r, str):
                yield self.process_narrative(r)
            else:
                yield self.process_record(r)


# Ergonomic public alias for library users
SpotlightExtractor = MAUDEExtractionPipeline
