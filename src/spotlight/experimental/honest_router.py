"""
Honest Routing & Discordance Engine.
Evaluates Fast Path extractions against clinical risk sentinels, semantic score margins,
and category completeness to make transparent, calibrated routing decisions to the SLM path.
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from pydantic import BaseModel, Field

from spotlight.schemas import (
    CategoryType,
    ExtractedFinding,
)


class RoutingDecision(BaseModel):
    """Calibrated, transparent routing decision between Fast Path and SLM."""
    route_to_slm: bool = Field(..., description="True if narrative must be routed to Gemma 4 SLM")
    primary_reason: str = Field(..., description="Justification for routing decision")
    discordance_flags: List[str] = Field(default_factory=list, description="Clinical risk sentinels detected without grounded findings")
    min_confidence_score: float = Field(0.0, description="Lowest confidence score among extracted findings")
    ambiguity_margin: float = Field(1.0, description="Margin between best match and runner-up (delta)")
    is_honest: bool = Field(True, description="True if decision is calibrated rather than heuristic hit/miss")


class HonestRouter:
    """
    Evaluates whether Fast Path extractions are sufficient or if complex syntax,
    unhandled clinical risk, or semantic ambiguity requires Gemma 4 SLM intervention.
    """

    # High-risk clinical sentinel stems: terms indicating potential adverse events or interventions
    SENTINEL_PATTERNS = {
        "vascular_cardiac": re.compile(r"\b(?:aort\w*|pericardi\w*|myocardi\w*|coronary|carotid|atrium|ventric\w*|femoral)\b", re.IGNORECASE),
        "tissue_injury": re.compile(r"\b(?:perforat\w*|dissect\w*|lacerat\w*|ruptur\w*|hemorrhag\w*|bleed\w*|hematom\w*|burn\w*|necros\w*)\b", re.IGNORECASE),
        "physiological_collapse": re.compile(r"\b(?:arrest\w*|asystol\w*|fibrillat\w*|hemodynam\w*|hypotens\w*|shock|infarct\w*|embol\w*|stroke|thromb\w*)\b", re.IGNORECASE),
        "emergent_rescue": re.compile(r"\b(?:icu|resuscitat\w*|cpr|defibrillat\w*|intubat\w*|emergenc\w*|bailout|bail-out|reoperat\w*|laparotom\w*|sternotom\w*|transfus\w*|explant\w*|snare)\b", re.IGNORECASE),
        "fatality": re.compile(r"\b(?:died|expired|deceased|fatal\w*|death)\b", re.IGNORECASE),
    }

    # Negation prefix guard: sentinels preceded by negation do not trigger discordance
    RE_NEGATION_PREFIX = re.compile(r"\b(?:no|not|denies|denied|without|free of|negative for)\s+(?:\w+\s+){0,3}", re.IGNORECASE)

    def __init__(
        self,
        min_acceptable_confidence: float = 0.72,
        min_ambiguity_margin: float = 0.12,
        max_unhandled_sentinels: int = 1,
    ):
        self.min_acceptable_confidence = min_acceptable_confidence
        self.min_ambiguity_margin = min_ambiguity_margin
        self.max_unhandled_sentinels = max_unhandled_sentinels

    def _find_unnegated_sentinels(self, narrative: str) -> List[Tuple[str, str]]:
        """Identifies sentinel terms in narrative that are NOT preceded by negation."""
        matches = []
        for sentinel_group, pattern in self.SENTINEL_PATTERNS.items():
            for m in pattern.finditer(narrative):
                start = m.start()
                match_word = m.group(0).lower()
                # Check preceding window for negation
                window_start = max(0, start - 30)
                prefix = narrative[window_start:start]
                if not self.RE_NEGATION_PREFIX.search(prefix):
                    matches.append((sentinel_group, match_word))
        return matches

    def evaluate(
        self,
        narrative: str,
        fast_path_findings: List[ExtractedFinding],
        event_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RoutingDecision:
        """
        Executes multi-gate honesty assessment on fast-path findings.
        Includes calibrated clinical cascade guards for high-severity events.
        """
        narrative_clean = narrative.strip()
        word_count = len(narrative_clean.split())

        if event_type is None and metadata:
            event_type = metadata.get("event_type")

        clean_event = event_type.strip().capitalize() if event_type else None

        # Gate 0: Extremely short narrative with no content
        if word_count < 8 and not fast_path_findings:
            return RoutingDecision(
                route_to_slm=False,
                primary_reason="Narrative too brief / non-substantive for SLM extraction",
                min_confidence_score=0.0,
            )

        # Gate 1: Zero Findings Extracted on Substantive Narrative (>= 10 words)
        if not fast_path_findings:
            if word_count >= 10:
                sentinels = self._find_unnegated_sentinels(narrative_clean)
                flags = [f"{g}:{w}" for g, w in sentinels]
                return RoutingDecision(
                    route_to_slm=True,
                    primary_reason=f"Fast Path produced zero findings on substantive narrative ({word_count} words)",
                    discordance_flags=flags,
                    min_confidence_score=0.0,
                )
            return RoutingDecision(
                route_to_slm=False,
                primary_reason="Short narrative with no findings",
                min_confidence_score=0.0,
            )

        # Check for mechanical false-positive collision in extracted findings (e.g. 'stroke' in 'mid-stroke')
        for f in fast_path_findings:
            if f.verbatim_span.lower() == "stroke":
                if re.search(r"\b(?:mid|full|half|down|up|cycle|gear)[\-\s]+stroke\b", narrative_clean, re.IGNORECASE):
                    return RoutingDecision(
                        route_to_slm=True,
                        primary_reason="Mechanical Collision: Fast Path extracted neurological stroke on mechanical articulation text",
                        discordance_flags=["COLLISION:mid-stroke"],
                        min_confidence_score=f.confidence,
                    )

        # Separate findings by category, requiring valid normalized ontology codes for clinical grounding
        ae_findings = [
            f for f in fast_path_findings
            if f.category == CategoryType.ADVERSE_EVENT and any(t.code for t in f.normalized_terms)
        ]
        int_findings = [
            f for f in fast_path_findings
            if f.category == CategoryType.CLINICAL_INTERVENTIONS and any(t.code for t in f.normalized_terms)
        ]
        op_findings = [f for f in fast_path_findings if f.category == CategoryType.OPERATIONAL_PROBLEM]
        mfg_findings = [f for f in fast_path_findings if f.category == CategoryType.MANUFACTURING_ISSUE]

        # Check if any extracted clinical finding failed ontology normalization
        unnormalized_clinical = [
            f for f in fast_path_findings
            if f.category in (CategoryType.ADVERSE_EVENT, CategoryType.CLINICAL_INTERVENTIONS)
            and not any(t.code for t in f.normalized_terms)
        ]
        if unnormalized_clinical:
            spans = [f.verbatim_span for f in unnormalized_clinical]
            return RoutingDecision(
                route_to_slm=True,
                primary_reason=f"Clinical Normalization Blindspot: Fast Path detected clinical span(s) {spans} but has no matching IMDRF/MedDRA term code",
                discordance_flags=[f"UNGROUNDED_CODE:{s}" for s in spans],
                min_confidence_score=min(f.confidence for f in unnormalized_clinical),
            )

        # Gate 2: Incomplete Clinical Cascade Guard (High Severity & Isolated Interventions)
        fast_codes = set(t.code.upper() for f in fast_path_findings for t in f.normalized_terms if t.code)
        has_fast_ae = any(c.startswith("E") for c in fast_codes)
        has_fast_op = any(c.startswith("A") or c.startswith("C") for c in fast_codes)
        has_fast_int = any(c.startswith("F") for c in fast_codes)

        if clean_event == "Death":
            has_fatal_grounding = "E0601" in fast_codes or any(
                f.category == CategoryType.ADVERSE_EVENT and any(t in f.verbatim_span.lower() for t in ("death", "died", "expired", "arrest"))
                for f in fast_path_findings
            )
            if not has_fatal_grounding:
                return RoutingDecision(
                    route_to_slm=True,
                    primary_reason="Incomplete Clinical Cascade: Report is marked 'Death' but Fast Path has no grounded fatality or cardiac arrest code",
                    discordance_flags=["UNGROUNDED_DEATH_EVENT"],
                    min_confidence_score=min((f.confidence for f in fast_path_findings), default=0.0),
                )

        if clean_event == "Injury":
            if not has_fast_ae:
                return RoutingDecision(
                    route_to_slm=True,
                    primary_reason="Incomplete Clinical Cascade: Report is marked 'Injury' but Fast Path has no grounded Adverse Event (Annex E code)",
                    discordance_flags=["MISSING_PHYSIOLOGICAL_INJURY"],
                    min_confidence_score=min((f.confidence for f in fast_path_findings), default=0.0),
                )

        # Isolated Intervention Guard (Explant or Rescue without Problem Mechanism)
        if has_fast_int and not has_fast_ae and not has_fast_op:
            return RoutingDecision(
                route_to_slm=True,
                primary_reason="Incomplete Clinical Cascade: Surgical intervention detected without underlying device problem or clinical adverse event",
                discordance_flags=["ISOLATED_INTERVENTION"],
                min_confidence_score=min((f.confidence for f in fast_path_findings), default=0.0),
            )

        # Gate 2: Clinical Sentinel Discordance (The "False Security" Trap)
        # Check if high-risk sentinel terms exist without corresponding AE or Intervention
        sentinels = self._find_unnegated_sentinels(narrative_clean)
        unhandled_flags = []

        for group, word in sentinels:
            # If word is already explained as a device material failure (e.g. 'balloon ruptured' is A0414)
            is_captured_in_op = any(word in f.verbatim_span.lower() for f in op_findings + mfg_findings)
            if is_captured_in_op and word in ("rupture", "ruptured", "rupturing", "burst", "bursting"):
                continue

            if group in ("tissue_injury", "physiological_collapse", "fatality"):
                if not ae_findings:
                    unhandled_flags.append(f"UNGROUNDED_AE:{word}")
            elif group == "vascular_cardiac":
                # Cardiac/vascular space mentioned (e.g. pericardial space) with blood or migration
                if not ae_findings and re.search(r"\b(?:blood|extravasat\w*|migrat\w*|fluid|tamponade)\b", narrative_clean, re.IGNORECASE):
                    unhandled_flags.append(f"UNGROUNDED_AE:{word}")
            elif group == "emergent_rescue":
                if not int_findings:
                    unhandled_flags.append(f"UNGROUNDED_INTERVENTION:{word}")

        # If multiple clinical sentinels are completely ungrounded by fast-path findings:
        if len(unhandled_flags) >= self.max_unhandled_sentinels:
            return RoutingDecision(
                route_to_slm=True,
                primary_reason=f"Clinical Discordance: High-risk clinical sentinels present without grounded findings ({', '.join(unhandled_flags[:3])})",
                discordance_flags=unhandled_flags,
                min_confidence_score=min((f.confidence for f in fast_path_findings), default=0.0),
            )

        # Gate 3: Confidence Score & Semantic Margin Check
        lowest_conf = min((f.confidence for f in fast_path_findings), default=1.0)
        if lowest_conf < self.min_acceptable_confidence:
            return RoutingDecision(
                route_to_slm=True,
                primary_reason=f"Confidence threshold unmet: Lowest finding confidence ({lowest_conf:.2f}) < {self.min_acceptable_confidence}",
                min_confidence_score=lowest_conf,
            )

        # Gate 4: Multi-Finding Category Incompleteness
        # If there's an operational malfunction AND words like 'converted to open' or 'transfused' but 0 interventions
        if op_findings and not int_findings:
            if re.search(r"\b(?:converted to open|laparotomy|reoperation|stent|transfusion)\b", narrative_clean, re.IGNORECASE):
                return RoutingDecision(
                    route_to_slm=True,
                    primary_reason="Category Incompleteness: Malfunction accompanied by ungrounded surgical rescue clause",
                    min_confidence_score=lowest_conf,
                )

        # All gates passed: Fast path is genuinely confident and comprehensive
        return RoutingDecision(
            route_to_slm=False,
            primary_reason="Fast Path findings are confident, concordant, and clinically complete",
            min_confidence_score=lowest_conf,
            is_honest=True,
        )

    def evaluate_student(
        self,
        narrative: str,
        student_findings: List[ExtractedFinding],
        segment_probs: Optional[List[Any]] = None,
        event_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ae_uncertainty_bounds: Tuple[float, float] = (0.35, 0.85),
    ) -> RoutingDecision:
        """
        Three-zone calibrated ambiguity routing for distilled student models:
        - Zone 1 (High Confidence): Predictions exceed upper bound (P >= 0.85) or clear benign -> Auto-resolve.
        - Zone 2 (Borderline Ambiguity): 0.35 <= P(AE) < 0.85 or tight class margin -> Route to Gemma 4 SLM.
        - Zone 3 (Low Confidence / Non-event): Clear benign / non-AE without sentinels -> Auto-resolve.
        """
        # Step 1: Probability Uncertainty Check
        if segment_probs:
            ae_low, ae_high = ae_uncertainty_bounds
            for idx, probs in enumerate(segment_probs):
                p_list = [float(x) for x in probs]
                if len(p_list) >= 3:
                    p_ae = p_list[2]  # Adverse event index
                    sorted_p = sorted(p_list, reverse=True)
                    margin = (sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0

                    if ae_low <= p_ae < ae_high:
                        return RoutingDecision(
                            route_to_slm=True,
                            primary_reason=f"Student Ambiguity Zone: Clause {idx} has P(AE)={p_ae:.3f} within uncertainty window [{ae_low}, {ae_high})",
                            discordance_flags=[f"UNCERTAIN_AE_PROB:{p_ae:.2f}"],
                            min_confidence_score=p_ae,
                            ambiguity_margin=round(margin, 3),
                        )
                    if p_ae >= ae_low and margin < self.min_ambiguity_margin:
                        return RoutingDecision(
                            route_to_slm=True,
                            primary_reason=f"Student Ambiguity Zone: Clause {idx} has tight decision margin ({margin:.3f} < {self.min_ambiguity_margin})",
                            discordance_flags=[f"LOW_DECISION_MARGIN:{margin:.2f}"],
                            min_confidence_score=p_ae,
                            ambiguity_margin=round(margin, 3),
                        )

        # Step 2: Evaluate clinical sentinels, collision guards, and completeness
        return self.evaluate(
            narrative=narrative,
            fast_path_findings=student_findings,
            event_type=event_type,
            metadata=metadata,
        )
