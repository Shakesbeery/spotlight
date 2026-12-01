"""
Unit tests for HonestRouter and calibrated safety gates.
"""

import pytest
from spotlight.schemas import (
    CategoryType,
    ExtractedFinding,
    GroundedOntologyTerm,
    TemporalTiming,
)
from spotlight.experimental.honest_router import HonestRouter


@pytest.fixture
def router():
    return HonestRouter()


def test_gate_0_short_narrative(router):
    decision = router.evaluate("Device broke.", [])
    assert not decision.route_to_slm
    assert "too brief" in decision.primary_reason


def test_gate_1_zero_findings_substantive(router):
    narrative = (
        "The patient was admitted for an elective procedure. During catheter insertion, "
        "complications were reported and the procedure was aborted."
    )
    decision = router.evaluate(narrative, [])
    assert decision.route_to_slm
    assert "zero findings on substantive narrative" in decision.primary_reason


def test_mechanical_collision_guard(router):
    narrative = "The stapler jammed during mid-stroke and could not be unclamped."
    finding = ExtractedFinding(
        category=CategoryType.ADVERSE_EVENT,
        verbatim_span="stroke",
        normalized_terms=[
            GroundedOntologyTerm(code="E2301", preferred_term="Thrombosis / Stroke", ontology="IMDRF_Annex_E", similarity_score=1.0)
        ],
        confidence=0.95,
        temporal_timing=TemporalTiming.INTRA_USE,
    )
    decision = router.evaluate(narrative, [finding])
    assert decision.route_to_slm
    assert "Mechanical Collision" in decision.primary_reason


def test_clinical_normalization_blindspot(router):
    narrative = "Following the procedure, the patient expired due to complications."
    finding = ExtractedFinding(
        category=CategoryType.ADVERSE_EVENT,
        verbatim_span="patient expired",
        normalized_terms=[],  # Unnormalized!
        confidence=0.90,
        temporal_timing=TemporalTiming.POST_USE,
    )
    decision = router.evaluate(narrative, [finding])
    assert decision.route_to_slm
    assert "Clinical Normalization Blindspot" in decision.primary_reason


def test_incomplete_clinical_cascade_injury(router):
    # Injury report where Fast Path only found an explant (F1903) but no tissue injury
    narrative = "The sling eroded into surrounding tissue. The device was explanted."
    finding = ExtractedFinding(
        category=CategoryType.CLINICAL_INTERVENTIONS,
        verbatim_span="device was explanted",
        normalized_terms=[
            GroundedOntologyTerm(code="F1903", preferred_term="Device Explanted", ontology="IMDRF_Annex_F", similarity_score=0.95)
        ],
        confidence=0.95,
        temporal_timing=TemporalTiming.POST_USE,
    )
    decision = router.evaluate(narrative, [finding], event_type="Injury")
    assert decision.route_to_slm
    assert "Incomplete Clinical Cascade" in decision.primary_reason
    assert "Injury" in decision.primary_reason


def test_incomplete_clinical_cascade_death(router):
    # Death report where Fast Path only found a device break
    narrative = "The lead fractured during therapy delivery. The patient died."
    finding = ExtractedFinding(
        category=CategoryType.OPERATIONAL_PROBLEM,
        verbatim_span="lead fractured",
        normalized_terms=[
            GroundedOntologyTerm(code="A040101", preferred_term="Fracture", ontology="IMDRF_Annex_A", similarity_score=0.95)
        ],
        confidence=0.95,
        temporal_timing=TemporalTiming.INTRA_USE,
    )
    decision = router.evaluate(narrative, [finding], event_type="Death")
    assert decision.route_to_slm
    assert "Incomplete Clinical Cascade" in decision.primary_reason
    assert "Death" in decision.primary_reason


def test_isolated_intervention_guard(router):
    # Explant alone without event_type specified and without mechanism
    narrative = "The surgeon retrieved the fragment from the cavity."
    finding = ExtractedFinding(
        category=CategoryType.CLINICAL_INTERVENTIONS,
        verbatim_span="retrieved the fragment",
        normalized_terms=[
            GroundedOntologyTerm(code="F1903", preferred_term="Fragment Retrieval", ontology="IMDRF_Annex_F", similarity_score=0.90)
        ],
        confidence=0.90,
        temporal_timing=TemporalTiming.INTRA_USE,
    )
    decision = router.evaluate(narrative, [finding])
    assert decision.route_to_slm
    assert "intervention" in decision.primary_reason.lower()


def test_confident_fast_path(router):
    # Complete, unambiguous device malfunction
    narrative = "The balloon ruptured during inflation. No patient complications occurred."
    finding = ExtractedFinding(
        category=CategoryType.OPERATIONAL_PROBLEM,
        verbatim_span="balloon ruptured",
        normalized_terms=[
            GroundedOntologyTerm(code="A0414", preferred_term="Material Split / Rupture", ontology="IMDRF_Annex_A", similarity_score=0.95)
        ],
        confidence=0.95,
        temporal_timing=TemporalTiming.INTRA_USE,
    )
    decision = router.evaluate(narrative, [finding], event_type="Malfunction")
    assert not decision.route_to_slm
    assert "Fast Path findings are confident" in decision.primary_reason
