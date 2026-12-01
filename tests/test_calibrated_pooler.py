"""
Unit tests for CalibratedNarrativePooler.
Verifies calibrated consensus, margin thresholding, and false-escalation suppression.
"""

import pytest
from spotlight.experimental.production_evaluator import (
    CAT2ID,
    CalibratedNarrativePooler,
)


@pytest.fixture
def pooler():
    return CalibratedNarrativePooler(
        tau_high=0.85,
        tau_ae=0.70,
        margin_delta=0.15,
        consensus_threshold=0.50,
        consensus_min_clauses=2,
        problem_threshold=0.50,
    )


def make_prob_vector(ae=0.0, op=0.0, benign=0.9, mfg=0.0, clinical_int=0.0):
    """Utility to build a normalized 5-class probability vector."""
    vec = [0.0] * 5
    vec[CAT2ID["BENIGN"]] = benign
    vec[CAT2ID["OPERATIONAL_PROBLEM"]] = op
    vec[CAT2ID["ADVERSE_EVENT"]] = ae
    vec[CAT2ID["CLINICAL_INTERVENTIONS"]] = clinical_int
    vec[CAT2ID["MANUFACTURING_ISSUE"]] = mfg
    total = sum(vec)
    return [v / total for v in vec]


def test_single_clause_high_confidence(pooler):
    """P(AE) >= 0.85 triggers single-clause high-confidence alert."""
    texts = [
        "Procedure initiated under fluoroscopy.",
        "The patient experienced sudden cardiac arrest during catheter advancement.",
        "The patient was successfully resuscitated.",
    ]
    probs = [
        make_prob_vector(benign=0.95),
        make_prob_vector(ae=0.92, benign=0.05),
        make_prob_vector(clinical_int=0.70, benign=0.20),
    ]

    decision = pooler.pool_narrative(texts, probs)
    assert decision.has_adverse_event
    assert decision.pooling_mechanism == "single_clause_high_confidence"
    assert 1 in decision.qualifying_clause_indices


def test_margin_thresholding(pooler):
    """P(AE) >= 0.70 with margin >= 0.15 triggers alert even without reaching 0.85."""
    texts = [
        "Patient underwent stent placement.",
        "A large retroperitoneal hematoma formed at the femoral puncture site.",
    ]
    probs = [
        make_prob_vector(benign=0.90),
        make_prob_vector(ae=0.75, benign=0.20, op=0.05),  # Margin = 0.75 - 0.20 = 0.55 >= 0.15
    ]

    decision = pooler.pool_narrative(texts, probs)
    assert decision.has_adverse_event
    assert decision.pooling_mechanism in ("margin_thresholding", "gated_semantic_consensus")


def test_spurious_single_clause_suppressed(pooler):
    """A single clause with noisy P(AE)=0.55 but no margin and no consensus is suppressed."""
    texts = [
        "The packaging was inspected prior to opening.",
        "The physician noticed resistance during wire advancement.",
        "The procedure was completed with an alternative device.",
    ]
    # Noisy clause has tight competition with BENIGN/OP
    probs = [
        make_prob_vector(benign=0.95),
        make_prob_vector(ae=0.55, benign=0.40, op=0.05),  # Below tau_ae (0.70), and single clause
        make_prob_vector(benign=0.90),
    ]

    decision = pooler.pool_narrative(texts, probs)
    # Boolean any() would have alerted; calibrated pooler suppresses!
    assert not decision.has_adverse_event
    assert decision.pooling_mechanism == "negative"


def test_multi_clause_consensus(pooler):
    """Two moderate clauses (P(AE) >= 0.50) achieve consensus alert."""
    texts = [
        "Device was introduced through femoral artery.",
        "Patient reported severe chest pain and diaphoresis.",
        "ECG showed acute ST-elevation changes.",
    ]
    probs = [
        make_prob_vector(benign=1.0),
        make_prob_vector(ae=0.55, benign=0.45),
        make_prob_vector(ae=0.58, benign=0.42),
    ]

    decision = pooler.pool_narrative(texts, probs)
    assert decision.has_adverse_event
    assert decision.pooling_mechanism == "multi_clause_consensus"


def test_negation_boilerplate_protection(pooler):
    """Explicit declaration of no patient injury is strictly prevented from triggering alert."""
    texts = [
        "The balloon ruptured during inflation at 12 atmospheres.",
        "There was no patient injury or adverse event reported.",
    ]
    probs = [
        make_prob_vector(op=0.92, benign=0.05),
        make_prob_vector(ae=0.88, benign=0.10),  # High AE prob due to word tokens, but negated!
    ]

    decision = pooler.pool_narrative(texts, probs)
    assert not decision.has_adverse_event
    assert decision.has_device_problem


def test_operational_problem_detection(pooler):
    """Malfunctions with P(OP) >= 0.50 trigger problem alert."""
    texts = [
        "The distal tip separated in vivo during withdrawal.",
    ]
    probs = [
        make_prob_vector(op=0.88, benign=0.10),
    ]

    decision = pooler.pool_narrative(texts, probs)
    assert decision.has_device_problem
    assert not decision.has_adverse_event
