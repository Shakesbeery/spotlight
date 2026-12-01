"""
Tests for MAUDEExtractionPipeline with optional distilled INT8 ONNX student models
and calibrated HonestRouter ambiguity routing.
"""

import os
from unittest.mock import MagicMock
import pytest

from spotlight.pipeline import MAUDEExtractionPipeline
from spotlight.schemas import MAUDERecordInput, ExecutionPath

STUDENT_ONNX_PATH = os.environ.get("SPOTLIGHT_STUDENT_ONNX_PATH", "")


def test_pipeline_with_mocked_student_autonomous_resolution():
    """Verifies confident student predictions resolve autonomously without SLM fallback."""
    np = pytest.importorskip("numpy")

    pipeline = MAUDEExtractionPipeline(use_mock_slm=True)

    mock_tokenizer = MagicMock(
        return_value={
            "input_ids": np.ones((2, 8), dtype=np.int64),
            "attention_mask": np.ones((2, 8), dtype=np.int64),
        }
    )
    # Clause 0: high-confidence OPERATIONAL_PROBLEM (index 1); Clause 1: BENIGN (index 0)
    mock_session = MagicMock()
    mock_session.run.return_value = [
        np.array(
            [
                [-4.0, 5.0, -5.0, -5.0, -5.0],
                [5.0, -4.0, -5.0, -5.0, -5.0],
            ],
            dtype=np.float32,
        )
    ]

    pipeline.student_session = mock_session
    pipeline.student_tokenizer = mock_tokenizer

    record = MAUDERecordInput(
        mdr_report_key="STUDENT-UNIT-001",
        brand_name="AeroSeal Introducer",
        product_code="DYB",
        event_type="Malfunction",
        narrative_text=(
            "The balloon ruptured during inflation under pressure. "
            "No patient injury or adverse events occurred."
        ),
    )

    output = pipeline.process_record(record)
    assert output.mdr_report_key == "STUDENT-UNIT-001"
    assert output.execution_path == ExecutionPath.STUDENT_PUBMEDBERT_INT8
    assert len(output.operational_problems) == 1
    assert len(output.adverse_events) == 0


def test_pipeline_with_mocked_student_routes_ambiguous_ae_to_slm():
    """Verifies borderline AE probability triggers HonestRouter fallback to Gemma 4 SLM."""
    np = pytest.importorskip("numpy")

    pipeline = MAUDEExtractionPipeline(use_mock_slm=True)

    mock_tokenizer = MagicMock(
        return_value={
            "input_ids": np.ones((1, 8), dtype=np.int64),
            "attention_mask": np.ones((1, 8), dtype=np.int64),
        }
    )
    # Borderline P(AE) ~ 0.60 falls inside uncertainty window [0.35, 0.85)
    mock_session = MagicMock()
    mock_session.run.return_value = [
        np.array([[0.2, -2.0, 0.6, -2.0, -2.0]], dtype=np.float32)
    ]

    pipeline.student_session = mock_session
    pipeline.student_tokenizer = mock_tokenizer

    record = MAUDERecordInput(
        mdr_report_key="STUDENT-UNIT-002",
        brand_name="EndoGlide Catheter",
        product_code="DQY",
        event_type="Injury",
        narrative_text="During catheterization, the patient developed acute bleeding requiring intervention.",
    )

    output = pipeline.process_record(record)
    assert output.mdr_report_key == "STUDENT-UNIT-002"
    assert output.execution_path == ExecutionPath.SLM_FALLBACK_GEMMA4


@pytest.mark.skipif(
    not STUDENT_ONNX_PATH or not os.path.exists(STUDENT_ONNX_PATH),
    reason="Set SPOTLIGHT_STUDENT_ONNX_PATH to a local INT8 ONNX model to run real-model integration tests.",
)
def test_pipeline_with_real_student_model():
    """Optional integration test against a locally exported INT8 ONNX student binary."""
    pipeline = MAUDEExtractionPipeline(
        student_model_path=STUDENT_ONNX_PATH,
        use_mock_slm=True,
    )

    assert pipeline.student_session is not None
    assert pipeline.student_tokenizer is not None

    record = MAUDERecordInput(
        mdr_report_key="STUDENT-INT-001",
        brand_name="EndoGlide Catheter",
        product_code="DQY",
        event_type="Injury",
        narrative_text=(
            "During procedure, the catheter shaft fractured upon advancement into the vessel. "
            "The patient experienced severe arterial dissection requiring emergency surgical repair."
        ),
    )

    output = pipeline.process_record(record)
    assert output.mdr_report_key == "STUDENT-INT-001"
    total_findings = (
        len(output.operational_problems)
        + len(output.adverse_events)
        + len(output.clinical_interventions)
    )
    assert total_findings >= 1
