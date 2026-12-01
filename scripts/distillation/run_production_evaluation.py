"""
Production-Aligned Vigilance Evaluation Script.
Evaluates quantized INT8 ONNX student models on held-out MAUDE narratives across:
- Narrative Adverse Event Recall & Precision (raw, ontology-gated, calibrated pooling)
- Narrative Operational Problem Recall
- Narrative False Escalation Rate
- IMDRF Code Concordance (exact and Annex-level)
"""

import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from spotlight.experimental.production_evaluator import ProductionVigilanceEvaluator

DEFAULT_TOKENIZERS = {
    "deberta": "microsoft/deberta-v3-small",
    "distilbert": "distilbert/distilbert-base-uncased",
    "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
}


def load_test_split(
    dataset_path: str,
    max_records: int = 0,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    records = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if max_records > 0 and len(records) >= max_records:
                break

    np.random.seed(seed)
    indices = np.random.permutation(len(records))
    test_count = int(len(records) * test_ratio)
    test_indices = set(indices[:test_count])
    return [r for i, r in enumerate(records) if i in test_indices]


def main():
    parser = argparse.ArgumentParser(description="Production Vigilance Scorecard Evaluator")
    parser.add_argument("--dataset", required=True, help="Path to ground-truth JSONL dataset")
    parser.add_argument("--onnx_path", required=True, help="Path to exported INT8 ONNX student model")
    parser.add_argument("--model_name", default="student_int8", help="Label for output report entry")
    parser.add_argument(
        "--tokenizer",
        default="microsoft/deberta-v3-small",
        help="HuggingFace tokenizer name or local directory (or shortcut: deberta, distilbert, pubmedbert)",
    )
    parser.add_argument("--max_records", type=int, default=0, help="Optional cap on dataset rows (0 = all)")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_report", default="data/distillation/production_vigilance_scorecard.json")
    args = parser.parse_args()

    if not os.path.exists(args.onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {args.onnx_path}")

    tokenizer_ref = DEFAULT_TOKENIZERS.get(args.tokenizer.lower(), args.tokenizer)
    test_records = load_test_split(args.dataset, max_records=args.max_records)
    print(f"[+] Loaded {len(test_records):,} held-out test narratives from {args.dataset}.")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.onnx_path, opts, providers=["CPUExecutionProvider"])
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref)

    evaluator = ProductionVigilanceEvaluator(
        model_or_session=session,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
    )
    card = evaluator.evaluate_narratives(test_records)

    print(f"\n[+] Production Scorecard for {args.model_name}:")
    print(f"    Narrative AE Recall (Raw):          {card.narrative_adverse_event_recall * 100:.2f}% ({card.narrative_ae_true_positives}/{card.narratives_with_adverse_events})")
    print(f"    Narrative AE Precision (Raw):       {card.narrative_ae_precision * 100:.2f}%")
    print(f"    Narrative False Escalation (Raw):   {card.narrative_false_escalation_rate * 100:.2f}% ({card.narrative_false_escalations}/{card.narratives_without_adverse_events})")
    print(f"    Narrative Problem Recall:           {card.narrative_problem_recall * 100:.2f}% ({card.narrative_problem_true_positives}/{card.narratives_with_problems})")
    if card.calibrated_narrative_ae_recall is not None:
        print(f"    Calibrated Pooling AE Recall:       {card.calibrated_narrative_ae_recall * 100:.2f}%")
        print(f"    Calibrated Pooling AE Precision:    {card.calibrated_narrative_ae_precision * 100:.2f}%")
        print(f"    Calibrated False Escalation Rate:   {card.calibrated_narrative_false_escalation_rate * 100:.2f}%")
    print(f"    IMDRF Annex Concordance:            {card.imdrf_annex_concordance * 100:.2f}%")
    print(f"    IMDRF Exact Code Concordance:       {card.imdrf_exact_code_concordance * 100:.2f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
    scorecards: Dict[str, Any] = {}
    if os.path.exists(args.output_report):
        try:
            with open(args.output_report, "r", encoding="utf-8") as f:
                scorecards = json.load(f)
        except Exception:
            pass
    scorecards[args.model_name] = card.model_dump()
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(scorecards, f, indent=2)
    print(f"\n[+] Saved scorecard to {args.output_report}")


if __name__ == "__main__":
    main()
