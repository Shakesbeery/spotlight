"""
Distill High-Trust Gold Standard Ground Truth Dataset using Gemma 4 12B.
Extracts high-fidelity clinical and mechanical findings from the held-out test narratives
(or full corpus) using local Gemma 4 12B with dense IMDRF Annex E/F grounding.
"""

import os
import sys
import json
import time
import argparse
import concurrent.futures
from typing import List, Dict, Any, Optional
import numpy as np

from spotlight.schemas import MAUDERecordInput, CategoryType
from spotlight.preprocessor import MAUDEPreprocessor
from spotlight.ontology import OntologyMatcher
from spotlight.experimental.distillation_batch import (
    ParallelDistillationRunner,
    TriangulatedDistillationRecord,
    DistillationFinding,
)
import itertools

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def run_fallback_grounding(
    rec: TriangulatedDistillationRecord,
    matcher: OntologyMatcher,
) -> TriangulatedDistillationRecord:
    """Enhances findings with dense ontology grounding for missing or ungrounded codes."""
    updated = []
    for f in rec.findings:
        code = (f.imdrf_code or "").strip().upper()
        # If code is missing, invalid, or generic
        if not code or code in ("N/A", "NONE", "UNKNOWN", "OTHER") or len(code) < 3:
            term_to_match = f.imdrf_term or f.verbatim_span
            cat_enum = None
            try:
                cat_enum = CategoryType(f.category)
            except Exception:
                pass
            matches = matcher.match_span(term_to_match, category=cat_enum, top_k=1)
            if matches:
                best = matches[0]
                f = DistillationFinding(
                    verbatim_span=f.verbatim_span,
                    category=f.category,
                    imdrf_code=best.code,
                    imdrf_term=best.preferred_term,
                    is_negated=f.is_negated,
                    hard_negatives=f.hard_negatives,
                )
        updated.append(f)
    rec.findings = updated
    return rec


def distill_records_with_12b(
    records: List[Dict[str, Any]],
    output_path: str,
    max_workers: int = 2,
    batch_timeout: int = 120,
    ollama_url: str = "http://127.0.0.1:11434",
) -> List[Dict[str, Any]]:
    """Distills findings for target records using local Gemma 4 12B."""
    distilled_map: Dict[str, Dict[str, Any]] = {}

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        distilled_map[obj["mdr_report_key"]] = obj
                    except Exception:
                        pass
        print(f"[+] Loaded {len(distilled_map):,} already distilled records from {output_path}.", flush=True)

    pending_records = [r for r in records if r.get("mdr_report_key") not in distilled_map]
    total_target = len(records)
    print(f"[*] Pending distillation with Gemma 4 12B: {len(pending_records):,} / {total_target:,} records.", flush=True)

    if not pending_records:
        print("[+] All target records are already distilled in gold dataset!", flush=True)
        return list(distilled_map.values())

    preprocessor = MAUDEPreprocessor()
    cleaned_inputs: List[MAUDERecordInput] = []
    for r in pending_records:
        narrative = r.get("narrative", "")
        clean_text = preprocessor.strip_boilerplate(narrative)
        if len(clean_text) > 1800:
            clean_text = clean_text[:1800]
        cleaned_inputs.append(
            MAUDERecordInput(
                mdr_report_key=r.get("mdr_report_key", ""),
                brand_name=r.get("brand_name", ""),
                product_code=r.get("product_code", ""),
                event_type=r.get("event_type", ""),
                narrative_text=clean_text,
            )
        )

    runner = ParallelDistillationRunner(
        model_name="gemma4:12b",
        ollama_url=ollama_url,
        max_workers=max_workers,
        num_predict=1024,
        temperature=0.0,
        request_timeout=batch_timeout,
    )
    matcher = OntologyMatcher(enable_dense=True)

    def append_distilled_record(target_file: str, rec_dict: Dict[str, Any], max_retries: int = 5) -> None:
        line = json.dumps(rec_dict) + "\n"
        for attempt in range(max_retries):
            try:
                with open(target_file, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                return
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))

    completed = 0
    saved = len(distilled_map)
    t0 = time.perf_counter()

    print(f"[*] Launching bounded ThreadPoolExecutor ({max_workers} parallel workers)...", flush=True)

    max_in_flight = max_workers * 2
    inp_iter = iter(cleaned_inputs)
    futures: Dict[Any, MAUDERecordInput] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for inp in itertools.islice(inp_iter, max_in_flight):
            fut = executor.submit(runner._query_single_record, inp)
            futures[fut] = inp

        while futures:
            done, _ = concurrent.futures.wait(futures.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                inp = futures.pop(fut)
                completed += 1
                try:
                    res = fut.result()
                except Exception as e:
                    res = None

                if res is not None:
                    try:
                        grounded = run_fallback_grounding(res, matcher)
                        record_dict = grounded.model_dump()
                        append_distilled_record(output_path, record_dict)
                        distilled_map[grounded.mdr_report_key] = record_dict
                        saved += 1
                    except Exception as ex:
                        print(f"[!] Warning: error saving {inp.mdr_report_key}: {ex}", flush=True)

                elapsed = time.perf_counter() - t0
                rate = completed / max(elapsed, 0.001)
                remaining_sec = (len(cleaned_inputs) - completed) / max(rate, 0.001)

                if completed % 25 == 0 or completed == len(cleaned_inputs):
                    pct = (completed / len(cleaned_inputs)) * 100.0
                    print(
                        f"    Progress: {completed:,}/{len(cleaned_inputs):,} ({pct:.1f}%) | "
                        f"Saved: {saved:,} | Rate: {rate:.2f} rec/s | "
                        f"ETA: {remaining_sec/60:.1f} min",
                        flush=True,
                    )

                try:
                    next_inp = next(inp_iter)
                    next_fut = executor.submit(runner._query_single_record, next_inp)
                    futures[next_fut] = next_inp
                except StopIteration:
                    pass

    print(f"\n[+] Distillation complete! Saved {saved:,} gold standard records to {output_path}.", flush=True)
    return list(distilled_map.values())


def evaluate_against_gold(
    gold_records: List[Dict[str, Any]],
    model_paths: Dict[str, str],
    output_scorecard_path: str = "data/distillation/production_vigilance_scorecard_gold12b.json",
):
    """Evaluates student models against the newly minted 12B Gold Standard ground truth."""
    from spotlight.experimental.production_evaluator import (
        CalibratedNarrativePooler,
        ProductionVigilanceEvaluator,
    )

    print("\n" + "=" * 80)
    print("PRODUCTION VIGILANCE EVALUATION AGAINST GEMMA 4 12B GOLD GROUND TRUTH")
    print("=" * 80)

    tokenizers = {
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "distilbert": "distilbert/distilbert-base-uncased",
    }

    scorecard_results = {}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4

    for model_name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"[!] Warning: Model path {path} not found, skipping evaluation for {model_name}.")
            continue

        print(f"\n[*] Evaluating {model_name.upper()} against {len(gold_records):,} Gold Records ({path})...")
        session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        tok_name = tokenizers.get(model_name, "distilbert/distilbert-base-uncased")
        tokenizer = AutoTokenizer.from_pretrained(tok_name)

        pooler = CalibratedNarrativePooler(tau_ae=0.70, margin_delta=0.15)
        evaluator = ProductionVigilanceEvaluator(
            model_or_session=session,
            tokenizer=tokenizer,
            pooler=pooler,
            batch_size=64,
        )

        card = evaluator.evaluate_narratives(gold_records)
        scorecard_results[model_name] = card.model_dump()

        print(f"--- Gold Scorecard ({model_name.upper()}) ---")
        print(f"  Narrative AE Recall (Raw):         {card.narrative_adverse_event_recall * 100:.2f}% ({card.narrative_ae_true_positives}/{card.narratives_with_adverse_events})")
        print(f"  Narrative AE Precision (Raw):      {card.narrative_ae_precision * 100:.2f}%")
        print(f"  Narrative False Escalation (Raw):  {card.narrative_false_escalation_rate * 100:.2f}% ({card.narrative_false_escalations}/{card.narratives_without_adverse_events})")
        print(f"  Narrative Problem Recall:          {card.narrative_problem_recall * 100:.2f}% ({card.narrative_problem_true_positives}/{card.narratives_with_problems})")
        if card.calibrated_narrative_ae_recall is not None:
            print(f"  Calibrated Pooling AE Recall:      {card.calibrated_narrative_ae_recall * 100:.2f}%")
            print(f"  Calibrated Pooling AE Precision:   {card.calibrated_narrative_ae_precision * 100:.2f}%")
            print(f"  Calibrated False Escalation Rate:  {card.calibrated_narrative_false_escalation_rate * 100:.2f}% ({card.calibrated_narrative_false_escalations}/{card.narratives_without_adverse_events})")
        print(f"  IMDRF Annex Concordance:           {card.imdrf_annex_concordance * 100:.2f}%")

    with open(output_scorecard_path, "w", encoding="utf-8") as f:
        json.dump(scorecard_results, f, indent=2)
    print(f"\n[+] Saved Gold Scorecard to {output_scorecard_path}.")


def main():
    parser = argparse.ArgumentParser(description="Distill high-trust Gold Ground Truth using Gemma 4 12B")
    parser.add_argument("--dataset", type=str, default="data/distillation/silver_distillation_dataset_14k.jsonl")
    parser.add_argument("--output", type=str, default="data/distillation/gold_ground_truth_test_2791_12b.jsonl")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ollama_url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--eval_model_dir", type=str, default="models/tier_34k_gold10ep")
    parser.add_argument("--eval_only", action="store_true", help="Skip distillation and run evaluation only")
    parser.add_argument("--skip_eval", action="store_true", help="Skip model evaluation after distillation")
    parser.add_argument("--full_corpus", action="store_true", help="Distill entire dataset instead of test split")
    args = parser.parse_args()

    print("=" * 80)
    print("SPOTLIGHT GOLD STANDARD GROUND TRUTH PIPELINE (GEMMA 4 12B)")
    print("=" * 80)

    # 1. Load 14K dataset
    if not os.path.exists(args.dataset):
        print(f"[!] Error: Dataset {args.dataset} not found!")
        sys.exit(1)

    records = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print(f"[+] Loaded {len(records):,} records from {args.dataset}.")

    # Deterministic split matching train_6500_production.py
    np.random.seed(42)
    indices = np.random.permutation(len(records))
    test_count = int(len(records) * 0.20)
    test_indices = set(indices[:test_count])

    if args.full_corpus:
        if args.output == "data/distillation/gold_ground_truth_test_2791_12b.jsonl":
            args.output = "data/distillation/gold_ground_truth_14k_12b.jsonl"
        
        # Pre-seed with existing test split gold records if available and target output is new
        test_gold_path = "data/distillation/gold_ground_truth_test_2791_12b.jsonl"
        if os.path.exists(test_gold_path) and not os.path.exists(args.output):
            import shutil
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            shutil.copy2(test_gold_path, args.output)
            print(f"[+] Pre-seeded {args.output} with 2,788 previously distilled test records.", flush=True)

        target_records = records
        print(f"[*] Target Scope: FULL CORPUS ({len(target_records):,} narratives)")
    else:
        target_records = [r for i, r in enumerate(records) if i in test_indices]
        print(f"[*] Target Scope: HELD-OUT TEST BENCHMARK ({len(target_records):,} narratives)")

    # 2. Distill with Gemma 4 12B
    if not args.eval_only:
        gold_records = distill_records_with_12b(
            records=target_records,
            output_path=args.output,
            max_workers=args.workers,
            ollama_url=args.ollama_url,
        )
    else:
        with open(args.output, "r", encoding="utf-8") as f:
            gold_records = [json.loads(line) for line in f if line.strip()]

    # 3. Evaluate models against Gold Standard (only on test split if not skipped)
    if not args.skip_eval and (not args.full_corpus or args.eval_only):
        model_paths = {
            "deberta": os.path.join(args.eval_model_dir, "deberta_int8.onnx"),
            "distilbert": os.path.join(args.eval_model_dir, "distilbert_int8.onnx"),
            "pubmedbert": os.path.join(args.eval_model_dir, "pubmedbert_int8.onnx"),
        }
        evaluate_against_gold(gold_records, model_paths)


if __name__ == "__main__":
    main()

