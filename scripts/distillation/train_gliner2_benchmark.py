"""
Train, Benchmark, and Compare GLiNER2 against Spotlight Production Vigilance Baselines.

Evaluates on a held-out narrative test split:
- Zero-Shot GLiNER2 (fastino/gliner2-base-v1)
- LoRA Fine-Tuned GLiNER2
- Vigilance metrics: AE Recall, Precision, False Escalation Rate, Problem Recall, IMDRF Concordance
- Latency metrics: CPU 4-thread P50/P95 latency, GPU latency, footprint
"""

import os
import sys
import time
import json
import argparse
import torch

from gliner2 import AutoExtractor
from gliner2.training.trainer import TrainingConfig, GLiNER2Trainer

from spotlight.ontology import OntologyMatcher
from spotlight.experimental.gliner2_solution import (
    GLiNER2VigilanceClassifier,
    convert_records_to_gliner_examples,
    evaluate_gliner2_vigilance,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def run_gliner2_pipeline(args):
    print("=" * 80)
    print("SPOTLIGHT GLINER2 SURVEILLANCE & BENCHMARK PIPELINE")
    print(f"Dataset: {args.dataset} | Train LoRA: {args.train_lora} | Epochs: {args.epochs}")
    print("=" * 80)

    if not os.path.exists(args.dataset):
        print(f"[!] Error: Dataset {args.dataset} not found!")
        return

    records = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if args.max_records > 0 and len(records) >= args.max_records:
                break

    print(f"[+] Loaded {len(records):,} records.")

    # Disjoint split with seed=42
    import random
    rng = random.Random(42)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    train_cutoff = int(0.8 * len(records))
    train_indices = indices[:train_cutoff]
    test_indices = indices[train_cutoff:]

    train_records = [records[i] for i in train_indices]
    test_records = [records[i] for i in test_indices]
    print(f"[+] Split: {len(train_records):,} Train | {len(test_records):,} Held-Out Test")

    matcher = OntologyMatcher(enable_dense=False)
    results = {
        "metadata": {
            "total_records": len(records),
            "train_narratives": len(train_records),
            "test_narratives": len(test_records),
            "base_model": args.model_name,
        },
        "zero_shot": {},
        "lora_finetuned": {},
    }

    # 1. Zero-Shot GLiNER2 Baseline
    print("\n" + "=" * 80)
    print("BENCHMARK 1: ZERO-SHOT GLINER2 (fastino/gliner2-base-v1)")
    print("=" * 80)
    zs_classifier = GLiNER2VigilanceClassifier(
        model_name_or_path=args.model_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
        matcher=matcher,
    )

    zs_scorecard = evaluate_gliner2_vigilance(
        classifier=zs_classifier,
        test_records=test_records,
        matcher=matcher,
        batch_size=args.batch_size,
    )
    results["zero_shot"] = zs_scorecard

    print("--- Production Scorecard (ZERO-SHOT GLINER2) ---")
    print(f"  Narrative AE Recall:               {zs_scorecard['narrative_adverse_event_recall'] * 100:.2f}% ({zs_scorecard['narrative_ae_true_positives']}/{zs_scorecard['narratives_with_adverse_events']})")
    print(f"  Narrative AE Precision:            {zs_scorecard['narrative_ae_precision'] * 100:.2f}%")
    print(f"  Narrative False Escalation:        {zs_scorecard['narrative_false_escalation_rate'] * 100:.2f}% ({zs_scorecard['narrative_false_escalations']}/{zs_scorecard['narratives_without_adverse_events']})")
    print(f"  Narrative Problem Recall:          {zs_scorecard['narrative_problem_recall'] * 100:.2f}% ({zs_scorecard['narrative_problem_true_positives']}/{zs_scorecard['narratives_with_problems']})")
    print(f"  IMDRF Exact Code Concordance:      {zs_scorecard['imdrf_exact_code_concordance'] * 100:.2f}% ({zs_scorecard['imdrf_exact_code_matches']}/{zs_scorecard['total_grounded_predictions']})")
    print(f"  IMDRF Annex Concordance:           {zs_scorecard['imdrf_annex_concordance'] * 100:.2f}% ({zs_scorecard['imdrf_annex_matches']}/{zs_scorecard['total_grounded_predictions']})")
    print(f"  CPU P50 Latency (4 threads):       {zs_scorecard['latency']['p50_latency_ms']:.2f} ms")

    # 2. LoRA Fine-Tuning GLiNER2
    if args.train_lora:
        print("\n" + "=" * 80)
        print("BENCHMARK 2: LORA FINE-TUNED GLINER2")
        print(f"Training on {len(train_records):,} narratives | {args.epochs} Epochs | Rank={args.lora_r}")
        print("=" * 80)

        print("[*] Formatting training narratives into GLiNER2 InputExamples...")
        train_examples = convert_records_to_gliner_examples(train_records)
        print(f"    Prepared {len(train_examples):,} training examples.")

        train_model = AutoExtractor.from_pretrained(args.model_name)
        os.makedirs(args.output_adapter_dir, exist_ok=True)

        lora_config = TrainingConfig(
            output_dir=args.output_adapter_dir,
            num_epochs=args.epochs,
            batch_size=args.train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            encoder_lr=args.lr,
            task_lr=5e-4,
            use_lora=True,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            eval_strategy="no",
            save_best=False,
            num_workers=0,
        )

        trainer = GLiNER2Trainer(train_model, lora_config)
        t0_train = time.perf_counter()
        trainer.train(train_data=train_examples)
        train_duration = time.perf_counter() - t0_train
        print(f"[+] LoRA Training Completed in {train_duration:.1f}s!")

        adapter_final_path = os.path.join(args.output_adapter_dir, "final")
        ft_classifier = GLiNER2VigilanceClassifier(
            model_name_or_path=args.model_name,
            adapter_path=adapter_final_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
            matcher=matcher,
        )

        ft_scorecard = evaluate_gliner2_vigilance(
            classifier=ft_classifier,
            test_records=test_records,
            matcher=matcher,
            batch_size=args.batch_size,
        )
        ft_scorecard["train_duration_sec"] = round(train_duration, 2)
        results["lora_finetuned"] = ft_scorecard

        print("--- Production Scorecard (LORA FINE-TUNED GLINER2) ---")
        print(f"  Narrative AE Recall:               {ft_scorecard['narrative_adverse_event_recall'] * 100:.2f}% ({ft_scorecard['narrative_ae_true_positives']}/{ft_scorecard['narratives_with_adverse_events']})")
        print(f"  Narrative AE Precision:            {ft_scorecard['narrative_ae_precision'] * 100:.2f}%")
        print(f"  Narrative False Escalation:        {ft_scorecard['narrative_false_escalation_rate'] * 100:.2f}% ({ft_scorecard['narrative_false_escalations']}/{ft_scorecard['narratives_without_adverse_events']})")
        print(f"  Narrative Problem Recall:          {ft_scorecard['narrative_problem_recall'] * 100:.2f}% ({ft_scorecard['narrative_problem_true_positives']}/{ft_scorecard['narratives_with_problems']})")
        print(f"  IMDRF Exact Code Concordance:      {ft_scorecard['imdrf_exact_code_concordance'] * 100:.2f}% ({ft_scorecard['imdrf_exact_code_matches']}/{ft_scorecard['total_grounded_predictions']})")
        print(f"  IMDRF Annex Concordance:           {ft_scorecard['imdrf_annex_concordance'] * 100:.2f}% ({ft_scorecard['imdrf_annex_matches']}/{ft_scorecard['total_grounded_predictions']})")
        print(f"  CPU P50 Latency (4 threads):       {ft_scorecard['latency']['p50_latency_ms']:.2f} ms")

    # Save benchmark report
    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[+] Saved GLiNER2 Benchmark to {args.output_report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GLiNER2 Vigilance Training and Benchmark")
    parser.add_argument("--dataset", type=str, default="data/distillation/gold_ground_truth_14k_12b.jsonl")
    parser.add_argument("--model_name", type=str, default="fastino/gliner2-base-v1")
    parser.add_argument("--max_records", type=int, default=0)
    parser.add_argument("--train_lora", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--output_adapter_dir", type=str, default="models/gliner2_lora_gold14k")
    parser.add_argument("--output_report", type=str, default="data/distillation/gliner2_14k_benchmark.json")
    args = parser.parse_args()

    run_gliner2_pipeline(args)
