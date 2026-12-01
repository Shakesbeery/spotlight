"""
End-to-End Distillation & Retraining Pipeline (DeBERTa-v3 Small & DistilBERT).
1. Harvests novel, non-overlapping MAUDE records from openFDA (stratified across 2019-2026: 40% Injury, 40% Malfunction, 20% Death).
2. Distills high-fidelity findings with local Gemma 4 12B via Ollama with dense IMDRF grounding.
3. Merges with existing gold ground truth records into an expanded master dataset.
4. Retrains student candidates using Class-Balanced Focal Loss.
5. Quantizes to dynamic INT8 ONNX and benchmarks on the held-out test split.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional, Set
import json
import os
import sys
import time
import random
import argparse
import urllib.request
import urllib.parse
from collections import Counter
import concurrent.futures
import itertools
from pydantic import BaseModel
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

CONTENDER_MODELS = {
    "deberta": "microsoft/deberta-v3-small",
    "distilbert": "distilbert/distilbert-base-uncased",
    "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
}

class RawHarvestRecord(BaseModel):
    mdr_report_key: str
    brand_name: Optional[str] = None
    product_code: Optional[str] = None
    event_type: Optional[str] = None
    narrative_text: str

CATEGORIES = [
    "BENIGN",
    "OPERATIONAL_PROBLEM",
    "ADVERSE_EVENT",
    "CLINICAL_INTERVENTIONS",
    "MANUFACTURING_ISSUE",
]
CAT2ID = {c: i for i, c in enumerate(CATEGORIES)}
ID2CAT = {i: c for i, c in enumerate(CATEGORIES)}


def harvest_novel_openfda_sample(
    target_count: int = 15000,
    prior_gold_files: List[str] = [
        "data/distillation/gold_ground_truth_19k_12b.jsonl",
        "data/distillation/sampled_novel_5000_raw.jsonl",
        "data/distillation/gold_ground_truth_14k_12b.jsonl",
    ],
    raw_output_path: str = "data/distillation/sampled_novel_15000_raw.jsonl",
    seed: int = 42,
) -> List[RawHarvestRecord]:
    """Harvests 15,000 diverse, non-overlapping MAUDE records from openFDA."""
    os.makedirs(os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True)

    existing_keys: Set[str] = set()
    for file_path in prior_gold_files:
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            existing_keys.add(json.loads(line)["mdr_report_key"])
                        except Exception:
                            pass
    print(f"[+] Loaded {len(existing_keys):,} existing gold keys across prior datasets to avoid.", flush=True)

    loaded = []
    if os.path.exists(raw_output_path):
        with open(raw_output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        loaded.append(RawHarvestRecord(**obj))
                    except Exception:
                        pass
        print(f"[*] Found {len(loaded):,} already harvested raw records in {raw_output_path}.", flush=True)
        if len(loaded) >= target_count:
            print(f"[+] Reached harvest target of {target_count:,} records!", flush=True)
            return loaded[:target_count]

    seen_keys: Set[str] = set(existing_keys) | {r.mdr_report_key for r in loaded}
    harvested: List[RawHarvestRecord] = list(loaded)

    random.seed(seed)
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    base_url = "https://api.fda.gov/device/event.json"

    # Stratified distribution: 40% Injury (6,000), 40% Malfunction (6,000), 20% Death (3,000)
    event_targets = {
        "Injury": int(target_count * 0.40),       # 6,000
        "Malfunction": int(target_count * 0.40),  # 6,000
        "Death": target_count - 2 * int(target_count * 0.40),  # 3,000
    }

    print("=" * 80)
    print(f"OPENFDA HARVEST: {target_count:,} NOVEL RECORDS (2019-2026)")
    print(f"Targets: {event_targets}")
    print("=" * 80, flush=True)

    raw_f = open(raw_output_path, "a", encoding="utf-8")
    batch_limit = 100

    for event_type, total_target_for_type in event_targets.items():
        type_collected = sum(1 for r in harvested if r.event_type == event_type)
        if type_collected >= total_target_for_type:
            print(f"[+] Already reached target for {event_type} ({type_collected:,} / {total_target_for_type:,}).", flush=True)
            continue

        print(f"[*] Harvesting {event_type}: current={type_collected:,}, target={total_target_for_type:,}...", flush=True)
        pass_idx = 0
        while type_collected < total_target_for_type and len(harvested) < target_count and pass_idx < 8:
            pass_idx += 1
            for y_idx, year in enumerate(years):
                type_collected = sum(1 for r in harvested if r.event_type == event_type)
                needed = total_target_for_type - type_collected
                if needed <= 0 or len(harvested) >= target_count:
                    break

                rem_years = len(years) - y_idx
                target_per_year = max(1, (needed + rem_years - 1) // rem_years)
                query_str = f"event_type:{event_type} AND date_received:[{year}0101 TO {year}1231]"
                encoded = urllib.parse.quote(query_str)
                check_url = f"{base_url}?search={encoded}&limit=1"

                total_available = 0
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(check_url, headers={"User-Agent": "SpotlightHarvester/2.0"})
                        with urllib.request.urlopen(req, timeout=12) as resp:
                            meta_data = json.loads(resp.read().decode("utf-8"))
                            total_available = meta_data.get("meta", {}).get("results", {}).get("total", 0)
                        break
                    except Exception:
                        time.sleep(1.0)

                if total_available == 0:
                    continue

                max_skip = min(total_available - batch_limit, 24000)
                if max_skip < 0:
                    skip_candidates = [0]
                else:
                    possible_skips = list(range(0, max_skip, batch_limit))
                    num_batches_needed = min(len(possible_skips), max(3, (target_per_year // 50) + 6))
                    skip_candidates = random.sample(possible_skips, min(len(possible_skips), num_batches_needed * 2))

                year_collected = 0
                for skip in skip_candidates:
                    if year_collected >= target_per_year:
                        break
                    type_collected = sum(1 for r in harvested if r.event_type == event_type)
                    if type_collected >= total_target_for_type or len(harvested) >= target_count:
                        break

                    batch_url = f"{base_url}?search={encoded}&limit={batch_limit}&skip={skip}"
                    batch_records = []
                    for attempt in range(3):
                        try:
                            req = urllib.request.Request(batch_url, headers={"User-Agent": "SpotlightHarvester/2.0"})
                            with urllib.request.urlopen(req, timeout=14) as resp:
                                res_data = json.loads(resp.read().decode("utf-8"))
                                batch_records = res_data.get("results", [])
                            break
                        except Exception:
                            time.sleep(1.0)

                    for r in batch_records:
                        mdr_key = str(r.get("mdr_report_key", "")).strip()
                        if not mdr_key or mdr_key in seen_keys:
                            continue

                        texts = [t.get("text", "").strip() for t in r.get("mdr_text", []) if t.get("text")]
                        full_narrative = " ".join(texts)
                        if len(full_narrative.split()) < 25:
                            continue

                        brand_name = None
                        p_code = None
                        devices = r.get("device", [])
                        if devices:
                            brand_name = devices[0].get("brand_name")
                            p_code = devices[0].get("device_report_product_code")

                        rec = RawHarvestRecord(
                            mdr_report_key=mdr_key,
                            brand_name=brand_name,
                            product_code=p_code,
                            event_type=r.get("event_type", event_type),
                            narrative_text=full_narrative,
                        )
                        harvested.append(rec)
                        seen_keys.add(mdr_key)
                        raw_f.write(rec.model_dump_json() + "\n")
                        raw_f.flush()
                        year_collected += 1

                        if sum(1 for x in harvested if x.event_type == event_type) >= total_target_for_type:
                            break
                        if len(harvested) >= target_count:
                            break

                    time.sleep(0.12)

                print(f"    Pass {pass_idx} | Year {year} ({event_type}): +{year_collected} | Type Total: {sum(1 for x in harvested if x.event_type == event_type):,} / {total_target_for_type:,} | Overall: {len(harvested):,} / {target_count:,}", flush=True)

    raw_f.close()
    print(f"\n[+] Harvest Complete! Harvested {len(harvested):,} records in {raw_output_path}.", flush=True)
    return harvested[:target_count]


def run_fallback_grounding(
    rec: Any,
    matcher: Any,
) -> Any:
    """Enhances findings with dense ontology grounding for missing codes."""
    from spotlight.schemas import CategoryType
    from spotlight.experimental.distillation_batch import DistillationFinding

    updated = []
    for f in rec.findings:
        code = (f.imdrf_code or "").strip().upper()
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


def distill_novel_records_with_12b(
    raw_records: List[Any],
    distilled_output_path: str = "data/distillation/distilled_novel_15000_12b.jsonl",
    max_workers: int = 4,
    request_timeout: int = 90,
    ollama_url: str = "http://127.0.0.1:11434",
) -> List[Dict[str, Any]]:
    """Distills findings for novel records using local Gemma 4 12B with dense grounding."""
    from spotlight.schemas import MAUDERecordInput
    from spotlight.preprocessor import MAUDEPreprocessor
    from spotlight.ontology import OntologyMatcher
    from spotlight.experimental.distillation_batch import ParallelDistillationRunner
    os.makedirs(os.path.dirname(os.path.abspath(distilled_output_path)), exist_ok=True)

    distilled_map: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(distilled_output_path):
        with open(distilled_output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        distilled_map[obj["mdr_report_key"]] = obj
                    except Exception:
                        pass
        print(f"[+] Loaded {len(distilled_map):,} already distilled records from {distilled_output_path}.", flush=True)

    pending_records = [r for r in raw_records if r.mdr_report_key not in distilled_map]
    print(f"[*] Pending Gemma 4 12B distillation: {len(pending_records):,} / {len(raw_records):,} records.", flush=True)

    if not pending_records:
        print("[+] All raw records already distilled!", flush=True)
        return list(distilled_map.values())

    preprocessor = MAUDEPreprocessor()
    cleaned_inputs: List[MAUDERecordInput] = []
    for r in pending_records:
        clean_text = preprocessor.strip_boilerplate(r.narrative_text)
        if len(clean_text) > 1800:
            clean_text = clean_text[:1800]
        cleaned_inputs.append(
            MAUDERecordInput(
                mdr_report_key=r.mdr_report_key,
                brand_name=r.brand_name,
                product_code=r.product_code,
                event_type=r.event_type,
                narrative_text=clean_text,
            )
        )

    runner = ParallelDistillationRunner(
        model_name="gemma4:12b",
        ollama_url=ollama_url,
        max_workers=max_workers,
        num_predict=512,
        temperature=0.0,
        request_timeout=request_timeout,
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
                except Exception:
                    res = None

                if res is not None:
                    try:
                        grounded = run_fallback_grounding(res, matcher)
                        record_dict = grounded.model_dump()
                        append_distilled_record(distilled_output_path, record_dict)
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
                        f"ETA: {remaining_sec/60:.1f} min ({remaining_sec/3600:.2f} hrs)",
                        flush=True,
                    )

                try:
                    next_inp = next(inp_iter)
                    next_fut = executor.submit(runner._query_single_record, next_inp)
                    futures[next_fut] = next_inp
                except StopIteration:
                    pass

    print(f"\n[+] Distillation complete! Saved {saved:,} gold standard records to {distilled_output_path}.", flush=True)
    return list(distilled_map.values())


def merge_to_34k_dataset(
    gold_19k_path: str = "data/distillation/gold_ground_truth_19k_12b.jsonl",
    novel_15k_path: str = "data/distillation/distilled_novel_15000_12b.jsonl",
    master_34k_path: str = "data/distillation/gold_ground_truth_34k_12b.jsonl",
) -> List[Dict[str, Any]]:
    """Merges 19K Gold Ground Truth with novel 15K records to produce master 34K gold dataset."""
    os.makedirs(os.path.dirname(os.path.abspath(master_34k_path)), exist_ok=True)
    merged_map: Dict[str, Dict[str, Any]] = {}

    for path in [gold_19k_path, novel_15k_path]:
        if not os.path.exists(path):
            print(f"[!] Error: File {path} not found for merging!")
            continue
        print(f"[*] Ingesting records from {path}...")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        merged_map[obj["mdr_report_key"]] = obj
                    except Exception:
                        pass

    print(f"[+] Total Unique Records in Merged 34K Master: {len(merged_map):,}", flush=True)

    with open(master_34k_path, "w", encoding="utf-8") as f:
        for obj in merged_map.values():
            f.write(json.dumps(obj) + "\n")

    print(f"[+] Written Master 34K Gold Ground Truth to {master_34k_path}.", flush=True)
    return list(merged_map.values())


def extract_segments_from_records(
    records: List[Dict[str, Any]],
    preprocessor: Any,
) -> List[Dict[str, Any]]:
    """Segments narratives and labels each segment based on 12B Gold teacher findings."""
    samples = []
    negation_boilerplate = [
        "no adverse", "no patient injury", "no patient harm", 
        "no complications", "no adverse effect", "no harm", 
        "no patient sequela", "no injury", "no clinically significant",
        "no report of death or injury", "no known adverse"
    ]

    for r in records:
        text = r.get("narrative", "")
        findings = r.get("findings", [])
        segments = preprocessor.segment_text(text)

        for seg in segments:
            seg_text = seg.text.strip()
            if len(seg_text) < 10:
                continue

            seg_lower = seg_text.lower()
            if any(b in seg_lower for b in negation_boilerplate):
                samples.append({
                    "text": seg_text,
                    "label": CAT2ID["BENIGN"],
                    "category_name": "BENIGN",
                    "mdr_report_key": r.get("mdr_report_key"),
                })
                continue

            matched_pos_cats = set()
            for f in findings:
                v_span = f.get("verbatim_span", "").strip().lower()
                if not v_span or len(v_span) < 4:
                    continue

                if v_span in seg_lower or seg_lower in v_span:
                    if not f.get("is_negated", False):
                        cand_cat = f.get("category", "BENIGN")
                        if cand_cat in CAT2ID and cand_cat != "BENIGN":
                            matched_pos_cats.add(cand_cat)

            assigned_cat = "BENIGN"
            for p_cat in ("ADVERSE_EVENT", "OPERATIONAL_PROBLEM", "CLINICAL_INTERVENTIONS", "MANUFACTURING_ISSUE"):
                if p_cat in matched_pos_cats:
                    assigned_cat = p_cat
                    break

            samples.append({
                "text": seg_text,
                "label": CAT2ID.get(assigned_cat, 0),
                "category_name": assigned_cat,
                "mdr_report_key": r.get("mdr_report_key"),
            })

    return samples


def export_int8_onnx(
    model: nn.Module,
    tokenizer: Any,
    output_path: str,
    num_benchmark_runs: int = 50,
) -> Dict[str, Any]:
    """Exports PyTorch sequence classification student to dynamic INT8 ONNX using local temp file for I/O safety."""
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    import tempfile
    import shutil

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    temp_dir = tempfile.gettempdir()
    rand_id = random.randint(10000, 99999)
    local_fp32 = os.path.join(temp_dir, f"export_temp_{os.getpid()}_{rand_id}_fp32.onnx")
    local_int8 = os.path.join(temp_dir, f"export_temp_{os.getpid()}_{rand_id}_int8.onnx")

    dummy_text = "The guide catheter fractured in the ascending aorta causing severe arterial hemorrhage."
    inputs = tokenizer(dummy_text, return_tensors="pt", padding=True, truncation=True, max_length=128)

    model = model.float()
    device = next(model.parameters()).device
    inputs_device = {k: v.to(device) for k, v in inputs.items()}

    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }

    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (inputs_device["input_ids"], inputs_device["attention_mask"]),
            local_fp32,
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=14,
            do_constant_folding=False,
        )

    quantize_dynamic(
        model_input=local_fp32,
        model_output=local_int8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )

    if os.path.exists(local_fp32):
        try:
            os.remove(local_fp32)
        except Exception:
            pass

    shutil.copy2(local_int8, output_path)
    if os.path.exists(local_int8):
        try:
            os.remove(local_int8)
        except Exception:
            pass

    size_mb = os.path.getsize(output_path) / (1024 * 1024)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(output_path, opts, providers=["CPUExecutionProvider"])

    np_inputs = {
        "input_ids": inputs["input_ids"].numpy(),
        "attention_mask": inputs["attention_mask"].numpy(),
    }

    for _ in range(5):
        sess.run(None, np_inputs)

    latencies = []
    for _ in range(num_benchmark_runs):
        t0 = time.perf_counter()
        sess.run(None, np_inputs)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50_ms = float(np.median(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    mean_ms = float(np.mean(latencies))

    return {
        "path": output_path,
        "size_mb": round(size_mb, 2),
        "mean_latency_ms": round(mean_ms, 2),
        "p50_latency_ms": round(p50_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
    }


def retrain_candidates_10_epochs(
    master_34k_path: str = "data/distillation/gold_ground_truth_34k_12b.jsonl",
    output_model_dir: str = "models/tier_34k_gold10ep",
    models: List[str] = ["deberta", "distilbert"],
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 2e-5,
    focal_gamma: float = 1.0,
    beta: float = 0.999,
):
    """Retrains the specified candidates on the 34K master dataset for 10 epochs."""
    import onnxruntime as ort
    import numpy as np
    from spotlight.preprocessor import MAUDEPreprocessor
    from spotlight.ontology import OntologyMatcher
    from spotlight.experimental.student_trainer import compute_effective_sample_weights, train_student_with_best_practices
    from spotlight.experimental.production_evaluator import ProductionVigilanceEvaluator, CalibratedNarrativePooler

    print("=" * 80)
    print(f"RETRAINING CANDIDATES ON 34K GOLD DATASET FOR {epochs} EPOCHS")
    print(f"Models: {models} | Focal Gamma: {focal_gamma} | Beta: {beta}")
    print("=" * 80, flush=True)

    records = []
    with open(master_34k_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print(f"[+] Loaded {len(records):,} master gold records.", flush=True)

    # Narrative-Disjoint Split (80% Train, 20% Held-Out Test) seed=42
    np.random.seed(42)
    indices = np.random.permutation(len(records))
    test_count = int(len(records) * 0.20)
    test_indices = set(indices[:test_count])

    train_records = [r for i, r in enumerate(records) if i not in test_indices]
    test_records = [r for i, r in enumerate(records) if i in test_indices]

    print(f"[+] Split: {len(train_records):,} Train Narratives | {len(test_records):,} Held-Out Test Narratives", flush=True)

    preprocessor = MAUDEPreprocessor()
    matcher = OntologyMatcher(enable_dense=True)
    pooler = CalibratedNarrativePooler(
        tau_high=0.85,
        tau_ae=0.70,
        margin_delta=0.15,
        consensus_threshold=0.50,
        consensus_min_clauses=2,
        matcher=matcher,
    )

    print("[*] Segmenting narratives and computing class balances...", flush=True)
    train_segments = extract_segments_from_records(train_records, preprocessor)
    test_segments = extract_segments_from_records(test_records, preprocessor)
    print(f"    Train Segments: {len(train_segments):,} segments")
    print(f"    Test Segments:  {len(test_segments):,} segments")

    train_counts = Counter(s["category_name"] for s in train_segments)
    print("    Train Category Distribution:", dict(train_counts))
    class_weights_tensor = compute_effective_sample_weights(train_counts, categories=CATEGORIES, beta=beta)
    print("    Effective Sample Weights (beta={}): {}".format(
        beta, {c: round(float(w), 3) for c, w in zip(CATEGORIES, class_weights_tensor.tolist())}
    ))

    os.makedirs(output_model_dir, exist_ok=True)
    benchmark_report = {
        "metadata": {
            "num_records": len(records),
            "train_narratives": len(train_records),
            "test_narratives": len(test_records),
            "train_segments": len(train_segments),
            "test_segments": len(test_segments),
            "epochs": epochs,
            "focal_gamma": focal_gamma,
            "beta": beta,
            "models": models,
        },
        "models": {},
        "production_vigilance": {},
    }

    benchmark_out_path = "data/distillation/production_34k_gold_benchmark.json"
    scorecard_out_path = "data/distillation/production_vigilance_scorecard_34k_gold.json"

    if os.path.exists(benchmark_out_path):
        try:
            with open(benchmark_out_path, "r", encoding="utf-8") as f:
                benchmark_report = json.load(f)
        except Exception:
            pass

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for model_key in models:
        if model_key not in CONTENDER_MODELS:
            print(f"[!] Warning: model {model_key} not recognized, skipping.")
            continue

        model_hf_path = CONTENDER_MODELS[model_key]
        print("\n" + "=" * 80)
        print(f"TRAINING {model_key.upper()} ({model_hf_path}) FOR {epochs} EPOCHS")
        print("=" * 80, flush=True)

        model, tok, summary = train_student_with_best_practices(
            model_name_or_path=model_hf_path,
            train_samples=train_segments,
            val_samples=test_segments,
            class_weights=class_weights_tensor,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            use_focal_loss=True,
            focal_gamma=focal_gamma,
            use_balanced_sampler=True,
        )

        pt_path = os.path.join(output_model_dir, f"{model_key}_best.pt")
        torch.save(model.state_dict(), pt_path)
        tok.save_pretrained(os.path.join(output_model_dir, f"{model_key}_tokenizer"))
        print(f"[+] Saved PyTorch state_dict to {pt_path}", flush=True)

        onnx_path = os.path.join(output_model_dir, f"{model_key}_int8.onnx")
        print(f"\n[*] Exporting {model_key.upper()} to INT8 ONNX: {onnx_path}...", flush=True)
        onnx_summary = export_int8_onnx(model, tok, onnx_path)

        benchmark_report["models"][model_key] = {
            "training_summary": summary,
            "onnx_summary": onnx_summary,
        }

        # Evaluate on Held-Out Test Narratives
        print(f"\n[*] Evaluating {model_key.upper()} (INT8 ONNX) on {len(test_records):,} Held-Out Test Narratives...", flush=True)
        sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        evaluator = ProductionVigilanceEvaluator(
            model_or_session=sess,
            tokenizer=tok,
            pooler=pooler,
            batch_size=64,
        )
        t_eval = time.perf_counter()
        scorecard = evaluator.evaluate_narratives(test_records)
        eval_sec = time.perf_counter() - t_eval

        sc_dict = scorecard.model_dump()
        sc_dict["elapsed_evaluation_sec"] = round(eval_sec, 2)
        sc_dict["onnx_latency"] = onnx_summary
        benchmark_report["production_vigilance"][model_key] = sc_dict

        print(f"\n--- Production Scorecard ({model_key.upper()}) ---")
        print(f"  Narrative AE Recall (Raw):         {scorecard.narrative_adverse_event_recall * 100:.2f}% ({scorecard.narrative_ae_true_positives}/{scorecard.narratives_with_adverse_events})")
        print(f"  Narrative AE Precision (Raw):      {scorecard.narrative_ae_precision * 100:.2f}%")
        print(f"  Narrative False Escalation (Raw):  {scorecard.narrative_false_escalation_rate * 100:.2f}% ({scorecard.narrative_false_escalations}/{scorecard.narratives_without_adverse_events})")
        print(f"  Narrative Problem Recall:          {scorecard.narrative_problem_recall * 100:.2f}% ({scorecard.narrative_problem_true_positives}/{scorecard.narratives_with_problems})")
        if scorecard.calibrated_narrative_ae_recall is not None:
            print(f"  Calibrated Pooling AE Recall:      {scorecard.calibrated_narrative_ae_recall * 100:.2f}%")
            print(f"  Calibrated Pooling AE Precision:   {scorecard.calibrated_narrative_ae_precision * 100:.2f}%")
            print(f"  Calibrated False Escalation Rate:  {scorecard.calibrated_narrative_false_escalation_rate * 100:.2f}%")
        print(f"  IMDRF Annex Concordance:           {scorecard.imdrf_annex_concordance * 100:.2f}%")
        print(f"  CPU P50 Latency:                   {onnx_summary['p50_latency_ms']:.2f} ms")

        # Save benchmark outputs after each model finishes
        with open(benchmark_out_path, "w", encoding="utf-8") as f:
            json.dump(benchmark_report, f, indent=2)

        with open(scorecard_out_path, "w", encoding="utf-8") as f:
            json.dump(benchmark_report["production_vigilance"], f, indent=2)
        print(f"[+] Saved intermediate benchmark to {benchmark_out_path} and {scorecard_out_path}.", flush=True)

    print(f"\n[+] Master 34K Gold Benchmark complete! Saved to {benchmark_out_path} and {scorecard_out_path}.", flush=True)
    return benchmark_report


def main():
    parser = argparse.ArgumentParser(description="Expand Gold Dataset and Retrain Student Candidates")
    parser.add_argument("--target_novel", type=int, default=15000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--models", type=str, default="deberta,distilbert")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--ollama_url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--raw_path", type=str, default="data/distillation/sampled_novel_15000_raw.jsonl")
    parser.add_argument("--distilled_path", type=str, default="data/distillation/distilled_novel_15000_12b.jsonl")
    parser.add_argument("--prior_gold_path", type=str, default="data/distillation/gold_ground_truth_19k_12b.jsonl")
    parser.add_argument("--master_path", type=str, default="data/distillation/gold_ground_truth_34k_12b.jsonl")
    parser.add_argument("--output_model_dir", type=str, default="models/tier_34k_gold10ep")
    parser.add_argument("--harvest_only", action="store_true")
    parser.add_argument("--distill_only", action="store_true")
    parser.add_argument("--train_only", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    args = parser.parse_args()

    models_to_train = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    # Stage 1: Harvest Novel Sample
    if not args.distill_only and not args.train_only and not args.eval_only:
        harvest_novel_openfda_sample(
            target_count=args.target_novel,
            raw_output_path=args.raw_path,
        )
        if args.harvest_only:
            print("[+] Harvest-only requested, exiting.")
            return

    # Stage 2: Distill Novel Sample with Gemma 4 12B
    if not args.train_only and not args.eval_only:
        raw_records = []
        with open(args.raw_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_records.append(RawHarvestRecord(**json.loads(line)))

        distill_novel_records_with_12b(
            raw_records=raw_records,
            distilled_output_path=args.distilled_path,
            max_workers=args.workers,
            ollama_url=args.ollama_url,
        )
        if args.distill_only:
            print("[+] Distill-only requested, exiting.")
            return

    # Stage 3: Merge into Master Gold Ground Truth
    if not args.eval_only:
        merge_to_34k_dataset(
            gold_19k_path=args.prior_gold_path,
            novel_15k_path=args.distilled_path,
            master_34k_path=args.master_path,
        )

    # Stage 4: Retrain Candidates and Benchmark
    retrain_candidates_10_epochs(
        master_34k_path=args.master_path,
        output_model_dir=args.output_model_dir,
        models=models_to_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
