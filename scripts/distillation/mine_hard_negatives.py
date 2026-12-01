"""
Targeted Hard-Negative openFDA Ingestion and Gemma 4 Distillation.
Mines real-world MAUDE records containing severe mechanical failures with explicit
"no patient injury / harm" disclaimers or pre-existing medical histories, distills
teacher extractions via Ollama, and merges them into a target dataset.
"""

from typing import List, Dict, Any, Optional, Set
import argparse
import json
import os
import time
import urllib.request
import urllib.parse
import concurrent.futures

from spotlight.schemas import MAUDERecordInput, CategoryType
from spotlight.ontology import OntologyMatcher
from spotlight.preprocessor import MAUDEPreprocessor
from spotlight.experimental.distillation_batch import (
    ParallelDistillationRunner,
    TriangulatedDistillationRecord,
    DistillationFinding,
)


def fetch_openfda_hard_negatives(
    target_count: int = 1500,
    existing_keys: Optional[Set[str]] = None,
    raw_output_path: str = "data/distillation/hard_negatives_1500_raw.jsonl",
) -> List[MAUDERecordInput]:
    """Fetches 1,500 novel, genuine hard-negative MAUDE records from OpenFDA."""
    existing_keys = existing_keys or set()
    base_url = "https://api.fda.gov/device/event.json"

    # If raw file already exists and has target records, load directly
    if os.path.exists(raw_output_path):
        loaded = []
        with open(raw_output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    loaded.append(MAUDERecordInput(**data))
        if len(loaded) >= target_count:
            print(f"[+] Loaded {len(loaded):,} pre-mined raw records from {raw_output_path}.")
            return loaded[:target_count]

    queries = [
        ('event_type:Malfunction AND mdr_text.text:"no patient injury"', 600),
        ('event_type:Malfunction AND mdr_text.text:"no patient harm"', 350),
        ('event_type:Malfunction AND mdr_text.text:"no adverse event"', 350),
        ('event_type:Malfunction AND mdr_text.text:"medical history"', 350),
        ('event_type:Malfunction AND mdr_text.text:"no injury or adverse"', 250),
    ]

    mined_records: List[MAUDERecordInput] = []
    seen_keys: Set[str] = set(existing_keys)

    print(f"[*] Mining {target_count} hard-negative records from openFDA across {len(queries)} targeted queries...", flush=True)

    for query_str, q_target in queries:
        if len(mined_records) >= target_count:
            break

        print(f"\n[*] Querying: {query_str} (Target: {q_target})...", flush=True)
        batch_size = 100
        q_collected = 0

        for skip in range(0, 5000, batch_size):
            if q_collected >= q_target or len(mined_records) >= target_count:
                break

            encoded = urllib.parse.quote_plus(query_str, safe=":+()[]*")
            query_url = f"{base_url}?search={encoded}&limit={batch_size}&skip={skip}"

            batch_results = []
            for attempt in range(3):
                try:
                    req = urllib.request.Request(query_url, headers={"User-Agent": "SpotlightDistiller/1.0"})
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        res_data = json.loads(resp.read().decode("utf-8"))
                        batch_results = res_data.get("results", [])
                        break
                except Exception as e:
                    if attempt == 2:
                        print(f"    [!] Error fetching {query_str} (skip={skip}): {e}", flush=True)
                    time.sleep(1.0 * (attempt + 1))

            if not batch_results:
                break

            for r in batch_results:
                mdr_key = str(r.get("mdr_report_key", "")).strip()
                if not mdr_key or mdr_key in seen_keys:
                    continue

                # Concatenate all narrative text blocks
                texts = [t.get("text", "").strip() for t in r.get("mdr_text", []) if t.get("text")]
                combined_narrative = " ".join(texts)

                # Require substantive narrative (> 15 words)
                if len(combined_narrative.split()) < 15:
                    continue

                # Extract device metadata
                brand_name = None
                p_code = None
                devices = r.get("device", [])
                if devices:
                    brand_name = devices[0].get("brand_name")
                    p_code = devices[0].get("device_report_product_code")

                rec = MAUDERecordInput(
                    mdr_report_key=mdr_key,
                    brand_name=brand_name,
                    product_code=p_code,
                    event_type=r.get("event_type", "Malfunction"),
                    narrative_text=combined_narrative,
                )
                mined_records.append(rec)
                seen_keys.add(mdr_key)
                q_collected += 1

                if len(mined_records) >= target_count:
                    break

            print(f"    Skip {skip:4d}: Mined {len(mined_records):,} / {target_count:,} total records...", end="\r")
            time.sleep(0.20)

    print(f"\n[+] Mining complete. Successfully collected {len(mined_records):,} unique hard negatives.")

    # Save to disk
    os.makedirs(os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True)
    with open(raw_output_path, "w", encoding="utf-8") as f:
        for r in mined_records:
            f.write(r.model_dump_json() + "\n")
    print(f"[+] Cached raw records to {raw_output_path}.")

    return mined_records[:target_count]


def run_fallback_grounding(
    rec: TriangulatedDistillationRecord,
    matcher: OntologyMatcher,
) -> TriangulatedDistillationRecord:
    """Applies ontology grounding to unmapped spans."""
    updated = []
    for f in rec.findings:
        if not f.imdrf_code or f.imdrf_code.upper() in ("N/A", "OTHER"):
            span = f.verbatim_span.strip()
            if span:
                matches = matcher.match_span(span, threshold=0.35)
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


def distill_hard_negatives(
    raw_records: List[MAUDERecordInput],
    distilled_output_path: str = "data/distillation/hard_negatives_1500.jsonl",
    max_workers: int = 4,
) -> List[TriangulatedDistillationRecord]:
    """Distills findings for 1,500 hard negatives using Gemma 4 E4B."""
    distilled: Dict[str, TriangulatedDistillationRecord] = {}

    # Read existing output for resume-safe execution
    if os.path.exists(distilled_output_path):
        with open(distilled_output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        rec = TriangulatedDistillationRecord(**obj)
                        distilled[rec.mdr_report_key] = rec
                    except Exception:
                        pass
        print(f"[+] Loaded {len(distilled):,} existing distilled records from {distilled_output_path}.")

    pending = [r for r in raw_records if r.mdr_report_key not in distilled]
    print(f"[*] Pending distillation: {len(pending):,} records across {max_workers} GPU workers...")

    if not pending:
        print("[+] All hard negative records are already distilled!")
        return list(distilled.values())

    preprocessor = MAUDEPreprocessor()
    cleaned_pending = []
    for r in pending:
        clean_text = preprocessor.strip_boilerplate(r.narrative_text)
        if len(clean_text) > 1500:
            clean_text = clean_text[:1500]
        cleaned_pending.append(
            MAUDERecordInput(
                mdr_report_key=r.mdr_report_key,
                brand_name=r.brand_name,
                product_code=r.product_code,
                event_type=r.event_type,
                narrative_text=clean_text,
            )
        )

    runner = ParallelDistillationRunner(
        model_name="gemma4:e4b",
        ollama_url="http://127.0.0.1:11434",
        max_workers=max_workers,
        num_predict=1024,
        temperature=0.0,
    )
    matcher = OntologyMatcher()

    os.makedirs(os.path.dirname(os.path.abspath(distilled_output_path)), exist_ok=True)
    out_f = open(distilled_output_path, "a", encoding="utf-8")

    completed = 0
    saved_count = 0
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_rec = {executor.submit(runner._query_single_record, r): r for r in cleaned_pending}
        for fut in concurrent.futures.as_completed(future_to_rec):
            completed += 1
            result = fut.result()
            if result is not None:
                grounded_rec = run_fallback_grounding(result, matcher)
                distilled[grounded_rec.mdr_report_key] = grounded_rec
                out_f.write(grounded_rec.model_dump_json() + "\n")
                out_f.flush()
                os.fsync(out_f.fileno())
                saved_count += 1

            elapsed = time.perf_counter() - t0
            rate = (completed / elapsed) if elapsed > 0 else 0.0
            eta_sec = (len(pending) - completed) / rate if rate > 0 else 0.0
            
            # Print update
            prog_str = (
                f"   [Progress] {completed}/{len(pending)} ({completed/len(pending)*100:.1f}%) | "
                f"Saved: {saved_count} | Speed: {rate:.1f} rec/s | ETA: {eta_sec/60:.1f} min"
            )
            if completed % 25 == 0 or completed == len(pending):
                print(prog_str, flush=True)
            else:
                print(prog_str, end="\r", flush=True)

    out_f.close()
    print(f"\n[+] Distillation complete! Total distilled records: {len(distilled):,} (Saved this run: {saved_count:,})")
    return list(distilled.values())


def merge_datasets(
    silver_path: str = "data/distillation/silver_distillation_dataset.jsonl",
    hard_negatives_path: str = "data/distillation/hard_negatives_1500.jsonl",
    merged_output_path: str = "data/distillation/silver_distillation_dataset_6500.jsonl",
) -> int:
    """Merges 5,003 silver records with 1,500 hard negatives into 6,500-record dataset."""
    all_records: Dict[str, Dict[str, Any]] = {}

    print(f"\n[*] Merging datasets into {merged_output_path}...")
    if os.path.exists(silver_path):
        with open(silver_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    all_records[obj["mdr_report_key"]] = obj
        print(f"    Loaded {len(all_records):,} baseline silver records from {silver_path}.")

    initial_count = len(all_records)
    new_added = 0
    if os.path.exists(hard_negatives_path):
        with open(hard_negatives_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    k = obj["mdr_report_key"]
                    if k not in all_records:
                        all_records[k] = obj
                        new_added += 1
        print(f"    Added {new_added:,} novel hard-negative records from {hard_negatives_path}.")

    total_count = len(all_records)
    print(f"[+] Total merged dataset size: {total_count:,} records.")

    with open(merged_output_path, "w", encoding="utf-8") as f:
        for r in all_records.values():
            f.write(json.dumps(r) + "\n")

    print(f"[+] Saved merged dataset to {merged_output_path}.")
    return total_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mine and distill hard-negative MAUDE records from openFDA")
    parser.add_argument("--target_count", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base_dataset", type=str, default="data/distillation/silver_distillation_dataset.jsonl")
    parser.add_argument("--raw_output", type=str, default="data/distillation/hard_negatives_1500_raw.jsonl")
    parser.add_argument("--distilled_output", type=str, default="data/distillation/hard_negatives_1500.jsonl")
    parser.add_argument("--merged_output", type=str, default="data/distillation/silver_distillation_dataset_6500.jsonl")
    args = parser.parse_args()

    print("=" * 80)
    print(f"TARGETED HARD-NEGATIVE DISTILLATION RUN ({args.target_count:,} RECORDS)")
    print("=" * 80)

    existing_keys = set()
    if os.path.exists(args.base_dataset):
        with open(args.base_dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    existing_keys.add(obj.get("mdr_report_key", ""))
        print(f"[+] Found {len(existing_keys):,} existing keys to avoid collisions.")

    raw_candidates = fetch_openfda_hard_negatives(
        target_count=args.target_count,
        existing_keys=existing_keys,
        raw_output_path=args.raw_output,
    )

    distilled_records = distill_hard_negatives(
        raw_records=raw_candidates,
        distilled_output_path=args.distilled_output,
        max_workers=args.workers,
    )

    total_merged = merge_datasets(
        silver_path=args.base_dataset,
        hard_negatives_path=args.distilled_output,
        merged_output_path=args.merged_output,
    )

    print(f"\n[+] Hard-negative ingestion complete: {total_merged:,} records ready for training.")
