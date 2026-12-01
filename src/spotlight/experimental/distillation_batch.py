"""
Optimized Batch Distillation Engine for Gemma 4 E4B on Local GPU.
Runs multi-threaded continuous batching with constrained decoding parameters
and automated regulatory triangulation against raw FDA historical codes.
"""

from typing import List, Dict, Any, Optional, Generator, Callable
import time
import json
import os
import urllib.request
import urllib.error
import concurrent.futures
from pydantic import BaseModel, Field

from spotlight.schemas import MAUDERecordInput
from spotlight.experimental.distillation_teacher import (
    PROMPT_TEACHER_SYSTEM,
    DistillationFinding,
)


class TriangulatedDistillationRecord(BaseModel):
    """Full silver training example with regulatory concordance and hard negatives."""
    mdr_report_key: str
    brand_name: Optional[str] = None
    product_code: Optional[str] = None
    event_type: Optional[str] = None
    narrative: str
    findings: List[DistillationFinding]
    is_concordant_with_fda: bool = False
    historical_problem_code: Optional[str] = None
    latency_sec: float = 0.0


class ParallelDistillationRunner:
    """
    High-throughput distillation runner dispatching concurrent requests
    to local Gemma 4 E4B with optimized decoding parameters.
    """

    def __init__(
        self,
        model_name: str = "gemma4:e4b",
        ollama_url: str = "http://127.0.0.1:11434",
        max_workers: int = 4,
        num_predict: int = 1536,
        temperature: float = 0.0,
        request_timeout: int = 90,
    ):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.max_workers = max_workers
        self.num_predict = num_predict
        self.temperature = temperature
        self.request_timeout = request_timeout

    def _query_single_record(
        self,
        record: MAUDERecordInput,
        historical_code: Optional[str] = None,
    ) -> Optional[TriangulatedDistillationRecord]:
        """Sends an optimized structured prompt for a single record to Ollama."""
        narrative = record.narrative_text.strip()
        user_prompt = f"Analyze this MAUDE narrative:\n\n\"\"\"\n{narrative}\n\"\"\""

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": PROMPT_TEACHER_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
                "num_predict": self.num_predict,
            },
        }

        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        start = time.perf_counter()
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - start

                content = data.get("message", {}).get("content", "").strip()
                if content.startswith("```"):
                    import re
                    content = re.sub(r"^```[a-zA-Z]*\n?", "", content)
                    content = re.sub(r"\n?```$", "", content).strip()
                if not content:
                    if attempt == 0:
                        time.sleep(1.0)
                        continue
                    return None

                try:
                    parsed = json.loads(content)
                except Exception:
                    # Attempt simple repair if cut off near end
                    repaired = content.strip()
                    if repaired.endswith(","):
                        repaired = repaired[:-1]
                    if not repaired.endswith("}"):
                        if not repaired.endswith("]"):
                            repaired += '"}]}'
                        else:
                            repaired += "}"
                    try:
                        parsed = json.loads(repaired)
                    except Exception as e:
                        if attempt == 0:
                            time.sleep(1.0)
                            continue
                        return None

                findings_raw = parsed.get("findings", [])

                findings = [
                    DistillationFinding(
                        verbatim_span=f.get("verbatim_span") or "",
                        category=f.get("category") or "OTHER",
                        imdrf_code=f.get("imdrf_code") or "",
                        imdrf_term=f.get("imdrf_term") or "",
                        is_negated=bool(f.get("is_negated", False)),
                        hard_negatives=f.get("hard_negatives") or [],
                    )
                    for f in findings_raw
                    if f.get("verbatim_span")
                ]

                # Regulatory Triangulation: Check concordance with raw FDA code if present
                is_concordant = False
                if historical_code:
                    clean_hist = historical_code.strip().upper()
                    is_concordant = any(
                        clean_hist in f.imdrf_code.upper() or f.imdrf_code.upper().startswith(clean_hist[:3])
                        for f in findings
                    )

                return TriangulatedDistillationRecord(
                    mdr_report_key=record.mdr_report_key,
                    brand_name=record.brand_name,
                    product_code=record.product_code,
                    event_type=record.event_type,
                    narrative=narrative,
                    findings=findings,
                    is_concordant_with_fda=is_concordant,
                    historical_problem_code=historical_code,
                    latency_sec=round(elapsed, 2),
                )

            except Exception as e:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                import traceback
                print(f"[ERROR in _query_single_record] {type(e).__name__}: {e}")
                traceback.print_exc()
                return None

    def process_batch(
        self,
        records: List[MAUDERecordInput],
        metadata_map: Optional[Dict[str, Dict[str, Any]]] = None,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> List[TriangulatedDistillationRecord]:
        """
        Executes parallel distillation across a batch of records using ThreadPoolExecutor.
        """
        results: List[TriangulatedDistillationRecord] = []
        total = len(records)
        completed = 0
        start_batch = time.perf_counter()

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_rec = {}
            for rec in records:
                hist_code = None
                if metadata_map and rec.mdr_report_key in metadata_map:
                    hist_code = metadata_map[rec.mdr_report_key].get("device_problem_code")

                fut = executor.submit(self._query_single_record, rec, hist_code)
                future_to_rec[fut] = rec

            for fut in concurrent.futures.as_completed(future_to_rec):
                completed += 1
                rec_res = fut.result()
                if rec_res is not None:
                    results.append(rec_res)

                elapsed_total = time.perf_counter() - start_batch
                rate = (completed / elapsed_total) * 60.0 if elapsed_total > 0 else 0.0

                if progress_callback:
                    progress_callback(completed, total, rate)

        return results

    def stream_distillation_to_jsonl(
        self,
        records_iter: Generator[MAUDERecordInput, None, None],
        output_filepath: str,
        chunk_size: int = 50,
        metadata_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> int:
        """
        Streams records in chunks, processes each chunk in parallel,
        and appends verified records incrementally to disk (JSONL).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_filepath)), exist_ok=True)
        total_saved = 0
        batch: List[MAUDERecordInput] = []

        start_time = time.perf_counter()

        with open(output_filepath, "a", encoding="utf-8") as out_f:
            for rec in records_iter:
                batch.append(rec)
                if len(batch) >= chunk_size:
                    meta_map = {}
                    if metadata_lookup:
                        for r in batch:
                            m = metadata_lookup(r.mdr_report_key)
                            if m:
                                meta_map[r.mdr_report_key] = m

                    annotated = self.process_batch(batch, metadata_map=meta_map)
                    for item in annotated:
                        out_f.write(item.model_dump_json() + "\n")
                        total_saved += 1
                    out_f.flush()
                    batch.clear()

                    elapsed = time.perf_counter() - start_time
                    rate = (total_saved / elapsed) * 60.0 if elapsed > 0 else 0.0
                    print(f"Distilled & saved {total_saved:,} records ({rate:.1f} rec/min)...", flush=True)

            if batch:
                annotated = self.process_batch(batch)
                for item in annotated:
                    out_f.write(item.model_dump_json() + "\n")
                    total_saved += 1
                out_f.flush()

        return total_saved
