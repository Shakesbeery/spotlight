"""
Stratified Multi-Axis Sampler for MAUDE Distillation.
Balances event severity (Injuries, Malfunctions, Deaths), product code families,
narrative substance length, and actively mines hard cases where regex is blind.
"""

from typing import List, Dict, Any, Optional, Sequence, Set, Tuple
import random
from collections import defaultdict

from spotlight.schemas import MAUDERecordInput
from spotlight.preprocessor import MAUDEPreprocessor
from spotlight.mdr_database import MDRDatabase
from spotlight.fast_triage import FastTriageEngine
from spotlight.experimental.honest_router import HonestRouter


class StratifiedDistillationSampler:
    """
    Selects representative, high-information training cohorts from MDRDatabase
    to maximize student model generalization and contrastive diversity.
    """

    DEFAULT_PRODUCT_CODES = [
        "GAG",  # Surgical Staplers & Cutters (General Surgery)
        "LIT",  # Balloon Dilatation Catheters (Cardiovascular / Endovascular)
        "NIQ",  # Coronary Drug-Eluting Stents (Interventional Cardiology)
        "GEI",  # Electrosurgical Devices & Generators
        "KWS",  # Orthopedic Joint Prostheses
        "FRN",  # Infusion Systems & Pumps (Electronic / Mechanical)
        "DXZ",  # Implantable Cardioverter Defibrillators
    ]

    def __init__(
        self,
        db: Optional[MDRDatabase] = None,
        min_words: int = 15,
        max_words: int = 450,
        triage_engine: Optional[FastTriageEngine] = None,
        router: Optional[HonestRouter] = None,
        preprocessor: Optional[MAUDEPreprocessor] = None,
    ):
        self.db = db
        self.min_words = min_words
        self.max_words = max_words
        self.triage = triage_engine or FastTriageEngine()
        self.router = router or HonestRouter()
        self.preprocessor = preprocessor or MAUDEPreprocessor()

    def _is_substantive(self, narrative: str) -> bool:
        """Filters out 1-sentence boilerplate or giant multi-page logs."""
        wc = len(narrative.strip().split())
        return self.min_words <= wc <= self.max_words

    def sample_cohort(
        self,
        total_target: int = 1000,
        product_codes: Optional[Sequence[str]] = None,
        malfunction_ratio: float = 0.40,
        injury_ratio: float = 0.40,
        death_ratio: float = 0.20,
        hard_case_priority: bool = True,
        records: Optional[Sequence[MAUDERecordInput]] = None,
    ) -> List[MAUDERecordInput]:
        """
        Samples a balanced cohort across event types and product codes.
        Can sample from provided records or query MDRDatabase if available.
        If hard_case_priority=True, prioritizes records where Fast Path triggers HonestRouter fallback.
        """
        codes = list(product_codes) if product_codes else self.DEFAULT_PRODUCT_CODES
        target_malf = int(total_target * malfunction_ratio)
        target_inj = int(total_target * injury_ratio)
        target_death = total_target - target_malf - target_inj

        targets = {
            "Malfunction": target_malf,
            "Injury": target_inj,
            "Death": target_death,
        }

        collected: Dict[str, List[MAUDERecordInput]] = {
            "Malfunction": [],
            "Injury": [],
            "Death": [],
        }

        seen_keys: Set[str] = set()

        # If in-memory records are provided
        if records:
            # Group input records by event_type and product_code
            grouped: Dict[Tuple[str, str], List[MAUDERecordInput]] = defaultdict(list)
            for r in records:
                if self._is_substantive(r.narrative_text):
                    ev_type = (r.event_type or "Malfunction").capitalize()
                    pcode = (r.product_code or "OTHER").upper()
                    grouped[(ev_type, pcode)].append(r)

            for event_type, quota in targets.items():
                if quota <= 0:
                    continue
                ev_candidates = []
                for (ev, pc), rec_list in grouped.items():
                    if ev == event_type or (event_type not in ["Malfunction", "Injury", "Death"]):
                        ev_candidates.extend(rec_list)

                if hard_case_priority:
                    scored = []
                    for c in ev_candidates:
                        if c.mdr_report_key in seen_keys:
                            continue
                        segments = self.preprocessor.segment_text(c.narrative_text)
                        fast_findings, _ = self.triage.process_segments(segments)
                        decision = self.router.evaluate(c.narrative_text, fast_findings)
                        scored.append((1 if decision.route_to_slm else 0, c))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    ev_candidates = [c for _, c in scored]

                for c in ev_candidates:
                    if len(collected[event_type]) >= quota:
                        break
                    if c.mdr_report_key not in seen_keys:
                        collected[event_type].append(c)
                        seen_keys.add(c.mdr_report_key)

            # If quota not met due to strict event_type matching, fill with remaining
            all_remaining = [r for r in records if r.mdr_report_key not in seen_keys and self._is_substantive(r.narrative_text)]
            for r in all_remaining:
                if sum(len(v) for v in collected.values()) >= total_target:
                    break
                ev_type = (r.event_type or "Malfunction").capitalize()
                if ev_type in collected:
                    collected[ev_type].append(r)
                else:
                    collected["Malfunction"].append(r)
                seen_keys.add(r.mdr_report_key)

            final_sample = collected["Malfunction"] + collected["Injury"] + collected["Death"]
            random.seed(42)
            random.shuffle(final_sample)
            return final_sample

        # Otherwise query MDRDatabase
        if not self.db:
            return []


        for event_type, quota in targets.items():
            if quota <= 0:
                continue

            per_code_quota = max(1, quota // len(codes))
            code_candidates: Dict[str, List[MAUDERecordInput]] = {}

            for pcode in codes:
                # Stream records from SQLite for this product code and event type
                stream = self.db.stream_records(
                    product_code=pcode,
                    event_type=event_type,
                    limit=per_code_quota * 4,  # Over-fetch to allow length & substance filtering
                )

                candidates: List[MAUDERecordInput] = []
                for rec in stream:
                    if rec.mdr_report_key in seen_keys:
                        continue
                    if self._is_substantive(rec.narrative_text):
                        candidates.append(rec)

                if hard_case_priority:
                    # Score candidates with HonestRouter to prioritize blind spots
                    scored = []
                    for c in candidates:
                        segments = self.preprocessor.segment_text(c.narrative_text)
                        fast_findings, _ = self.triage.process_segments(segments)
                        decision = self.router.evaluate(c.narrative_text, fast_findings)
                        # Priority 1: Routed to SLM (hard case)
                        # Priority 2: Confident fast-path
                        scored.append((1 if decision.route_to_slm else 0, c))

                    scored.sort(key=lambda x: x[0], reverse=True)
                    candidates = [c for _, c in scored]

                code_candidates[pcode] = candidates

            # Pass 1: Balanced allocation up to per_code_quota per product code
            for pcode in codes:
                code_added = 0
                for c in code_candidates[pcode]:
                    if len(collected[event_type]) >= quota or code_added >= per_code_quota:
                        break
                    if c.mdr_report_key not in seen_keys:
                        collected[event_type].append(c)
                        seen_keys.add(c.mdr_report_key)
                        code_added += 1

            # Pass 2: Spillover allocation if quota not yet reached
            if len(collected[event_type]) < quota:
                for pcode in codes:
                    for c in code_candidates[pcode]:
                        if len(collected[event_type]) >= quota:
                            break
                        if c.mdr_report_key not in seen_keys:
                            collected[event_type].append(c)
                            seen_keys.add(c.mdr_report_key)

        # Pass 3: If total collected is below total_target (e.g. rare death records),
        # fill remaining quota from available substantive records
        current_total = sum(len(v) for v in collected.values())
        if current_total < total_target:
            shortfall = total_target - current_total
            fill_stream = self.db.stream_records(limit=shortfall * 4)
            for rec in fill_stream:
                if rec.mdr_report_key not in seen_keys and self._is_substantive(rec.narrative_text):
                    ev = (rec.event_type or "Malfunction").capitalize()
                    if ev in collected:
                        collected[ev].append(rec)
                    else:
                        collected["Malfunction"].append(rec)
                    seen_keys.add(rec.mdr_report_key)
                    if sum(len(v) for v in collected.values()) >= total_target:
                        break

        # Merge and shuffle
        final_sample = (
            collected["Malfunction"] +
            collected["Injury"] +
            collected["Death"]
        )
        random.seed(42)
        random.shuffle(final_sample)
        return final_sample
