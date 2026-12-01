"""
Experimental Semantic Candidate Extractor.
Identifies problem, defect, and outcome spans using dense semantic vector matching
rather than rigid regex strings, handling novel synonyms, passive phrasing, and clinical shorthand.
"""

from typing import List, Tuple, Optional
import re

from spotlight.schemas import (
    CategoryType,
    TemporalTiming,
    ExtractedFinding,
)
from spotlight.preprocessor import MAUDEPreprocessor, NEGATION_PATTERNS
from spotlight.experimental.semantic_matcher import SemanticOntologyMatcher


class SemanticCandidateExtractor:
    """
    Extracts findings from narrative segments using dense semantic grounding
    against IMDRF regulatory concepts rather than deterministic regexes.
    """

    def __init__(
        self,
        semantic_matcher: Optional[SemanticOntologyMatcher] = None,
        min_semantic_score: float = 0.65,
    ):
        self.matcher = semantic_matcher or SemanticOntologyMatcher()
        self.min_semantic_score = min_semantic_score
        self.preprocessor = MAUDEPreprocessor()

    def _split_clauses(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Splits a sentence into constituent clauses based on punctuation and conjunctions,
        retaining start and end character offsets within the sentence.
        """
        # Split on commas, semicolons, and contrastive conjunctions
        pattern = re.compile(r"[,;]|\b(?:but|however|although|whereas|and then)\b", re.IGNORECASE)
        splits = [0]
        for m in pattern.finditer(text):
            splits.extend([m.start(), m.end()])
        splits.append(len(text))

        clauses = []
        for i in range(0, len(splits) - 1, 2):
            start = splits[i]
            end = splits[i + 1] if i + 1 < len(splits) else len(text)
            clause_str = text[start:end].strip()
            if len(clause_str) >= 5:
                # Find exact start inside slice
                offset = text[start:end].find(clause_str)
                actual_start = start + offset
                actual_end = actual_start + len(clause_str)
                clauses.append((clause_str, actual_start, actual_end))

        # Also add the full sentence as a candidate if it's not too long
        if len(text.strip()) >= 5 and len(clauses) > 1:
            clauses.append((text.strip(), 0, len(text.strip())))

        return clauses

    def _is_clause_negated(self, sentence_text: str, clause_start: int, clause_end: int) -> bool:
        """Determines if a clause is within a negation scope."""
        window_start = max(0, clause_start - 35)
        prefix = sentence_text[window_start:clause_start].lower()
        clause_text = sentence_text[clause_start:clause_end].lower()

        # Check inside prefix or start of clause
        for neg_pat in NEGATION_PATTERNS:
            if re.search(neg_pat, prefix):
                # Ensure no contrastive boundary between negation and clause
                if not re.search(r"\b(but|however|although)\b", prefix):
                    return True
            if re.search(neg_pat, clause_text[:25]):
                return True
        return False

    def process_sentence(
        self,
        sentence: str,
        global_start: int = 0,
        temporal_timing: TemporalTiming = TemporalTiming.INTRA_USE,
    ) -> List[ExtractedFinding]:
        """
        Evaluates a single sentence against IMDRF categories using semantic vector similarity.
        """
        findings: List[ExtractedFinding] = []
        clauses = self._split_clauses(sentence)

        # Categories to test against
        eval_categories = [
            CategoryType.OPERATIONAL_PROBLEM,
            CategoryType.MANUFACTURING_ISSUE,
            CategoryType.ADVERSE_EVENT,
            CategoryType.CLINICAL_INTERVENTIONS,
        ]

        seen_findings = set()

        for clause_text, c_start, c_end in clauses:
            if self._is_clause_negated(sentence, c_start, c_end):
                continue

            best_cat: Optional[CategoryType] = None
            best_score = 0.0
            best_term = None

            for cat in eval_categories:
                matches = self.matcher.match_span(
                    clause_text,
                    category=cat,
                    top_k=1,
                    min_semantic_score=self.min_semantic_score,
                )
                if matches and matches[0].similarity_score > best_score:
                    best_score = matches[0].similarity_score
                    best_cat = cat
                    best_term = matches[0]

            if best_cat and best_term and best_score >= self.min_semantic_score:
                key = (best_cat, best_term.code)
                if key not in seen_findings:
                    seen_findings.add(key)
                    findings.append(ExtractedFinding(
                        category=best_cat,
                        verbatim_span=clause_text,
                        start_char=global_start + c_start,
                        end_char=global_start + c_end,
                        temporal_timing=temporal_timing,
                        confidence=round(best_score, 3),
                        normalized_terms=[best_term],
                    ))

        return findings

    def extract(self, narrative: str) -> List[ExtractedFinding]:
        """
        Executes end-to-end semantic extraction on an uncleaned or cleaned narrative.
        """
        cleaned = self.preprocessor.strip_boilerplate(narrative)
        segments = self.preprocessor.segment_text(cleaned, is_cleaned=True)

        all_findings: List[ExtractedFinding] = []
        for seg in segments:
            findings = self.process_sentence(
                sentence=seg.text,
                global_start=seg.start_char,
                temporal_timing=seg.temporal_timing,
            )
            all_findings.extend(findings)

        return all_findings
