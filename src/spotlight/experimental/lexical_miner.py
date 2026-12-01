"""
N-Gram Lexical Miner & Fast Path Augmentation Engine.
Mines frequent, high-confidence multi-word clinical and engineering phrases from
Gemma 4 teacher distillation annotations, compares them against existing Fast Path
regexes and ontology synonyms, and proposes high-yield pattern additions.
"""

from typing import List, Dict, Any, Optional, Set, Tuple
import re
from collections import Counter, defaultdict
from pydantic import BaseModel, Field

from spotlight.schemas import CategoryType
from spotlight.fast_triage import (
    DEV_PROB_PATTERNS,
    AE_PATTERNS,
    INTERVENTION_PATTERNS,
    MFG_PATTERNS,
)
from spotlight.ontology import (
    IMDRF_ANNEX_A,
    IMDRF_ANNEX_C,
    IMDRF_ANNEX_E,
    IMDRF_ANNEX_F,
)


class PatternCandidate(BaseModel):
    """A mined phrase candidate for augmenting Fast Path regex or ontology synonyms."""
    phrase: str = Field(..., description="Cleaned verbatim phrase or n-gram")
    category: CategoryType = Field(..., description="Target category")
    suggested_imdrf_code: Optional[str] = Field(None, description="Most frequent IMDRF code")
    frequency: int = Field(1, description="Occurrence count in teacher annotations")
    sample_narrative_contexts: List[str] = Field(default_factory=list, description="Snippets where phrase appeared")
    already_covered: bool = Field(False, description="True if existing fast path regex/ontology covers this")
    recommended_regex: Optional[str] = Field(None, description="Proposed regex pattern for fast_triage.py")


class LexicalMiningSummary(BaseModel):
    """Aggregate statistics and recommendations from a lexical mining run."""
    total_annotations_analyzed: int
    covered_by_existing_fast_path: int
    coverage_percentage: float
    uncovered_candidates: List[PatternCandidate]
    proposed_regex_additions: Dict[str, List[str]]
    proposed_ontology_synonyms: Dict[str, List[str]]


class LexicalMiner:
    """
    Extracts, ranks, and synthesizes candidate regexes and ontology synonyms
    from Gemma 4 SLM annotations to close the gap between Fast Path and SLM.
    """

    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "over", "after",
        "is", "was", "are", "were", "been", "be", "have", "has", "had",
        "this", "that", "these", "those", "it", "its", "there",
    }

    def __init__(self):
        # Compile existing fast path regexes
        self._compiled_regexes = {
            CategoryType.OPERATIONAL_PROBLEM: [re.compile(p, re.IGNORECASE) for p in DEV_PROB_PATTERNS],
            CategoryType.ADVERSE_EVENT: [re.compile(p, re.IGNORECASE) for p in AE_PATTERNS],
            CategoryType.CLINICAL_INTERVENTIONS: [re.compile(p, re.IGNORECASE) for p in INTERVENTION_PATTERNS],
            CategoryType.MANUFACTURING_ISSUE: [re.compile(p, re.IGNORECASE) for p in MFG_PATTERNS],
        }

        # Index existing ontology synonyms
        self._existing_synonyms: Dict[CategoryType, Set[str]] = {
            CategoryType.OPERATIONAL_PROBLEM: set(),
            CategoryType.ADVERSE_EVENT: set(),
            CategoryType.CLINICAL_INTERVENTIONS: set(),
            CategoryType.MANUFACTURING_ISSUE: set(),
        }
        for item in IMDRF_ANNEX_A:
            for s in [item["term"]] + item.get("synonyms", []):
                self._existing_synonyms[CategoryType.OPERATIONAL_PROBLEM].add(s.lower())
        for item in IMDRF_ANNEX_C:
            for s in [item["term"]] + item.get("synonyms", []):
                self._existing_synonyms[CategoryType.MANUFACTURING_ISSUE].add(s.lower())
        for item in IMDRF_ANNEX_E:
            for s in [item["term"]] + item.get("synonyms", []):
                self._existing_synonyms[CategoryType.ADVERSE_EVENT].add(s.lower())
        for item in IMDRF_ANNEX_F:
            for s in [item["term"]] + item.get("synonyms", []):
                self._existing_synonyms[CategoryType.CLINICAL_INTERVENTIONS].add(s.lower())

    def _is_covered(self, phrase: str, category: CategoryType) -> bool:
        """Checks if phrase is matched by regex or present as an ontology synonym."""
        phrase_clean = phrase.lower().strip()
        if not phrase_clean:
            return True

        # Check ontology synonyms
        if phrase_clean in self._existing_synonyms.get(category, set()):
            return True

        # Check fast path regex patterns
        patterns = self._compiled_regexes.get(category, [])
        for pat in patterns:
            if pat.search(phrase_clean):
                return True

        return False

    def _generate_candidate_regex(self, phrase: str) -> str:
        """Converts a verbatim phrase into a flexible word-boundary regex pattern."""
        tokens = phrase.strip().split()
        escaped_tokens = [re.escape(t) for t in tokens]
        # Replace hyphens with hyphen/space alternatives
        pattern_str = r"\s+".join(escaped_tokens)
        pattern_str = pattern_str.replace(r"\-", r"[\-\s]+")
        return rf"\b{pattern_str}\b"

    CONNECTORS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "onto", "over", "after",
        "is", "was", "are", "were", "been", "be", "have", "has", "had",
        "this", "that", "these", "those", "it", "its", "there", "along",
        "without", "through", "during", "towards", "around", "as", "than",
    }

    def _extract_ngrams(self, text: str, min_n: int = 2, max_n: int = 4) -> List[str]:
        """Extracts cleaned n-grams from text, trimming edge punctuation, stopwords, and connectors."""
        clean = re.sub(r"[^\w\s\-]", " ", text.lower())
        tokens = [t.strip() for t in clean.split() if t.strip()]
        if len(tokens) < min_n:
            return []

        ngrams = []
        for n in range(min_n, min(len(tokens) + 1, max_n + 1)):
            for i in range(len(tokens) - n + 1):
                chunk = tokens[i : i + n]
                # Filter out n-grams starting or ending with connectors / stopwords
                if chunk[0] in self.CONNECTORS or chunk[-1] in self.CONNECTORS:
                    continue
                # If 2 words, reject if either is a connector
                if n == 2 and (chunk[0] in self.CONNECTORS or chunk[1] in self.CONNECTORS):
                    continue
                ngrams.append(" ".join(chunk))
        return ngrams

    def analyze_annotations(
        self,
        annotations: List[Dict[str, Any]],
        min_frequency: int = 1,
        include_sub_ngrams: bool = True,
    ) -> LexicalMiningSummary:
        """
        Analyzes a collection of teacher distillation annotations.
        Each annotation is expected to have:
          - 'verbatim_span': str
          - 'category': str or CategoryType
          - 'imdrf_code': Optional[str]
          - 'narrative': Optional[str]
        """
        total_annotations = 0
        covered_count = 0

        # Group by (category, phrase) -> occurrences
        phrase_data: Dict[Tuple[CategoryType, str], Dict[str, Any]] = defaultdict(lambda: {
            "frequency": 0,
            "imdrf_codes": Counter(),
            "contexts": set(),
            "is_sub_ngram": False,
        })

        for ann in annotations:
            span = ann.get("verbatim_span", "").strip()
            if not span:
                continue

            raw_cat = ann.get("category", CategoryType.OPERATIONAL_PROBLEM)
            if isinstance(raw_cat, str):
                try:
                    category = CategoryType(raw_cat)
                except ValueError:
                    category = CategoryType.OPERATIONAL_PROBLEM
            else:
                category = raw_cat

            total_annotations += 1
            span_lower = span.lower()

            # Check coverage of full span
            if self._is_covered(span_lower, category):
                covered_count += 1
            else:
                data = phrase_data[(category, span_lower)]
                data["frequency"] += 1
                imdrf = ann.get("imdrf_code")
                if imdrf:
                    data["imdrf_codes"][imdrf] += 1
                narrative = ann.get("narrative") or ann.get("narrative_text", "")
                if narrative and len(data["contexts"]) < 3:
                    data["contexts"].add(narrative[:150] + ("..." if len(narrative) > 150 else ""))

                # Extract constituent sub-ngrams
                if include_sub_ngrams:
                    sub_ngrams = self._extract_ngrams(span_lower, min_n=2, max_n=4)
                    for sub in sub_ngrams:
                        if not self._is_covered(sub, category):
                            sub_data = phrase_data[(category, sub)]
                            sub_data["frequency"] += 1
                            sub_data["is_sub_ngram"] = True
                            if imdrf:
                                sub_data["imdrf_codes"][imdrf] += 1

        # Assemble candidate list
        uncovered_candidates: List[PatternCandidate] = []
        proposed_regexes: Dict[str, List[str]] = defaultdict(list)
        proposed_synonyms: Dict[str, List[str]] = defaultdict(list)

        for (category, phrase), info in phrase_data.items():
            if info["frequency"] < min_frequency:
                continue

            top_code = info["imdrf_codes"].most_common(1)[0][0] if info["imdrf_codes"] else None
            regex_pat = self._generate_candidate_regex(phrase)

            candidate = PatternCandidate(
                phrase=phrase,
                category=category,
                suggested_imdrf_code=top_code,
                frequency=info["frequency"],
                sample_narrative_contexts=list(info["contexts"]),
                already_covered=False,
                recommended_regex=regex_pat,
            )
            uncovered_candidates.append(candidate)

            cat_key = category.value if hasattr(category, "value") else str(category)
            proposed_regexes[cat_key].append(regex_pat)
            if top_code:
                proposed_synonyms[f"{cat_key}:{top_code}"].append(phrase)

        # Sort candidates by frequency descending
        uncovered_candidates.sort(key=lambda c: c.frequency, reverse=True)

        coverage_pct = (covered_count / total_annotations * 100.0) if total_annotations > 0 else 0.0

        return LexicalMiningSummary(
            total_annotations_analyzed=total_annotations,
            covered_by_existing_fast_path=covered_count,
            coverage_percentage=round(coverage_pct, 2),
            uncovered_candidates=uncovered_candidates,
            proposed_regex_additions=dict(proposed_regexes),
            proposed_ontology_synonyms=dict(proposed_synonyms),
        )
