"""
Experimental Dense Semantic Ontology Grounding Engine.
Embeds IMDRF & MedDRA concepts into a high-dimensional vector space using ONNX runtime
to match novel, paraphrased, or clinical shorthand descriptions without keyword overlap.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np

from spotlight.schemas import GroundedOntologyTerm, CategoryType
from spotlight.ontology import (
    IMDRF_ANNEX_A,
    IMDRF_ANNEX_C,
    IMDRF_ANNEX_E,
    IMDRF_ANNEX_F,
    OntologyMatcher,
)

try:
    from fastembed import TextEmbedding
    _HAS_FASTEMBED = True
except ImportError:
    _HAS_FASTEMBED = False


class SemanticOntologyMatcher:
    """
    Experimental matcher that maps free-text clinical spans to IMDRF codes via
    dense semantic vector cosine similarity on top of an exact-match hash index.
    """

    CATEGORY_ONTOLOGY_MAP = {
        CategoryType.OPERATIONAL_PROBLEM: ["IMDRF_Annex_A"],
        CategoryType.MANUFACTURING_ISSUE: ["IMDRF_Annex_C"],
        CategoryType.ADVERSE_EVENT: ["IMDRF_Annex_E"],
        CategoryType.CLINICAL_INTERVENTIONS: ["IMDRF_Annex_F"],
        CategoryType.OTHER: ["IMDRF_Annex_A", "IMDRF_Annex_C", "IMDRF_Annex_E", "IMDRF_Annex_F"],
    }

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Optional[str] = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.base_matcher = OntologyMatcher()
        self._exact_index = self.base_matcher._exact_index

        if not _HAS_FASTEMBED:
            raise ImportError(
                "fastembed is required for SemanticOntologyMatcher. "
                "Install it via 'pip install fastembed' or 'uv pip install fastembed'."
            )

        self.model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        self._concept_meta: List[Dict[str, str]] = []
        self._embedding_matrix: Optional[np.ndarray] = None

        self._build_index()

    def _build_index(self):
        """Constructs and precomputes the dense embedding matrix for all IMDRF concepts and synonyms."""
        texts_to_embed: List[str] = []
        meta_list: List[Dict[str, str]] = []

        all_ontologies = {
            "IMDRF_Annex_A": IMDRF_ANNEX_A,
            "IMDRF_Annex_C": IMDRF_ANNEX_C,
            "IMDRF_Annex_E": IMDRF_ANNEX_E,
            "IMDRF_Annex_F": IMDRF_ANNEX_F,
        }

        for ont_name, records in all_ontologies.items():
            for item in records:
                code = item["code"]
                pref_term = item["term"]
                synonyms = item.get("synonyms", [])

                # Add the preferred term
                texts_to_embed.append(f"{pref_term}: {pref_term}")
                meta_list.append({
                    "code": code,
                    "term": pref_term,
                    "matched_phrase": pref_term,
                    "ontology": ont_name,
                    "is_preferred": "True",
                })

                # Add each synonym
                for syn in synonyms:
                    if syn.lower().strip() != pref_term.lower().strip():
                        texts_to_embed.append(f"{pref_term}: {syn}")
                        meta_list.append({
                            "code": code,
                            "term": pref_term,
                            "matched_phrase": syn,
                            "ontology": ont_name,
                            "is_preferred": "False",
                        })

        self._concept_meta = meta_list
        raw_embeddings = list(self.model.embed(texts_to_embed))
        emb_matrix = np.array(raw_embeddings, dtype=np.float32)

        # L2-normalize for fast cosine similarity via dot product
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._embedding_matrix = emb_matrix / norms

    def match_span(
        self,
        span: str,
        category: Optional[CategoryType] = None,
        top_k: int = 3,
        min_semantic_score: float = 0.50,
    ) -> List[GroundedOntologyTerm]:
        """
        Matches a verbatim span against regulatory ontologies:
        1. Fast O(1) exact hash match if span matches a canonical term/synonym.
        2. Dense vector cosine search across all concept embeddings if not an exact match.
        """
        clean_span = span.lower().strip()
        if not clean_span:
            return []

        # 1. Exact match fast-path
        if clean_span in self._exact_index:
            exact_hits = self._exact_index[clean_span]
            results: List[GroundedOntologyTerm] = []
            for code, term, ont in exact_hits:
                if category:
                    allowed_onts = self.CATEGORY_ONTOLOGY_MAP.get(category, [])
                    if allowed_onts and ont not in allowed_onts:
                        continue
                results.append(GroundedOntologyTerm(
                    code=code,
                    preferred_term=term,
                    ontology=ont,
                    similarity_score=1.0,
                ))
            if results:
                return results[:top_k]

        # 2. Dense Semantic Vector Search
        query_emb = list(self.model.embed([clean_span]))[0]
        q_vec = np.array(query_emb, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores = np.dot(self._embedding_matrix, q_vec)

        # Filter by category if requested
        allowed_ontologies = None
        if category:
            allowed_ontologies = set(self.CATEGORY_ONTOLOGY_MAP.get(category, []))

        # Rank and deduplicate by best code
        ranked_indices = np.argsort(scores)[::-1]
        best_by_code: Dict[str, Tuple[str, str, float]] = {}

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_semantic_score:
                break

            meta = self._concept_meta[idx]
            ont = meta["ontology"]
            if allowed_ontologies and ont not in allowed_ontologies:
                continue

            code = meta["code"]
            term = meta["term"]

            if code not in best_by_code or score > best_by_code[code][2]:
                best_by_code[code] = (term, ont, score)

            if len(best_by_code) >= top_k:
                break

        results = [
            GroundedOntologyTerm(
                code=code,
                preferred_term=term,
                ontology=ont,
                similarity_score=round(score, 4),
            )
            for code, (term, ont, score) in best_by_code.items()
        ]
        return results
