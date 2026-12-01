"""
Spotlight Experimental Module: Neural, Dense Semantic, and Distillation Utilities.
Uses lazy attribute imports so optional ML dependencies (torch, transformers, fastembed, gliner2)
are only loaded when explicitly accessed.
"""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "SemanticOntologyMatcher": ("spotlight.experimental.semantic_matcher", "SemanticOntologyMatcher"),
    "SemanticCandidateExtractor": ("spotlight.experimental.semantic_extractor", "SemanticCandidateExtractor"),
    "HonestRouter": ("spotlight.experimental.honest_router", "HonestRouter"),
    "RoutingDecision": ("spotlight.experimental.honest_router", "RoutingDecision"),
    "ParallelDistillationRunner": ("spotlight.experimental.distillation_batch", "ParallelDistillationRunner"),
    "StratifiedDistillationSampler": ("spotlight.experimental.sampler", "StratifiedDistillationSampler"),
    "CalibratedNarrativePooler": ("spotlight.experimental.production_evaluator", "CalibratedNarrativePooler"),
    "ProductionVigilanceEvaluator": ("spotlight.experimental.production_evaluator", "ProductionVigilanceEvaluator"),
    "HierarchicalNarrativeClassifier": ("spotlight.experimental.hierarchical_transformer", "HierarchicalNarrativeClassifier"),
    "GLiNER2VigilanceClassifier": ("spotlight.experimental.gliner2_solution", "GLiNER2VigilanceClassifier"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
