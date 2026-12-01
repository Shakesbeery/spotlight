"""
Unit tests for HierarchicalNarrativeClassifier and AttentionPooling.
Uses a lightweight synthetic transformer backbone so tests run offline without model downloads.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import DistilBertConfig, DistilBertModel
from spotlight.experimental.hierarchical_transformer import (
    AttentionPooling,
    HierarchicalNarrativeClassifier,
)


def _make_tiny_backbone():
    cfg = DistilBertConfig(
        vocab_size=1200,
        dim=32,
        n_layers=1,
        n_heads=2,
        hidden_dim=64,
        max_position_embeddings=64,
    )
    return DistilBertModel(cfg)


def test_attention_pooling_shapes():
    batch_size = 2
    num_clauses = 5
    hidden_dim = 64
    pooler = AttentionPooling(hidden_dim=hidden_dim)

    h = torch.randn(batch_size, num_clauses, hidden_dim)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])

    pooled, weights = pooler(h, mask=mask)
    assert pooled.shape == (batch_size, hidden_dim)
    assert weights.shape == (batch_size, num_clauses)
    assert torch.allclose(weights[0, 3:], torch.zeros(2), atol=1e-5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size), atol=1e-5)


def test_hierarchical_classifier_forward():
    model = HierarchicalNarrativeClassifier(
        backbone=_make_tiny_backbone(),
        num_classes=5,
        doc_layers=1,
        doc_heads=2,
        max_clauses=8,
    )
    model.eval()

    total_clauses = 5
    seq_len = 16
    clause_input_ids = torch.randint(100, 1000, (total_clauses, seq_len))
    clause_attention_mask = torch.ones((total_clauses, seq_len), dtype=torch.long)
    clause_counts = [3, 2]

    with torch.no_grad():
        out = model(clause_input_ids, clause_attention_mask, clause_counts)

    assert "doc_logits" in out
    assert "clause_logits" in out
    assert "attn_weights" in out
    assert out["doc_logits"].shape == (2, 5)
    assert out["clause_logits"].shape == (2, 3, 5)
    assert out["attn_weights"].shape == (2, 3)


def test_hierarchical_classifier_backward():
    model = HierarchicalNarrativeClassifier(
        backbone=_make_tiny_backbone(),
        num_classes=5,
        doc_layers=1,
        doc_heads=2,
        max_clauses=8,
    )
    model.train()

    total_clauses = 4
    seq_len = 16
    clause_input_ids = torch.randint(100, 1000, (total_clauses, seq_len))
    clause_attention_mask = torch.ones((total_clauses, seq_len), dtype=torch.long)
    clause_counts = [2, 2]

    out = model(clause_input_ids, clause_attention_mask, clause_counts)
    loss = out["doc_logits"].sum() + out["clause_logits"].sum()
    loss.backward()

    assert model.doc_classifier.weight.grad is not None
    assert model.clause_pos_embed.weight.grad is not None
    assert any(p.grad is not None for p in model.backbone.parameters())
