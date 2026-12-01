"""
Hierarchical Attention Network (HAN / Hi-Transformer) for Clinical Narrative Vigilance.

Two-tiered neural architecture:
1. Tier 1 (Clause Encoder): Pretrained biomedical transformer (PubMedBERT or DistilBERT)
   encoding individual clauses into dense 768-dim semantic representations.
2. Tier 2 (Document Cross-Clause Transformer): Multi-layer TransformerEncoder with
   cross-clause self-attention that explicitly resolves inter-clause discourse,
   negation scope, and rebuttal across the whole narrative.
3. Attention Pooling: Learns clause relevance weights to produce unified narrative decisions.
"""

from typing import List, Dict, Any, Optional, Tuple
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score

from spotlight.experimental.student_trainer import (
    CATEGORIES,
    MultiClassFocalLoss,
    build_optimizer_with_weight_decay_exclusion,
)


class AttentionPooling(nn.Module):
    """Learned Bahdanau-style attention pooling over variable-length clause sequences."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: (batch_size, num_clauses, hidden_dim)
        scores = self.attn(h).squeeze(-1)  # (batch_size, num_clauses)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1)  # (batch_size, num_clauses)
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (batch_size, hidden_dim)
        return pooled, weights


class HierarchicalNarrativeClassifier(nn.Module):
    """
    Hierarchical Transformer for whole-narrative vigilance classification.
    Takes segmented clauses, applies cross-clause self-attention, and produces:
    - Context-enriched clause logits (intra-narrative contextualized)
    - Full-narrative pooled decision logits
    """

    def __init__(
        self,
        backbone_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        num_classes: int = 5,
        doc_layers: int = 2,
        doc_heads: int = 4,
        max_clauses: int = 32,
        backbone: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.max_clauses = max_clauses

        self.backbone = backbone if backbone is not None else AutoModel.from_pretrained(backbone_name)
        self.hidden_dim = self.backbone.config.hidden_size

        # Clause positional embeddings (capturing narrative order: 1st, 2nd, ... nth clause)
        self.clause_pos_embed = nn.Embedding(max_clauses, self.hidden_dim)

        # Tier 2: Cross-Clause Document Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=doc_heads,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.doc_transformer = nn.TransformerEncoder(encoder_layer, num_layers=doc_layers)

        # Document Attention Pooling
        self.pooler = AttentionPooling(self.hidden_dim)

        # Output heads
        self.clause_classifier = nn.Linear(self.hidden_dim, num_classes)
        self.doc_classifier = nn.Linear(self.hidden_dim, num_classes)

    def encode_clauses(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Encodes flattened clauses using the Tier 1 backbone (mean pooling over tokens) in memory-safe chunks."""
        total_clauses = input_ids.size(0)
        if total_clauses <= chunk_size:
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state  # (num_total_clauses, seq_len, hidden_dim)
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(last_hidden).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask

        chunks = []
        for i in range(0, total_clauses, chunk_size):
            sub_ids = input_ids[i : i + chunk_size]
            sub_mask = attention_mask[i : i + chunk_size]
            outputs = self.backbone(input_ids=sub_ids, attention_mask=sub_mask)
            last_hidden = outputs.last_hidden_state
            mask_expanded = sub_mask.unsqueeze(-1).expand_as(last_hidden).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            chunks.append(sum_embeddings / sum_mask)
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        clause_input_ids: torch.Tensor,
        clause_attention_mask: torch.Tensor,
        clause_counts: List[int],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass:
        - clause_input_ids: (total_clauses, seq_len)
        - clause_attention_mask: (total_clauses, seq_len)
        - clause_counts: List of clause count per narrative in batch (sum = total_clauses)
        """
        device = clause_input_ids.device
        total_clauses = clause_input_ids.size(0)
        batch_size = len(clause_counts)

        # 1. Tier 1: Clause embeddings
        clause_embeds = self.encode_clauses(clause_input_ids, clause_attention_mask)

        # 2. Reshape into batched 3D tensor (batch_size, max_k, hidden_dim)
        max_k = min(max(clause_counts), self.max_clauses) if clause_counts else 1
        batched_clauses = torch.zeros((batch_size, max_k, self.hidden_dim), device=device)
        clause_mask = torch.zeros((batch_size, max_k), dtype=torch.bool, device=device)

        start_idx = 0
        for b, count in enumerate(clause_counts):
            k = min(count, max_k)
            if k > 0:
                batched_clauses[b, :k] = clause_embeds[start_idx : start_idx + k]
                clause_mask[b, :k] = True
            start_idx += count

        # Add clause positional embeddings
        pos_indices = torch.arange(max_k, device=device).unsqueeze(0).expand(batch_size, max_k)
        batched_clauses = batched_clauses + self.clause_pos_embed(pos_indices)

        # 3. Tier 2: Cross-Clause Self-Attention
        # Key padding mask: True indicates padding to ignore
        key_padding_mask = ~clause_mask
        doc_hidden = self.doc_transformer(batched_clauses, src_key_padding_mask=key_padding_mask)

        # 4. Context-Enriched Clause Logits
        contextual_clause_logits = self.clause_classifier(doc_hidden)  # (batch_size, max_k, num_classes)

        # 5. Document-Level Attention Pooling & Decision Logits
        doc_pooled, attn_weights = self.pooler(doc_hidden, mask=clause_mask)
        doc_logits = self.doc_classifier(doc_pooled)  # (batch_size, num_classes)

        return {
            "doc_logits": doc_logits,
            "clause_logits": contextual_clause_logits,
            "attn_weights": attn_weights,
            "clause_mask": clause_mask,
        }


class HierarchicalNarrativeDataset(Dataset):
    """Dataset for full narratives containing structured clause sequences."""
    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class HierarchicalBatchCollator:
    """Collates narratives, tokenizing clauses dynamically."""
    def __init__(self, tokenizer: Any, max_clause_len: int = 128, max_clauses: int = 32):
        self.tokenizer = tokenizer
        self.max_clause_len = max_clause_len
        self.max_clauses = max_clauses

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        all_clauses = []
        clause_counts = []
        clause_labels = []
        doc_labels = []

        for item in batch:
            clauses = item.get("clauses", [])[: self.max_clauses]
            c_lbls = item.get("clause_labels", [])[: self.max_clauses]
            if not clauses:
                clauses = ["No findings reported."]
                c_lbls = [0]

            all_clauses.extend(clauses)
            clause_counts.append(len(clauses))
            clause_labels.extend(c_lbls)
            doc_labels.append(item.get("doc_label", 0))

        enc = self.tokenizer(
            all_clauses,
            max_length=self.max_clause_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        return {
            "clause_input_ids": enc["input_ids"],
            "clause_attention_mask": enc["attention_mask"],
            "clause_counts": clause_counts,
            "clause_labels": torch.tensor(clause_labels, dtype=torch.long),
            "doc_labels": torch.tensor(doc_labels, dtype=torch.long),
        }


def evaluate_hierarchical_on_loader(
    model: HierarchicalNarrativeClassifier,
    loader: DataLoader,
    device: str,
    loss_fn: nn.Module,
) -> Tuple[float, float, float, Dict[str, Any]]:
    """Evaluates hierarchical model on document-level and clause-level metrics."""
    model.eval()
    total_loss = 0.0
    all_doc_preds, all_doc_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["clause_input_ids"].to(device)
            attn_mask = batch["clause_attention_mask"].to(device)
            clause_counts = batch["clause_counts"]
            doc_labels = batch["doc_labels"].to(device)
            clause_labels = batch["clause_labels"].to(device)

            out = model(input_ids, attn_mask, clause_counts)
            doc_logits = out["doc_logits"]
            doc_loss = loss_fn(doc_logits, doc_labels)

            clause_mask = out["clause_mask"]
            clause_logits = out["clause_logits"][clause_mask]
            clause_loss = loss_fn(clause_logits, clause_labels)

            loss = doc_loss + 0.5 * clause_loss
            total_loss += loss.item()

            preds = torch.argmax(doc_logits, dim=-1).cpu().numpy()
            all_doc_preds.extend(preds)
            all_doc_labels.extend(doc_labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader))
    macro_f1 = float(f1_score(all_doc_labels, all_doc_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_doc_labels, all_doc_preds, average="weighted", zero_division=0))
    rep = classification_report(
        all_doc_labels,
        all_doc_preds,
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )
    cat_metrics = {}
    for cat in CATEGORIES:
        if cat in rep:
            cat_metrics[cat] = {
                "precision": round(rep[cat]["precision"], 4),
                "recall": round(rep[cat]["recall"], 4),
                "f1": round(rep[cat]["f1-score"], 4),
                "support": rep[cat]["support"],
            }
    return avg_loss, macro_f1, weighted_f1, cat_metrics


def train_hierarchical_classifier(
    train_narratives: List[Dict[str, Any]],
    val_narratives: List[Dict[str, Any]],
    backbone_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    class_weights: Optional[torch.Tensor] = None,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    focal_gamma: float = 2.0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[HierarchicalNarrativeClassifier, Any, Dict[str, Any]]:
    """Trains Hierarchical Narrative Classifier end-to-end with multi-task loss."""
    print(f"\n[*] Initializing Hierarchical Training with Backbone: {backbone_name} ({device.upper()})")
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = HierarchicalNarrativeClassifier(
        backbone_name=backbone_name,
        num_classes=len(CATEGORIES),
    )
    model.to(device)

    train_ds = HierarchicalNarrativeDataset(train_narratives)
    val_ds = HierarchicalNarrativeDataset(val_narratives)
    collator = HierarchicalBatchCollator(tokenizer=tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    optimizer = build_optimizer_with_weight_decay_exclusion(model, lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    loss_fn = MultiClassFocalLoss(
        alpha=class_weights.to(device) if class_weights is not None else None,
        gamma=focal_gamma,
    )

    best_state_dict = None
    best_score = -1.0
    best_epoch = 1
    best_metrics = {}
    epoch_histories = []
    start_train_time = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.perf_counter()

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["clause_input_ids"].to(device)
            attn_mask = batch["clause_attention_mask"].to(device)
            clause_counts = batch["clause_counts"]
            doc_labels = batch["doc_labels"].to(device)
            clause_labels = batch["clause_labels"].to(device)

            out = model(input_ids, attn_mask, clause_counts)
            doc_loss = loss_fn(out["doc_logits"], doc_labels)

            clause_mask = out["clause_mask"]
            clause_logits = out["clause_logits"][clause_mask]
            clause_loss = loss_fn(clause_logits, clause_labels)

            loss = doc_loss + 0.5 * clause_loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        epoch_sec = time.perf_counter() - t0
        avg_train_loss = train_loss / len(train_loader)

        val_loss, macro_f1, weighted_f1, cat_metrics = evaluate_hierarchical_on_loader(
            model, val_loader, device, loss_fn
        )

        ae_rec = cat_metrics.get("ADVERSE_EVENT", {}).get("recall", 0.0)
        ae_f1 = cat_metrics.get("ADVERSE_EVENT", {}).get("f1", 0.0)
        op_f1 = cat_metrics.get("OPERATIONAL_PROBLEM", {}).get("f1", 0.0)

        composite_score = macro_f1 + 0.15 * ae_rec
        is_best = composite_score > best_score

        if is_best:
            best_score = composite_score
            best_epoch = ep
            best_state_dict = copy.deepcopy(model.state_dict())
            best_metrics = {
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "category_metrics": cat_metrics,
                "best_epoch": ep,
                "val_loss": round(val_loss, 4),
            }

        print(
            f"  Epoch {ep}/{epochs} ({epoch_sec:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Macro F1: {macro_f1:.4f} {'(*CHECKPOINT*)' if is_best else ''} | "
            f"Weighted F1: {weighted_f1:.4f} | "
            f"AE Recall: {ae_rec:.3f} | AE F1: {ae_f1:.3f} | Problem F1: {op_f1:.3f}",
            flush=True,
        )

        epoch_histories.append({
            "epoch": ep,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "category_metrics": cat_metrics,
        })

    total_train_sec = time.perf_counter() - start_train_time
    if best_state_dict is not None:
        print(f"[+] Restoring best hierarchical checkpoint from Epoch {best_epoch} (Macro F1 = {best_metrics['macro_f1']})", flush=True)
        model.load_state_dict(best_state_dict)

    summary = {
        "best_epoch": best_epoch,
        "total_train_sec": round(total_train_sec, 2),
        "macro_f1": best_metrics.get("macro_f1", 0.0),
        "weighted_f1": best_metrics.get("weighted_f1", 0.0),
        "val_loss": best_metrics.get("val_loss", 0.0),
        "category_metrics": best_metrics.get("category_metrics", {}),
        "epoch_histories": epoch_histories,
    }
    return model, tokenizer, summary
