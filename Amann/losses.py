import torch
import torch.nn.functional as F

EPS = 1e-12
_NEG_INF = -1e9

def l2_normalize(x, eps=EPS):
    norm = x.norm(dim=-1, keepdim=True).clamp(min=eps)
    return x / norm

def info_nce_with_mask(q_emb, k_emb, pos_indices, mask=None, temperature=0.07):
    """
    q_emb: (Nq, D)
    k_emb: (Nk, D)
    pos_indices: LongTensor (Nq,) in [0, Nk-1]
    mask: optional bool (Nq, Nk) -> True if allowed (pos or valid negative)
    """
    q = l2_normalize(q_emb)
    k = l2_normalize(k_emb)
    logits = torch.matmul(q, k.t()) / float(temperature)  # (Nq, Nk)

    if mask is not None:
        rows = torch.arange(q.shape[0])
        # ensure positives allowed
        mask = mask.clone()
        mask[rows, pos_indices] = True
        logits = logits.masked_fill(~mask, _NEG_INF)

    labels = pos_indices
    loss = F.cross_entropy(logits, labels)
    return loss

def page_level_loss(query_emb, page_emb, q2p_idx, temperature=0.07):
    return info_nce_with_mask(query_emb, page_emb, q2p_idx, mask=None, temperature=temperature)

def fragment_level_loss(query_emb, frag_emb, q2frag_idx, frag_type_ids, temperature=0.07):
    """
    frag_type_ids: LongTensor (Nf,) types encoded as ints (0=text,1=image,2=table)
    mask negatives to be same type as the positive fragment's type.
    """
    pos_types = frag_type_ids[q2frag_idx]  # (Nq,)
    # mask: True where frag_type == pos_type for that query
    mask = (pos_types.unsqueeze(1) == frag_type_ids.unsqueeze(0))  # (Nq, Nf)
    # mask = None
    return info_nce_with_mask(query_emb, frag_emb, q2frag_idx, mask=mask, temperature=temperature)

def qa_contrastive_loss(query_emb, ans_emb, q2ans_idx, temperature=0.07):
    return info_nce_with_mask(query_emb, ans_emb, q2ans_idx, mask=None, temperature=temperature)
