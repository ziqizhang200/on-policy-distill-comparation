"""Position-aligned full-vocabulary distillation on a fixed rollout."""
import math

import torch
import torch.nn.functional as F


def action_logits(logits, prompt_length, action_count):
    """Return [T,V] logits predicting each generated token, including EOS."""
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("logits must have shape [1,L,V]")
    if prompt_length < 1 or action_count < 1 or prompt_length + action_count > logits.shape[1]:
        raise ValueError("invalid prompt or action length")
    return logits[0, prompt_length - 1:prompt_length + action_count - 1]


def validate_divergence(divergence, forward_weight):
    if divergence not in ('reverse_kl', 'forward_kl', 'js', 'mixed_kl'):
        raise ValueError('Unknown divergence')
    if isinstance(forward_weight, bool) or not isinstance(forward_weight, (int, float)) or not math.isfinite(forward_weight) or not 0 <= forward_weight <= 1:
        raise ValueError('forward_weight must be finite and between 0 and 1')


def student_teacher_divergence(student_logits, teacher_logits, *, divergence='reverse_kl', forward_weight=0.5):
    """Mean per-position divergence at temperature 1; teacher is detached.

    Both inputs are finite [T,V] logits. P is teacher and Q is student;
    mixed_kl = forward_weight * KL(P||Q) + (1-forward_weight) * KL(Q||P).
    """
    validate_divergence(divergence, forward_weight)
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape or not student_logits.numel():
        raise ValueError('student and teacher logits must have equal nonempty [T,V] shape')
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_logits).all():
        raise ValueError('non-finite logits')
    logq = F.log_softmax(student_logits.float(), dim=-1)
    logp = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    if divergence == 'reverse_kl':
        loss = (logq.exp() * (logq - logp)).sum(dim=-1).mean()
    elif divergence == 'forward_kl':
        loss = (logp.exp() * (logp - logq)).sum(dim=-1).mean()
    elif divergence == 'mixed_kl':
        forward = (logp.exp() * (logp - logq)).sum(dim=-1)
        reverse = (logq.exp() * (logq - logp)).sum(dim=-1)
        loss = (forward_weight * forward + (1 - forward_weight) * reverse).mean()
    else:
        logm = torch.logaddexp(logp, logq) - math.log(2)
        loss = (0.5 * ((logp.exp() * (logp - logm)).sum(dim=-1) +
                       (logq.exp() * (logq - logm)).sum(dim=-1))).mean()
    if not torch.isfinite(loss):
        raise ValueError('non-finite divergence')
    return loss


def student_teacher_kl(student_logits, teacher_logits):
    """Backward-compatible mean KL(student || teacher)."""
    return student_teacher_divergence(student_logits, teacher_logits)
