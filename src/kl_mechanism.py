"""Matched-budget routing on fixed student-generated positions."""
import math

import torch
import torch.nn.functional as F


def routed_kl(student_logits, teacher_logits, *, route):
    """Return scalar loss and detached diagnostics for equal nonempty [T,V] logits.

    Routes are gap, js, and uniform. Selection depends only on model distributions;
    targets and reference answers are deliberately absent from the interface.
    """
    if route not in ('gap', 'js', 'uniform'):
        raise ValueError('Unknown routing strategy')
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape or not student_logits.numel():
        raise ValueError('logits must have equal nonempty [T,V] shape')
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_logits).all():
        raise ValueError('non-finite logits')
    logq = F.log_softmax(student_logits.float(), dim=-1)
    logp = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    q, p = logq.exp(), logp.exp()
    forward = (p * (logp - logq)).sum(-1)
    reverse = (q * (logq - logp)).sum(-1)
    with torch.no_grad():
        dp, dq = logp.detach(), logq.detach()
        pp, qq = dp.exp(), dq.exp()
        logm = torch.logaddexp(dp, dq) - math.log(2)
        js = 0.5 * ((pp * (dp - logm)).sum(-1) + (qq * (dq - logm)).sum(-1))
        top = dp.argmax(-1, keepdim=True)
        pt, qt = pp.gather(1, top).squeeze(1), qq.gather(1, top).squeeze(1)
        lpt, lqt = dp.gather(1, top).squeeze(1), dq.gather(1, top).squeeze(1)
        reverse_grad = qt * (lqt - lpt - reverse.detach())
        score = torch.minimum((pt - qt).clamp_min(0), (pt - qt + reverse_grad).clamp_min(0))
    count = min(math.ceil(score.numel() / 4), int((score > 0).sum().item()))
    gap_order = torch.argsort(score, descending=True, stable=True)
    if route == 'gap':
        selected = gap_order[:count]
    elif route == 'js':
        selected = torch.argsort(js.detach(), descending=True, stable=True)[:count]
    else:
        selected = torch.empty(0, dtype=torch.long, device=score.device)
    weight = torch.full_like(score, count / score.numel()) if route == 'uniform' else torch.zeros_like(score)
    if route != 'uniform':
        weight[selected] = 1
    loss = (weight * forward + (1 - weight) * reverse).mean()
    if not torch.isfinite(loss):
        raise ValueError('non-finite loss')
    return loss, {'route': route, 'T': score.numel(), 'k': count, 's': score.tolist(),
                  'selected_positions': selected.tolist(), 'weights': weight.tolist(),
                  'js': js.detach().tolist()}
