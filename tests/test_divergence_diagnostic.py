import torch

from scripts.analyze_opd_divergence import calculations, group, summarize, verify


def test_analytic_gradients_match_project_loss_and_endpoints():
    student = torch.tensor([[2., -1., 0.3], [-0.4, 1.2, 0.7]])
    teacher = torch.tensor([[0.1, 0.8, -0.7], [1., -0.2, 0.3]])
    checks = verify(student, teacher)
    assert set(checks) == {'reverse_kl', 'forward_kl', 'js', 'mixed_kl'}
    assert max(x['max_gradient_abs_error'] for x in checks.values()) < 1e-6
    _, _, p, q, _, grads = calculations(student, teacher)
    torch.testing.assert_close(grads['forward_kl'], q - p)
    torch.testing.assert_close(grads['mixed_kl'], (grads['reverse_kl'] + grads['forward_kl']) / 2)


def test_group_aggregation_and_empty_handling():
    p = torch.tensor([0.4, 0.1, 0.5])
    q = torch.tensor([0.2, 0.2, 0.6])
    grads = {'forward_kl': q - p}
    result = group(torch.tensor([True, True, False]), p, q, grads, -1)
    assert result['count'] == 2
    assert result['objectives']['forward_kl']['corrective_count'] == 1
    empty = group(torch.zeros(3, dtype=torch.bool), p, q, grads, -1)
    assert empty['count'] == 0
    assert empty['objectives']['forward_kl']['mean_absolute_gradient'] is None
