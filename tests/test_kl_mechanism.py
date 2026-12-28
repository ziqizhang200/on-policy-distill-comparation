import math

import pytest
import torch

from src.kl_mechanism import routed_kl


def test_hand_calculation_and_gradients():
    p = torch.tensor([[.25, .15, .15, .15, .15, .15]] * 4)
    q = torch.tensor([[.10, .18, .18, .18, .18, .18], [.12, .176, .176, .176, .176, .176],
                      [.15, .17, .17, .17, .17, .17], [.2, .16, .16, .16, .16, .16]], requires_grad=True)
    teacher = p.log().requires_grad_()
    student = q.log().detach().requires_grad_()
    loss, diag = routed_kl(student, teacher, route='gap')
    r = (q.detach() * (q.detach().log() - p.log())).sum(-1)
    f = (p * (p.log() - q.detach().log())).sum(-1)
    gr = q.detach()[:, 0] * (q.detach()[:, 0].log() - p[:, 0].log() - r)
    score = torch.minimum((p[:, 0] - q.detach()[:, 0]).clamp_min(0),
                          (p[:, 0] - q.detach()[:, 0] + gr).clamp_min(0))
    assert diag['s'] == pytest.approx(score.tolist(),abs=1e-7)
    idx = int(score.argmax())
    assert diag['selected_positions'] == [idx] and diag['k'] == 1
    expected = (r.sum() - r[idx] + f[idx]) / 4
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    logq=student.log_softmax(-1); logp=teacher.detach().log_softmax(-1)
    ff=(logp.exp()*(logp-logq)).sum(-1); rr=(logq.exp()*(logq-logp)).sum(-1)
    w=torch.tensor(diag['weights'])
    expected_gradient=torch.autograd.grad((w*ff+(1-w)*rr).mean(),student,retain_graph=True)[0]
    loss.backward()
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    assert torch.allclose(student.grad,expected_gradient,atol=1e-7)
    assert teacher.grad is None


def test_budget_ties_and_uniform_control():
    p = torch.tensor([[.25,.15,.15,.15,.15,.15]] * 5).log()
    q = torch.tensor([[.10,.18,.18,.18,.18,.18]] * 5).log().requires_grad_()
    results = {name:routed_kl(q,p,route=name) for name in ('gap','js','uniform')}
    for _, d in results.values():
        assert d['k'] == 2 and sum(d['weights']) == pytest.approx(2)
    assert results['gap'][1]['selected_positions'] == [0,1]
    assert results['js'][1]['selected_positions'] == [0,1]
    assert results['uniform'][1]['weights'] == pytest.approx([.4]*5)
    results['uniform'][0].backward()
    assert torch.isfinite(q.grad).all()


def test_zero_budget_is_reverse_and_detached_weights():
    x = torch.tensor([[1.,2.], [3.,4.]], requires_grad=True)
    for route in ('gap','js','uniform'):
        loss,d = routed_kl(x,x.detach(),route=route)
        assert d['k']==0 and d['selected_positions']==[] and d['weights']==[0.,0.]
        assert loss.item() == pytest.approx(0, abs=1e-7)


def test_uniform_gradient_is_fixed_weight_mixture():
    q = torch.tensor([[0.,1.], [1.,0.], [0.,1.], [1.,0.]], requires_grad=True)
    p = torch.tensor([[2.,0.], [2.,0.], [2.,0.], [2.,0.]])
    loss,d = routed_kl(q,p,route='uniform')
    lq=q.log_softmax(-1); lp=p.log_softmax(-1)
    f=(lp.exp()*(lp-lq)).sum(-1); r=(lq.exp()*(lq-lp)).sum(-1)
    expected=(d['k']/d['T']*f+(1-d['k']/d['T'])*r).mean()
    assert torch.allclose(torch.autograd.grad(loss,q,retain_graph=True)[0], torch.autograd.grad(expected,q)[0])


def test_gap_matches_independent_autograd_logit_gradients():
    p=torch.tensor([[.9,.1],[.9,.1]]).log()
    q=torch.tensor([[.001,.999],[.8,.2]]).log().requires_grad_()
    _,d=routed_kl(q,p,route='gap')
    lq=q.log_softmax(-1); lp=p.log_softmax(-1)
    f=(lp.exp()*(lp-lq)).sum(-1)
    r=(lq.exp()*(lq-lp)).sum(-1)
    gf=torch.autograd.grad(f.sum(),q,retain_graph=True)[0][:,0]
    gr=torch.autograd.grad(r.sum(),q)[0][:,0]
    expected=torch.minimum((-gf).clamp_min(0),(gr-gf).clamp_min(0))
    assert d['s']==pytest.approx(expected.tolist(),abs=1e-7)
    assert d['s'][0]>0 and d['s'][1]==pytest.approx(0,abs=1e-7)


def test_js_uses_highest_js_with_gap_budget():
    p=torch.tensor([[.9,.1],[.9,.1],[.9,.1],[.9,.1]]).log()
    q=torch.tensor([[.001,.999],[.4,.6],[.8,.2],[.99,.01]]).log()
    _,gap=routed_kl(q,p,route='gap')
    _,js=routed_kl(q,p,route='js')
    assert gap['k']==js['k']==1
    assert js['selected_positions']==[max(range(4),key=lambda i:js['js'][i])]


def test_validation_and_no_reference_argument():
    x=torch.zeros((1,2))
    for bad in (torch.empty(0,2), torch.zeros(2,2), torch.tensor([[math.nan,0.]])):
        with pytest.raises(ValueError): routed_kl(x,bad,route='gap')
    with pytest.raises(ValueError): routed_kl(x,x,route='wrong')
    with pytest.raises(TypeError): routed_kl(x,x,route='gap',correct=True)


def test_extreme_logits_are_finite():
    q=torch.tensor([[1000.,-1000.,0.],[-1000.,1000.,0.]],requires_grad=True)
    p=torch.tensor([[-1000.,1000.,0.],[1000.,-1000.,0.]])
    for route in ('gap','uniform','js'):
        loss,_=routed_kl(q,p,route=route)
        grad=torch.autograd.grad(loss,q,retain_graph=True)[0]
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
