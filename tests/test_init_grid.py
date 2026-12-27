import pytest
import json
from src.init_grid import validate_fixed_cohort, validate_grid_config


def cohort():
    return list(range(256)), list(range(1000,1128))


def test_fixed_cohort_membership_exclusion_and_uniqueness():
    train, evaluation = cohort()
    validate_fixed_cohort(train, evaluation, set(train), set(evaluation), {999}, {999})
    for args in ((train[:-1], evaluation, set(train), set(evaluation), set(), set()),
                 (train[:-1]+[0], evaluation, set(train), set(evaluation), set(), set()),
                 (train, evaluation, set(train)-{0}, set(evaluation), set(), set()),
                 (train, evaluation, set(train), set(evaluation), {0}, set()),
                 (train, evaluation, set(train), set(evaluation), set(), {1000})):
        with pytest.raises(ValueError): validate_fixed_cohort(*args)


def test_config_is_full_response_fixed_seed():
    c={'max_length':512,'max_prompt_tokens':384,'rollout_max_new_tokens':128,
       'max_new_tokens':256,'max_steps':256,'trial_seed':42,'quantization':'nf4','learning_rate':1e-4}
    validate_grid_config(c)
    for update in ({'trial_seed':43},{'max_new_tokens':128},{'match_supervised_tokens':True},
                   {'learning_rate':float('nan')},{'max_length':True},{'quantization':'none'}):
        with pytest.raises(ValueError): validate_grid_config({**c,**update})


def test_prior_reuse_verifies_artifacts_and_training_cohort(tmp_path):
    from scripts.run_init_grid import resolve_adapter
    from scripts.run_opd_pilot import hash_tree, sha256
    def put(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding='utf-8')
    run=tmp_path/'prior'; adapter=run/'opd'/'adapter'; adapter.mkdir(parents=True)
    (adapter/'model').write_bytes(b'weights')
    cfg={'student_id':'s','student_revision':'a','teacher_id':'t','teacher_revision':'b',
         'dataset_source':'data','dataset_revision':'c','seed':42,'validation_fraction':.1,
         'test_fraction':.1,'max_length':512,'max_prompt_tokens':384,'rollout_max_new_tokens':128,
         'max_new_tokens':256,'learning_rate':.0001,'quantization':'nf4','trial_seed':42,
         'max_steps':256,'match_supervised_tokens':False,'divergence':'sampled_reverse_kl'}
    ids=list(range(256)); cohort=tmp_path/'cohort.json'; put(cohort,{'train_ids':ids})
    put(run/'status.json',{'status':'complete'}); put(run/'config.json',cfg)
    put(run/'selection.json',{'train_ids':ids}); put(run/'provenance.json',{'dataset_sha256':'datahash',
        'adapter_files_sha256':{'base':'hash'},'teacher_adapter_files_sha256':{'teacher':'hash'}})
    put(run/'opd'/'training_metrics.json',{'steps':256,'target_tokens':256})
    put(run/'opd'/'trajectories.json',[{'id':i,'step':i+1,'loss':1.0} for i in ids])
    item={'adapter':str(adapter),'adapter_files_sha256':hash_tree(adapter),
          'training_metrics_sha256':sha256(run/'opd'/'training_metrics.json'),
          'trajectories_sha256':sha256(run/'opd'/'trajectories.json')}
    reuse=tmp_path/'reuse.json'; put(reuse,{'prior_runs':{'64:sampled_reverse_kl':str(run)},
        'reused':{'64:sampled_reverse_kl':{'sampled_reverse_kl':item}}})
    plan={'config':cfg,'reuse_path':str(reuse),'reuse_sha256':sha256(reuse),'cohort_path':str(cohort),
          'dataset_sha256':'datahash','inits':{'64':{'adapter_files_sha256':{'base':'hash'}}},
          'teacher_adapter_sha256':{'teacher':'hash'}}
    assert resolve_adapter(tmp_path/'plan.json',plan,'64','sampled_reverse_kl')[1]['kind']=='prior_run'
    (adapter/'model').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='artifact mismatch'):
        resolve_adapter(tmp_path/'plan.json',plan,'64','sampled_reverse_kl')


def test_cpu_load_inputs_detects_init_evidence_changes(tmp_path, monkeypatch):
    import scripts.run_init_grid as grid
    from scripts.run_opd_pilot import hash_tree, sha256
    def put(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding='utf-8')
    data=tmp_path/'data'; data.write_text('data')
    train_ids,eval_ids=cohort(); train=[{'id':x} for x in train_ids]; val=[{'id':x} for x in eval_ids]
    cohort_path=tmp_path/'cohort.json'; put(cohort_path,{'dataset_sha256':sha256(data),'split_seed':42,
        'validation_fraction':.1,'test_fraction':.1,'train_ids':train_ids,'eval_ids':eval_ids,
        'validation_exclusion_ids':[],'evidence_sha256':{}})
    teacher=tmp_path/'teacher'; (teacher/'adapter').mkdir(parents=True)
    (teacher/'adapter'/'weights').write_bytes(b'teacher')
    mask={'tokenization':{'train':{'kept_ids':[]},'validation':{'kept_ids':[]}}}
    put(teacher/'split_manifest.json',mask)
    inits={}
    for size in ('32','64','128','256'):
        base=tmp_path/size; (base/'adapter').mkdir(parents=True); (base/'adapter'/'weights').write_bytes(size.encode())
        put(base/'status.json',{'status':'complete'}); put(base/'split_manifest.json',mask)
        put(base/'config.json',{'model_id':'s','model_revision':'a','dataset_revision':'c','seed':42,
            'validation_fraction':.1,'test_fraction':.1,'max_steps':int(size)//4,'gradient_accumulation_steps':4})
        put(base/'provenance.json',{'dataset_sha256':sha256(data)})
        inits[size]={'baseline':str(base),'adapter':str(base/'adapter'),'adapter_files_sha256':hash_tree(base/'adapter'),
            'baseline_manifest_sha256':sha256(base/'split_manifest.json'),'config_sha256':sha256(base/'config.json'),
            'provenance_sha256':sha256(base/'provenance.json')}
    cfg={'student_id':'s','student_revision':'a','teacher_id':'t','teacher_revision':'b','dataset_revision':'c',
         'max_length':512,'max_prompt_tokens':384,'rollout_max_new_tokens':128,'max_new_tokens':256,
         'max_steps':256,'trial_seed':42,'quantization':'nf4','learning_rate':.0001}
    plan=tmp_path/'plan.json'; put(plan,{'config':cfg,'commit':'abc','worktree':str(tmp_path),'cohort_path':str(cohort_path),'cohort_sha256':sha256(cohort_path),
        'data_path':str(data),'dataset_sha256':sha256(data),'teacher_run':str(teacher),
        'teacher_adapter_sha256':hash_tree(teacher/'adapter'),'inits':inits})
    monkeypatch.setattr(grid,'validate_teacher_run',lambda *a: {})
    monkeypatch.setattr(grid,'git_state',lambda: {'dirty':False,'commit':'abc'})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(grid,'read_rows',lambda *a: [])
    monkeypatch.setattr(grid,'prepare_splits',lambda *a,**kw: ({'train':train,'validation':val},{}))
    monkeypatch.setattr(grid.AutoTokenizer,'from_pretrained',lambda *a,**kw: object())
    monkeypatch.setattr(grid,'check_tokenizers',lambda *a: None)
    monkeypatch.setattr(grid,'prompt_ids',lambda *a: [1])
    monkeypatch.setattr(grid,'encode_sample',lambda *a: {'labels':[-100,1]})
    assert len(grid.load_inputs(plan,'128')[3])==256
    (tmp_path/'128'/'provenance.json').write_text('{}')
    with pytest.raises(ValueError,match='provenance mismatch'): grid.load_inputs(plan,'128')
