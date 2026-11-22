"""Byte equality, adversarial storage and original/new synthetic execution."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.certificate_storage import (
    CertificateReader, logical_digest, write_certificate)
from cvar_portfolio.q5_multiasset.audit_inputs import sha
from cvar_portfolio.q5_multiasset.resource_model import solver_storage_bound
from test_q5ma_audit import case, good_run, logical_certificate, seal, shock_run, write_json


def _write(tmp_path, value):
    folder=tmp_path/'certificates';folder.mkdir()
    path=folder/'20240102.json'
    digest=write_certificate(path,value)
    row=dict(schema_version=2,certificate_ref='certificates/20240102.json',certificate_sha256=digest)
    return path,row


def test_exact_types_bits_shapes_orders_and_nulls(tmp_path):
    nan=np.array([0x7ff8000000000042],dtype='<u8').view('<f8')[0]
    value=dict(matrix=np.asfortranarray(np.arange(12,dtype='>f8').reshape(3,4)),
        empty=np.zeros((0,5),dtype=np.int32),scalar=np.float32(-0.),
        floats=[-0.,1.,nan,np.inf,-np.inf]*3,ints=list(range(2**53,2**53+12)),
        bools=[True,False]*8,nullable=[1.,None,-0.]*8,empty_list=[],
        mixed=[2**70,1.,False,None,'text',{'nested':[1,2]}],
        collision={'$q5array':7},python_nan=float(nan))
    path,row=_write(tmp_path,value)
    reader=CertificateReader(tmp_path);got=reader.read(row['certificate_ref'],row);reader.verify_coverage()
    assert logical_digest(got)==logical_digest(value)
    for key in ('matrix','empty'):
        assert got[key].dtype==value[key].dtype and got[key].shape==value[key].shape
        order='F' if key=='matrix' else 'C'
        assert got[key].tobytes(order=order)==value[key].tobytes(order=order)
    assert got['matrix'].flags.f_contiguous
    assert np.asarray(got['floats']).tobytes()==np.asarray(value['floats']).tobytes()
    assert got['ints']==value['ints'] and type(got['ints'][0]) is int
    assert type(got['scalar']) is np.float32
    assert got['mixed']==value['mixed'] and got['nullable']==value['nullable']
    assert 'diagnostics' not in row and path.with_suffix('.bin').exists()


def test_nonfinite_paths_are_lossless_compact_indices(tmp_path):
    paths=['solve.attempts[0].x[1]','solve.attempts[1].z[18]',
           'solve.x[1]','solve.primal_objective']
    value={'solves':[{'nonfinite_fields':paths,'x':[None]*20}]}
    _,row=_write(tmp_path,value)
    assert CertificateReader(tmp_path).read(row['certificate_ref'],row)==value


@pytest.mark.parametrize('damage',['bytes','array_digest','file_digest','offset','shape','dtype',
    'missing','duplicate','unused','escape','wrong_binary','wrong_cert','journal_digest',
    'inline_duplicate','version','orphan','null_mask','path_index','logical_digest'])
def test_tampering_rejected_even_with_resealed_metadata(tmp_path,damage):
    value={'values':[1.,None]*10,'other':list(range(20)),
           'nonfinite_fields':['solve.x[1]','solve.attempts[1].z[3]']}
    path,row=_write(tmp_path,value)
    record=json.loads(path.read_text(encoding='utf-8'))
    if damage=='bytes':
        binary=path.with_suffix('.bin');raw=bytearray(binary.read_bytes());raw[0]^=1;binary.write_bytes(raw)
    elif damage=='array_digest':record['arrays'][0]['sha256']='0'*64
    elif damage=='file_digest':record['binary']['sha256']='0'*64
    elif damage=='offset':record['arrays'][0]['offset']=2**63
    elif damage=='shape':record['arrays'][0]['shape']=[2**64]
    elif damage=='dtype':record['arrays'][0]['dtype']='|O'
    elif damage=='missing':path.with_suffix('.bin').unlink()
    elif damage=='duplicate':record['payload']['other']=record['payload']['values']
    elif damage=='unused':record['payload'].pop('other')
    elif damage=='escape':record['binary']['path']='../../outside.bin'
    elif damage=='wrong_binary':record['binary']['path']='another.bin'
    elif damage=='wrong_cert':row['certificate_ref']='certificates/other.json'
    elif damage=='journal_digest':row['certificate_sha256']='0'*64
    elif damage=='inline_duplicate':row['diagnostics']=value
    elif damage=='version':record['certificate_format']='unknown'
    elif damage=='orphan':(path.parent/'orphan.bin').write_bytes(b'1')
    elif damage=='null_mask':record['arrays'][0]['null_mask']=2
    elif damage=='path_index':record['payload']['nonfinite_fields']['$q5paths']['patterns']=[]
    elif damage=='logical_digest':record['logical_sha256']='0'*64
    write_json(path,record)
    if damage!='journal_digest':row['certificate_sha256']=sha(path)
    with pytest.raises((ValueError,OSError,KeyError,TypeError,IndexError)):
        reader=CertificateReader(tmp_path);reader.read('certificates/20240102.json',row);reader.verify_coverage()


def test_legacy_inline_certificate_is_audited(tmp_path):
    folder=tmp_path/'certificates';folder.mkdir()
    value={'status':'failed','solves':[],'reason':'original evidence'}
    write_json(folder/'20240102.json',value)
    row={'schema_version':1,'certificate_ref':'certificates/20240102.json','diagnostics':value}
    reader=CertificateReader(tmp_path)
    assert reader.read(row['certificate_ref'],row)==value
    reader.verify_coverage()
    with pytest.raises(ValueError):reader.read(row['certificate_ref'],{**row,'diagnostics':{}})


def test_duplicate_metadata_keys_and_mutation_during_read_are_rejected(tmp_path):
    path,row=_write(tmp_path,{'values':list(range(20))})
    original=path.read_text(encoding='utf-8')
    path.write_text(original.replace('"certificate_format":','"certificate_format":"forged","certificate_format":',1),encoding='utf-8')
    row['certificate_sha256']=sha(path)
    with pytest.raises(ValueError,match='duplicate certificate JSON key'):
        CertificateReader(tmp_path).read(row['certificate_ref'],row)
    path.write_text(original,encoding='utf-8');row['certificate_sha256']=sha(path)
    reader=CertificateReader(tmp_path);reader.read(row['certificate_ref'],row)
    with path.with_suffix('.bin').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='changed during audit'):reader.verify_coverage()


@pytest.mark.parametrize('shape',[[2**31,0],[65536,65536,0],[17,0]])
@pytest.mark.parametrize('nullable',[False,True])
def test_zero_byte_list_shape_rejected_before_numeric_allocation(tmp_path,monkeypatch,shape,nullable):
    from cvar_portfolio.q5_multiasset import certificate_storage as codec
    value={'empty':np.zeros((0,),dtype=np.float64)}
    if nullable:value['mask']=np.zeros((0,),dtype=bool)
    path,row=_write(tmp_path,value)
    record=json.loads(path.read_text(encoding='utf-8'))
    record['arrays'][0].update(shape=shape,logical='list')
    if nullable:
        record['arrays'][0]['null_mask']=1
        record['arrays'][1].update(shape=shape,logical='mask')
        del record['payload']['mask']
    write_json(path,record);row['certificate_sha256']=sha(path)
    assert record['binary']['nbytes']==0 and all(x<=2**31 for x in shape)
    def forbidden(*args,**kwargs):
        pytest.fail('shape validation must reject before frombuffer/reshape/astype/tolist')
    monkeypatch.setattr(codec.np,'frombuffer',forbidden)
    with pytest.raises(ValueError,match='certificate list container bound'):
        CertificateReader(tmp_path).read(row['certificate_ref'],row)


@pytest.mark.parametrize('extra',['empty_directory','nested_bin','nested_json','orphan_json'])
def test_resealed_certificate_orphans_and_subdirectories_rejected(case,extra):
    from cvar_portfolio.q5_multiasset.audit_inputs import manifest
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    root,cfg=case;account=root/'accounts/R2';folder=account/'certificates'
    if extra=='orphan_json':write_json(folder/'orphan.json',{})
    else:
        nested=folder/'nested';nested.mkdir()
        if extra=='nested_bin':(nested/'orphan.bin').write_bytes(b'unbound')
        elif extra=='nested_json':write_json(nested/'orphan.json',{})
    seal(root)
    assert manifest(root)['scope']=='sealed'  # Outer hashes alone permit the extra evidence.
    reader=CertificateReader(account)
    for row in [json.loads(s) for s in (account/'solver.jsonl').read_text(encoding='utf-8').splitlines()]:
        reader.read(row['certificate_ref'],row)
    with pytest.raises(ValueError,match='flat files|orphan/missing certificate evidence'):
        reader.verify_coverage()
    assert not audit_risk(account,root/'inputs',cfg)['passed']


@pytest.mark.parametrize('assets',[1,1000,5226])
@pytest.mark.parametrize('nonfinite',[False,True])
def test_disk_bound_covers_six_attempts_and_all_nonfinite_paths(tmp_path,assets,nonfinite):
    n=257;rows=520+3*assets;nnz=1800+9*assets
    vector=lambda length:[None]*length if nonfinite else [1.2345678901234567]*length
    attempt={'x':vector(n),'z':vector(rows),'s':vector(rows),
             'certificate':{'normalized_z':[.125]*rows}}
    solve={'attempts':[copy.deepcopy(attempt) for _ in range(2)],'x':vector(n),'z':vector(rows),
           'model':{'A':{'shape':[rows,n],'data':[.125]*nnz,'indices':[0]*nnz,'indptr':[0]*(n+1)},
                    'P':{'shape':[n,n],'data':[.25]*9,'indices':[0]*9,'indptr':[0]*(n+1)},
                    'q':[.1]*n,'b':[.1]*rows}}
    solve['nonfinite_fields']=[]
    if nonfinite:
        solve['nonfinite_fields']=[f'solve.attempts[{i}].{key}[{j}]'
            for i in range(2) for key,length in [('x',n),('z',rows),('s',rows)] for j in range(length)]
        solve['nonfinite_fields'] += [f'solve.{key}[{j}]' for key,length in [('x',n),('z',rows)] for j in range(length)]
    value={'solves':[copy.deepcopy(solve) for _ in range(3)]}
    path,row=_write(tmp_path,value)
    assert CertificateReader(tmp_path).read(row['certificate_ref'],row)==value
    bound=solver_storage_bound()
    actual=path.stat().st_size+path.with_suffix('.bin').stat().st_size+len(json.dumps(row).encode())
    assert actual<=bound['fixed_bytes']+assets*bound['asset_bytes']


@pytest.mark.parametrize('arm',['T','G','S','B0','B1','R0','R1','R2'])
def test_compact_and_original_accounts_targets_metrics_and_risk_match(case,tmp_path,monkeypatch,arm):
    from cvar_portfolio.q5_multiasset import accounts
    from cvar_portfolio.q5_multiasset.audit_accounts import audit_account
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    from cvar_portfolio.q5_multiasset.evaluation import evaluate
    new,cfg,newstatus=shock_run(case,tmp_path/'new',arm)
    real_line=accounts._Evidence.line

    def legacy_write(path,value):
        accounts.atomic_json(path,value)
        return sha(path)

    def legacy_line(self,table,value):
        if table=='solver':
            value=dict(value);value['schema_version']=1;value.pop('certificate_sha256')
            value['diagnostics']=json.loads((self.root/value['certificate_ref']).read_text(encoding='utf-8'))
        return real_line(self,table,value)

    monkeypatch.setattr(accounts,'write_certificate',legacy_write)
    monkeypatch.setattr(accounts._Evidence,'line',legacy_line)
    old,_,oldstatus=shock_run(case,tmp_path/'old',arm)
    assert newstatus==oldstatus and newstatus['status']=='completed'
    newaccount=new/'accounts'/arm;oldaccount=old/'accounts'/arm
    for name in ('ledger.csv','orders.csv','fills.csv','events.csv','monitor.csv','targets.jsonl','status.json','last_state.json'):
        assert (newaccount/name).read_bytes()==(oldaccount/name).read_bytes(),name
    pd.testing.assert_frame_equal(pd.read_parquet(newaccount/'positions.parquet'),pd.read_parquet(oldaccount/'positions.parquet'))
    for path in (newaccount/'certificates').glob('*.json'):
        assert logical_certificate(path)==json.loads((oldaccount/'certificates'/path.name).read_text(encoding='utf-8'))
    def metrics(folder):
        return evaluate(pd.read_csv(folder/'ledger.csv'),pd.read_parquet(folder/'positions.parquet'),
                        pd.read_csv(folder/'fills.csv'),pd.read_csv(folder/'events.csv'),cfg)
    assert metrics(oldaccount)==metrics(newaccount)
    for audit in (audit_account,audit_risk):
        first=audit(newaccount,new/'inputs',cfg);second=audit(oldaccount,old/'inputs',cfg)
        assert first==second and first['passed'],(first,second)


@pytest.mark.parametrize('damage',['journal_ref','journal_duplicate','journal_missing','binary_orphan','sparse_index'])
def test_independent_risk_rejects_unbound_or_invalid_certificates(case,damage):
    from test_q5ma_audit import replace_certificate
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    root,cfg=case;account=root/'accounts/R2';journal=account/'solver.jsonl'
    records=[json.loads(x) for x in journal.read_text(encoding='utf-8').splitlines()]
    if damage=='journal_ref':records[0]['certificate_ref']=records[-1]['certificate_ref']
    elif damage=='journal_duplicate':records.append(records[0])
    elif damage=='journal_missing':records.pop(0)
    elif damage=='binary_orphan':(account/'certificates/orphan.bin').write_bytes(b'x')
    else:
        path=account/records[0]['certificate_ref'];value=logical_certificate(path)
        value['solves'][0]['model']['A']['indices'][0]=2**31
        replace_certificate(path,value)
        records=[json.loads(x) for x in journal.read_text(encoding='utf-8').splitlines()]
    journal.write_text(''.join(json.dumps(x)+'\n' for x in records),encoding='utf-8');seal(root)
    assert not audit_risk(account,root/'inputs',cfg)['passed']


def test_numerical_failure_keeps_two_attempts_nonfinite_paths_and_audit(case,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from cvar_portfolio.q5_multiasset import solver
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    def unavailable(P,q,A,b,cones,settings):
        result=SimpleNamespace(status='NumericalError',x=[np.nan]*len(q),z=[np.inf]*len(b),
            s=[-np.inf]*len(b),obj_val=np.nan,obj_val_dual=np.inf,r_prim=np.inf,r_dual=np.inf,
            iterations=settings.max_iter)
        return SimpleNamespace(solve=lambda:result)
    monkeypatch.setattr(solver.clarabel,'DefaultSolver',unavailable)
    root,cfg,status=shock_run(case,tmp_path,'R2')
    assert status['status']=='failed' and status['error_code']=='NUMERICAL_FAILURE'
    path=root/'accounts/R2/certificates/20240102.json';value=logical_certificate(path)
    solve=value['solves'][0]
    assert len(solve['attempts'])==2 and len(solve['nonfinite_fields'])>2500
    assert all(x is None for x in solve['x'])
    assert solve['nonfinite_reason']=='solver did not provide a finite value'
    assert 'solve.attempts[1].s[0]' in solve['nonfinite_fields']
    result=audit_risk(root/'accounts/R2',root/'inputs',cfg)
    assert result['passed'] and not result['execution_completed'],result
