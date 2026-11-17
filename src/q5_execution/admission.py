"""证券轴显式绑定与前向证据接入检查；结构通过不代表数据业务认证。"""
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .engine import Plan, execute


@dataclass(frozen=True)
class SecurityAxis:
    ids: tuple[str, ...]

    def __post_init__(self):
        ids=tuple(self.ids)
        if not ids or len(set(ids))!=len(ids):
            raise ValueError('empty or duplicate security identity')
        if any(not isinstance(x,str) or not (re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',x) or x=='INDEX:CBA00621') for x in ids):
            raise ValueError('ambiguous security identity: exchange or proxy namespace required')
        object.__setattr__(self,'ids',ids)

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.ids,separators=(',',':')).encode()).hexdigest()

    def align(self,values,source_ids,*,dimension=0):
        source=SecurityAxis(tuple(source_ids))
        if set(source.ids)!=set(self.ids):
            raise ValueError('security identity mismatch: missing incumbent or unexpected asset')
        a=np.asarray(values)
        if dimension<0 or dimension>=a.ndim or a.shape[dimension]!=len(source.ids):
            raise ValueError('asset dimension mismatch')
        position={code:i for i,code in enumerate(source.ids)}
        out=np.take(a,[position[c] for c in self.ids],axis=dimension)
        out.setflags(write=False)
        return out


@dataclass(frozen=True)
class IdentifiedPlan:
    axis: SecurityAxis
    plan: Plan

    def __post_init__(self):
        if len(self.axis.ids)!=len(self.plan.orders):
            raise ValueError('order axis mismatch')


def execute_identified(book_axis,book,identified,market_axis,market):
    if not book_axis.ids==identified.axis.ids==market_axis.ids:
        raise ValueError('execution security identity/order differs; explicitly align inputs first')
    return execute(book,identified.plan,market)


def require_admission(checks,required):
    failed=[name for name in required if checks.get(name)!='passed']
    if failed:
        raise ValueError('real execution admission blocked: '+', '.join(failed))


def _date(value):
    if isinstance(value,bool):
        raise ValueError('invalid date')
    text=str(value)
    if not re.fullmatch(r'\d{8}',text):
        raise ValueError('expected YYYYMMDD')
    datetime.strptime(text,'%Y%m%d')
    return int(text)


def _sha(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def forward_rejections(record,*,asof,expected_strategy,contract_sha,protected_intervals):
    """检查原始证据元数据/文件完整性；不读取旧目标值冒充费用后预测。

    返回空列表仅为结构/时点/哈希通过，仍须独立数据语义认证及跨记录审计。
    文件存在及哈希不能证明提供方叙述真实，不自动设置evidence_verified。
    """
    reasons=[]
    if record.get('strategy_id')!=expected_strategy:reasons.append('strategy_mismatch')
    if record.get('purpose')!='development_oos':reasons.append('not_development_oos')
    if record.get('execution_contract_sha')!=contract_sha:reasons.append('execution_contract_mismatch')
    dates={}
    for field in ('decision_date','execution_date','available_date','model_fit_until','preprocessing_until',
                  'selection_until','label_maturity_until'):
        try:dates[field]=_date(record.get(field))
        except (ValueError,TypeError):reasons.append(field+'_missing_or_invalid')
    asof=_date(asof)
    decision,execution,available=(dates.get(k) for k in ('decision_date','execution_date','available_date'))
    if decision is not None and execution is not None and not decision<execution:
        reasons.append('execution_not_after_decision')
    if available is not None and execution is not None and not execution<=available<asof:
        reasons.append('not_mature_at_calibration')
    for name in ('model_fit_until','preprocessing_until','selection_until','label_maturity_until'):
        if name in dates and decision is not None and dates[name]>=decision:
            reasons.append(name+'_not_before_decision')
    if decision is not None and execution is not None:
        if any(decision<=hi and execution>=lo for lo,hi in protected_intervals):
            reasons.append('protected_test_interval')
    for field in ('predicted_after_fee_cvar','actual_cvar'):
        value=record.get(field)
        if not isinstance(value,(float,int)) or isinstance(value,bool) or not np.isfinite(value):
            reasons.append(field+'_missing_or_invalid')
    for name in ('asset_axis_sha','model_sha'):
        if not _sha(record.get(name)):reasons.append(name+'_missing_or_invalid')
    evidence=record.get('evidence',{})
    if not isinstance(evidence,dict):evidence={}
    for name in ('training','decision','execution','data_contract'):
        ref=evidence.get(name)
        if not isinstance(ref,dict) or not ref.get('path') or not _sha(ref.get('sha256')):
            reasons.append('evidence_missing:'+name);continue
        try:
            with Path(ref['path']).open('rb') as stream:
                actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=ref['sha256']:reasons.append('evidence_hash_mismatch:'+name)
        except (OSError,ValueError,TypeError):reasons.append('evidence_unreadable:'+name)
    return reasons
