"""执行缓冲只接受已成熟、时间前向的开发证据；合成证据不得用于真实训练。"""
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np


class CalibrationUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class Observation:
    decision: int
    execution: int
    model_fit_until: int
    predicted_cvar: float
    actual_cvar: float
    split: str
    evidence_verified: bool = False


@dataclass(frozen=True)
class BufferEstimate:
    value: float
    domain: str
    count: int
    asof: int
    last_execution: int
    quantile: float
    evidence_hash: str

    def require_real(self):
        if self.domain!='verified_development_oos':
            raise CalibrationUnavailable('真实缓冲缺少已验证时间前向开发证据')
        return self.value


def calibrate(observations, *, asof, quantile=.95, min_observations=52):
    rows=tuple(observations)
    if not 0<quantile<1 or min_observations<1:
        raise ValueError('invalid calibration protocol')
    if len(rows)<min_observations:
        raise CalibrationUnavailable('insufficient mature execution records')
    domains={r.split for r in rows}
    if len(domains)!=1 or not domains <= {'synthetic','development_oos'}:
        raise ValueError('禁止测试/混合用途记录参与校准')
    if len({r.execution for r in rows})!=len(rows) or any(b.execution<=a.execution for a,b in zip(rows,rows[1:])):
        raise ValueError('duplicate/unsorted calibration sessions')
    for r in rows:
        if not r.model_fit_until<r.decision<r.execution<asof:
            raise ValueError('future or in-sample calibration evidence')
        if not np.isfinite([r.predicted_cvar,r.actual_cvar]).all():
            raise ValueError('nonfinite calibration error')
    if domains=={'development_oos'} and not all(r.evidence_verified for r in rows):
        raise CalibrationUnavailable('开发记录须另经证据审计；仅日期字段不构成认证')
    errors=[max(0.,r.actual_cvar-r.predicted_cvar) for r in rows]
    digest=hashlib.sha256(json.dumps([asdict(r) for r in rows],sort_keys=True).encode()).hexdigest()
    return BufferEstimate(float(np.quantile(errors,quantile,method='higher')),
        'synthetic' if domains=={'synthetic'} else 'verified_development_oos',len(rows),asof,
        rows[-1].execution,quantile,digest)
