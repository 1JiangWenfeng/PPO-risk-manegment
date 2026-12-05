"""Separately report target turnover and executed half-L1 including fee-free cash."""
import argparse
import json
import math
from pathlib import Path

from report_joint_bond_selection import read, digest, verify_files


def audit(folder):
    decisions=[json.loads(s) for s in (folder/'decisions.jsonl').open(encoding='utf-8')]
    by_day={d['order']['execution_date']:d for d in decisions}
    rows=[]
    for line in (folder/'ledger.jsonl').open(encoding='utf-8'):
        row=json.loads(line)
        if row['date'] not in by_day:
            continue
        d=by_day[row['date']]
        units=dict(row['units'])
        prices=dict(row['markets'])
        gross=net=0.
        for trade in row['trades']:
            delta=trade['filled_delta']
            if delta:
                code=trade['code']
                units[code]=units.get(code,0.)-delta
                prices[code]=trade['price']
                value=delta*trade['price']
                gross+=abs(value);net+=value
        cash_before=row['cash']+net+row['fee']
        pretrade_nav=math.fsum([cash_before,*(u*prices[c] for c,u in units.items())])
        assert pretrade_nav>0
        executed=(gross+abs(net))/(2*pretrade_nav)
        rows.append(dict(date=row['date'],target=d['target']['certificate']['target_turnover'],
            executed_including_cash=executed,gross_security_half_turnover=gross/(2*pretrade_nav)))
    return dict(decisions=len(rows),target_max=max(r['target'] for r in rows),
        executed_max=max(r['executed_including_cash'] for r in rows),
        executed_over_50_count=sum(r['executed_including_cash']>.5+2e-6 for r in rows),
        rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    count=verify_files(args.source)
    results={name:audit(args.source/name/'mapped') for name,row in read(args.source/'outcomes.json').items()
             if row['status']=='completed'}
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(accounts=results,verified_source_files=count,
        definition='executed: (sum(abs(filled_value))+abs(sum(filled_value)))/(2*pretrade_nav); excludes fees from cash leg; prices use execution price where filled, marks elsewhere',
        source_manifest_sha256=digest(args.source/'complete.json'),script_sha256=digest(Path(__file__)))
    (args.output/'turnover.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
