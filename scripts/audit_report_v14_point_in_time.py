"""Read-only timing and lineage audit of the accounts reported in v1.4."""
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'artifacts/joint-ppo/ten-bp-v4'
PRIOR = ROOT/'artifacts/joint-ppo/bond28-transition-v1'
A500 = ROOT/'artifacts/joint-ppo/a500-five-methods-v1'
OUT = ROOT/'artifacts/report-v14-point-in-time-audit'
FORWARD = ROOT/'artifacts/multiasset-ppo/without-a500-v2'
HMM = ROOT/'artifacts/joint-ppo/hmm-five-state-v1'
BONDS = PRIOR/'bond-input'
BOND_KEYS = ROOT/'artifacts/treasury-top10/research-v2/models'
CACHE = Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
A500_COLUMNS = {'CAL_C26-185','CAL_C26-216','CAL_C23-030','CAL_C26-273','CAL_C26-135'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def check_files(folder, files):
    for name, expected in files.items():
        assert digest(folder/name) == expected, name
    return len(files)


def main():
    binding = read(ROOT/'configs/report-current-evidence.json')
    assert digest(ROOT/binding['report_pdf']) == binding['pdf_sha256']
    accounts = {k: Path(v) for k, v in binding['account_paths'].items()}
    dates = read(CACHE/'inputs/schema.json')['dates']
    position = {d: i for i,d in enumerate(dates)}
    week = [date(int(str(d)[:4]), int(str(d)[4:6]), int(str(d)[6:])).isocalendar()[:2] for d in dates]
    weekly = [d for i, d in enumerate(dates[:-1]) if week[i] != week[i+1]]
    source = read(RUN/'inputs.json')
    forward = FORWARD/'forward-complete-2026-v1'
    assert digest(forward/'complete.json') == source['corrected_forward']
    assert digest(CACHE/'manifest.json') == source['stock_market_manifest']
    assert digest(BONDS/'complete.json') == source['treasury_model_manifest']
    assert digest(PRIOR/'complete.json') == read(RUN/'predecessor.json')['sha256']
    hashes = {p.name: check_files(p, read(p/'complete.json')['files']) for p in (RUN, accounts['equal25'], A500, forward, HMM)}
    hashes['bond_input'] = check_files(BONDS, read(BONDS/'complete.json')['artifacts'])
    hashes['market_cache'] = check_files(CACHE, read(RUN/'market-source-check.json'))
    code_mismatch = [name for name, sha in read(RUN/'code.json').items()
                     if not (ROOT/name).is_file() or digest(ROOT/name) != sha]

    stock_years = {}
    for e in read(forward/'complete.json')['annual_evidence']:
        year = e['year']
        folder = FORWARD/f'forward-{year}-v1'
        assert read(folder/'prepared.json') == e
        latest = e['last_maturity']
        assert latest < e['cutoff_exclusive']
        assert position[e['last_signal']]+6 == position[latest]
        assert set(e['excluded_features']) == A500_COLUMNS
        for model in ('LightGBM','XGBoost','MLP'):
            model_dir = folder/model
            trained = read(model_dir/'trained.json')
            prediction = read(model_dir/'predicted.json')
            assert trained['last_maturity'] == latest
            assert trained['prepared_sha256'] == digest(folder/'prepared.json')
            assert trained['checkpoint_sha256'] == digest(model_dir/trained['checkpoint'])
            assert prediction['trained_sha256'] == digest(model_dir/'trained.json')
            assert prediction['scores_sha256'] == digest(model_dir/'scores.npy')
        score_dates = np.load(folder/'dates.npy')
        assert (score_dates//10000 == year).all() and latest < int(score_dates[0])
        stock_years[year] = dict(maturity=latest, score_first=int(score_dates[0]),score_last=int(score_dates[-1]),
                                matrix_files_present=sum((folder/f'{kind}.npy').is_file() for kind in ('tree','linear')))

    by_signal = {e['signal_date']:e for e in read(PRIOR/'bond-selection.json').values()}
    bond_years = {}
    for e in read(BONDS/'training.json'):
        year = e['version_year']
        keys = {kind: pl.read_parquet(BOND_KEYS/str(year)/f'{kind}_keys.parquet') for kind in ('fit','earlystop')}
        fit_end = keys['fit']['exit_date'].max()
        early_end = keys['earlystop']['exit_date'].max()
        assert fit_end.isoformat() == e['latest_fit_exit'] and early_end.isoformat() == e['latest_earlystop_exit']
        assert fit_end < date.fromisoformat(e['earlystop_start']) and early_end < date.fromisoformat(e['cutoff'])
        bond_years[year] = dict(fit_last_label=str(fit_end), earlystop_last_label=str(early_end))
    for signal, e in by_signal.items():
        assert e['cutoff'] == dates[position[signal]-1]
        assert e['extra_factor_latest_quote'] < e['cutoff']
        assert e['latest_training_label'] <= e['cutoff'] and e['input_columns'] == 28

    states = pl.read_parquet(CACHE/'inputs/states.parquet',columns=['date','fit_cutoff']).drop_nulls()
    assert (states['fit_cutoff'] < states['date']).all()
    hmm_maps = {e['signal']: e for e in read(HMM/'mapping-evidence.json')}
    assert len(hmm_maps) == 142 and all(e['fit_cutoff'] < e['cutoff'] < e['signal'] for e in hmm_maps.values())

    eligible = np.load(CACHE/'market-cache/prepared/eligible.npy', mmap_mode='r')
    closes = np.load(CACHE/'market-cache/prepared/close.npy', mmap_mode='r')
    returns = np.load(CACHE/'market-cache/prepared/returns.npy', mmap_mode='r')
    universe = dict(panel_codes=int(eligible.shape[1]), coverage={})
    seen = np.zeros(eligible.shape[1], dtype=bool)
    cutoffs = {20201230,20231228,20250102,20251230}
    for i, day in enumerate(dates):
        row = closes[i]
        seen |= np.isfinite(row) & (row > 0)
        if day in cutoffs:
            universe['coverage'][day] = dict(codes_with_close_seen=int(seen.sum()),
                codes_without_close_yet=int((~seen).sum()), eligible_today=int(eligible[i].sum()))
    # The market cache stores each close-to-close return on the interval-start row.
    # Confirm alignment on the real cache before interpreting the CVaR slice.
    first_return_row = max(0,int(np.searchsorted(dates,20170101))-20)
    for start in range(first_return_row,len(dates)-1,96):
        stop = min(start+96,len(dates)-1)
        with np.errstate(invalid='ignore',divide='ignore'):
            np.testing.assert_allclose(returns[start:stop], closes[start+1:stop+1]/closes[start:stop]-1,
                                       atol=0,rtol=0,equal_nan=True)
    assert np.isnan(returns[-1]).all()
    training_audit = {}
    score_dates = np.load(forward/'dates.npy')
    q = np.load(forward/'q.npy', mmap_mode='r')
    score_pos = {int(d):i for i,d in enumerate(score_dates)}
    for year, e in read(RUN/'annual-boundaries.json').items():
        bound = e['last_training_date']
        cutoff, first = dates[position[e['first_signal']]-1], e['first_signal']
        assert bound == cutoff < first
        train = [d for d in weekly if 20210104 <= dates[position[d]+1] <= bound]
        assert len(train) == e['decisions']
        assert all(by_signal[d]['latest_training_label'] <= dates[position[d]-1] for d in train)
        assert all(stock_years[dates[position[d]-1]//10000]['maturity'] < dates[position[d]-1] for d in train)
        folder = RUN/'retrained_ppo_10bp'/f'policy-{year}'
        assert read(folder/'complete.json')['checkpoint_sha256'] == digest(folder/'checkpoint-20.pt')
        log = list(rows(folder/'training.jsonl'))
        assert [r['episode'] for r in log] == list(range(1,21))
        assert all(r['decisions'] == len(train) for r in log)
        for episode in range(1,21):
            with np.load(folder/f'rollout-{episode:02d}.npz', allow_pickle=False) as rollout:
                assert rollout['observations'].shape == (len(train),62)
                assert rollout['dones'][-1] and not rollout['dones'][:-1].any()
                expected_fraction = [(q[score_pos[dates[position[d]-1]]]>0).sum()/eligible.shape[1] for d in train]
                np.testing.assert_array_equal(rollout['observations'][:,21],np.asarray(expected_fraction,dtype=np.float32))
                if episode == 20:
                    same_day = [j for j in range(1,len(train)) if dates[position[train[j-1]]+1]==train[j]]
                    unfilled_examples = [{
                        'signal':train[j], 'cutoff':dates[position[train[j]]-1],
                        'previous_order_filled_on_signal_day':True,
                        'unfilled_fraction_in_observation':float(rollout['observations'][j,54]),
                    } for j in same_day]
        training_audit[year] = dict(first_train_signal=train[0], last_train_signal=train[-1],
                                    training_through=bound, signals=len(train), episodes=len(log), first_eval_signal=first,
                                    first_eval_execution=dates[position[first]+1],
                                    prior_execution_same_as_next_signal=len(same_day),
                                    rollout_20_signal_day_execution_examples=unfilled_examples)

    timeline = {}
    for name, path in accounts.items():
        decisions = list(rows(path/'decisions.jsonl'))
        lookup = {d['order']['execution_date']:d for d in decisions}
        observed = {d['cutoff'] for d in decisions} | {d['signal_date'] for d in decisions}
        ledger = {}
        history_dates = []
        trades_count = 0
        for day in rows(path/'ledger.jsonl'):
            d = day['date']; history_dates.append(d)
            if d in observed:
                ledger[d] = {k:day[k] for k in ('units','cash','cashflows')}
            for trade in day['trades']:
                if trade['requested_delta']:
                    step = lookup[d]
                    assert trade['execution_date'] == d and trade['signal_date'] == step['signal_date']
                    assert abs(trade['requested_delta']-step['order']['delta'][trade['code']]) < 1e-7
                    trades_count += 1
        assert len(decisions) == len(lookup) == 142
        assert history_dates == [d for d in dates if 20240102 <= d <= 20260930] and len(history_dates) == 666
        modified = []
        for d in decisions:
            signal, cutoff, execute = d['signal_date'], d['cutoff'], d['order']['execution_date']
            i = position[signal]
            assert signal in weekly and (cutoff, execute) == (dates[i-1], dates[i+1])
            assert d['order']['signal_date'] == signal
            if name != 'equal25':
                assert stock_years[cutoff//10000]['maturity'] < cutoff
                e = by_signal[signal]
                assert e['latest_training_label'] <= cutoff
            if name == 'hmm_cvar':
                assert hmm_maps[signal]['cutoff'] == cutoff
            if signal in ledger and cutoff in ledger:
                a, b = ledger[cutoff], ledger[signal]
                if a['cash'] != b['cash'] or a['units'] != b['units']:
                    modified.append(dict(signal=signal, cutoff=cutoff, execution=execute,
                        cash_change=b['cash']-a['cash'], units_changed=a['units'] != b['units'],
                        signal_day_is_previous_execution=signal in lookup,
                        events=[{k:f[k] for k in ('code','date','kind','credit')} for f in b['cashflows']]))
        timeline[name] = dict(decisions=len(decisions), days=len(history_dates), requests_checked=trades_count,
            account_state_changed_by_signal_day=modified,
            pre_a500_release_executions=sum(d<20240923 for d in lookup))

    nav = pd.read_csv(A500/'normalized-nav.csv').set_index('date')
    assert len(nav) == 667 and 20240923 in nav.index
    sub = nav.loc[20240923:]
    post_launch = {k:float(sub[k].iloc[-1]/sub[k].iloc[0]-1) for k in sub.columns}
    report = dict(hashes=hashes, code_mismatch=code_mismatch, stock_years=stock_years, bond_years=bond_years,
        full_panel_pooled_stock_count=universe, checked_stock_return_cache_rows=len(dates)-1-first_return_row,
        bond_snapshots=len(by_signal), three_state_days=len(states), five_state_decisions=len(hmm_maps),
        ppo_training=training_audit, accounts=timeline,
        index_pre_release_days=sum(20240102 <= d < 20240923 for d in nav.index),
        post_launch_comparison_from_20240923_close=post_launch)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    compact = {k:len(v['account_state_changed_by_signal_day']) for k,v in timeline.items()}
    print(json.dumps(dict(hashes=hashes, code_mismatch=code_mismatch, state_changes=compact,
                          index_pre_release_days=report['index_pre_release_days'], post_launch=post_launch),ensure_ascii=False))


if __name__ == '__main__':
    main()
