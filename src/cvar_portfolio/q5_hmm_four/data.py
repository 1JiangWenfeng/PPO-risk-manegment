"""复用原始评分与HMM；明确保留原Q5时间轴和缺失情景代理。"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cvar_portfolio.etf.artifacts import sha256
from cvar_portfolio.q5_four_bucket.data import REPO, read, require, safe_child

CONFIG = REPO/'configs/q5-hmm-four-experiment2.json'


def reference_module():
    path = REPO/'scripts/replay_q5_original_two_changes.py'
    spec = importlib.util.spec_from_file_location('q5_experiment2_original', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind():
    original = reference_module()
    sources = original.bind()
    entries = read(original.CACHE/'manifest.json')['files']
    names = ['market-cache/can_buy.npy', 'market-cache/can_sell.npy',
             *[f'market-cache/raw/{name}.npy' for name in ('close','high','low','volume','amt','pct_chg')]]
    for name in names:
        path = original.CACHE/name
        require(sha256(path) == entries[name], 'source changed: '+name)
        sources[str(path)] = entries[name]
    frozen = Path('D:/AI风险管理/q5-original-hmm-cvar/stock5bp-511010-v1')
    marker = frozen/'publish.done.json'
    require(sha256(marker)=='1db3c9556b31c8ee5efab858cffadfa16a91d52fd85b2c284aa26afec94de128', 'reference marker')
    sources[str(marker)] = sha256(marker)
    for name in ('changed-stock5-etf511010/risk_weekly.csv',):
        path = frozen/name
        require(sha256(path)==read(marker)['files'][name.replace('/','\\')], 'reference risk changed')
        sources[str(path)] = sha256(path)
    for i in range(142):
        name = f'changed-stock5-etf511010/certificates/{i:03}.npz'
        path = frozen/name
        require(sha256(path)==read(marker)['files'][name.replace('/','\\')], 'reference basket certificate changed')
        sources[str(path)] = sha256(path)
    retained = REPO/'docs/experiment-results/q5-5bp-511010-reference-v1.json'
    require(read(retained)['source']['publish_marker_sha256']==sources[str(marker)], 'retained reference identity')
    sources[str(retained)] = sha256(retained)
    return sources


class Inputs:
    def __init__(self, cfg):
        self.cfg = cfg
        module = reference_module()
        self.root = module.CACHE
        schema = read(self.root/'inputs/schema.json')
        self.dates = np.asarray(schema['dates'], dtype=np.int64)
        self.codes, self.stocks = schema['codes'], schema['stock_codes']
        self.positions = {c:i for i,c in enumerate(self.codes)}
        self.stock_positions = {c:i for i,c in enumerate(self.stocks)}
        self.prices = np.load(self.root/'market-cache/prices.npy', mmap_mode='r')
        self.forward = np.load(self.root/'market-cache/prepared/returns.npy', mmap_mode='r')
        self.buy = np.load(self.root/'market-cache/can_buy.npy', mmap_mode='r')
        self.sell = np.load(self.root/'market-cache/can_sell.npy', mmap_mode='r')
        self.raw = {n:np.load(self.root/f'market-cache/raw/{n}.npy', mmap_mode='r')
                    for n in ('close','high','low','volume','amt','pct_chg')}
        self.original, _ = module.modules()
        old_cfg = read(module.BUNDLE/'configs/strategy.json')
        self.days, self.signal_rows = self.original.weekly_calendar(self.dates, old_cfg['test'])
        require(len(self.days)==cfg['days'] and cfg['start']==int(self.dates[self.days[0]]) and
                cfg['end']==int(self.dates[self.days[-1]]), 'fixed evaluation required')
        self.potential = np.arange(self.days[0]-1, self.days[-1]+1)
        self.first = int(self.potential[0])
        rows = np.load(self.root/'alpha/frozen_alpha/rows.npy', mmap_mode='r')
        places = np.searchsorted(rows, self.potential)
        require(np.array_equal(rows[places],self.potential), 'raw scoring dates')
        score = np.load(self.root/'alpha/frozen_alpha/raw_score.npy', mmap_mode='r')[places]
        _, self.q = self.original.q5_panel(score, self.potential, span=15, buffer=2.25)
        self.states = pd.read_parquet(self.root/'inputs/states.parquet')
        self.state_index = self.states.set_index('date')
        self.probabilities_array = self.state_index.reindex(self.dates)[['p_low','p_normal','p_stress']].to_numpy(float)
        # 与已保留实验142次实际股票篮子精确匹配，不使用新版risk mask后的篮子。
        for i, row in enumerate(self.signal_rows):
            with np.load(module.OUTPUT/f'changed-stock5-etf511010/certificates/{i:03}.npz') as cert:
                np.testing.assert_array_equal(self.q[row-self.first], cert['q5'])
        self.reference_budgets = pd.read_csv(module.OUTPUT/'changed-stock5-etf511010/risk_weekly.csv').set_index('signal_date').budget

    def basket(self, day):
        weights = self.q[day-self.first]
        return {c:float(w) for c,w in zip(self.stocks, weights) if w>0}

    def probabilities(self, day):
        return self.original.scenario_weights(self.probabilities_array, day, 252, .5, 4.)

    def returns(self, day, codes, peer_day=None):
        # 原返回数组是区间起点对齐；截至day的252段为day-252..day-1。
        peers = self.basket(day if peer_day is None else peer_day)
        peer_ids = [self.stock_positions[c] for c in peers]
        peers_r = np.asarray(self.forward[day-252:day,peer_ids])
        good = np.isfinite(peers_r)
        count = good.sum(axis=1)
        average = np.divide(np.where(good,peers_r,0.).sum(axis=1),count,
                            out=np.zeros(252),where=count>0)
        result = []
        for code in codes:
            if code in self.stock_positions:
                value = np.asarray(self.forward[day-252:day,self.stock_positions[code]])
                value = np.where(np.isfinite(value),value,average)
            else:
                prices = self.prices[day-252:day+1,self.positions[code]]
                require(np.isfinite(prices).all() and (prices>0).all(), 'ETF history incomplete')
                value = prices[1:]/prices[:-1]-1
            result.append(value)
        return np.column_stack(result)

    def snapshot(self, day):
        q = self.basket(day)
        codes = [*q,'511010.SH','518880.SH']
        r = self.returns(day,codes)
        categories = np.column_stack((r[:,:len(q)]@np.array(list(q.values())),r[:,-2:]))
        state = self.state_index.loc[int(self.dates[day])]
        require(int(state.fit_cutoff)<int(self.dates[day]), 'future HMM fit')
        return dict(date=int(self.dates[day]),q=q,returns=categories.tolist(),
                    probabilities=self.probabilities(day).tolist(),equity=float(state.hybrid_stock))

    def quotes(self, day, codes):
        values = {}
        for code in codes:
            column = self.positions[code]
            value = self.prices[day,column]
            if not np.isfinite(value) or value<=0:
                past = self.prices[:day+1,column]
                valid = np.flatnonzero(np.isfinite(past)&(past>0))
                require(len(valid)>0, 'no past valuation: '+code)
                value = past[valid[-1]]
            values[code] = float(value)
        return values

    def flags(self, day, codes):
        buy, sell = {},{}
        for code in codes:
            if code in self.stock_positions:
                j = self.stock_positions[code]
                close,high,low,volume,amount,change = [self.raw[n][day,j] for n in ('close','high','low','volume','amt','pct_chg')]
                valid = all(np.isfinite(v) and v>0 for v in (close,high,low,volume,amount)) and close>=low*(1-1e-4) and close<=high*(1+1e-4)
                direction = change if np.isfinite(change) else close-self.quotes(day-1,[code])[code]
                one = np.isclose(low,high,rtol=1e-8,atol=1e-8)
                buy[code] = bool(valid and not(one and (direction>0 or not np.isfinite(direction))))
                sell[code] = bool(valid and not(one and (direction<0 or not np.isfinite(direction))))
            else:
                j = self.positions[code]
                buy[code],sell[code] = bool(self.buy[day,j]),bool(self.sell[day,j])
        return buy,sell
