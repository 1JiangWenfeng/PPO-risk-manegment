"""Read-only local history and causal day-level views for PPO research."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CACHE = Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
BUNDLE = REPO/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'
ETF_CODES = ('511010.SH', '518880.SH')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def original_modules():
    if str(BUNDLE) not in sys.path:
        sys.path.insert(0, str(BUNDLE))
    from q5risk import regime, model
    return regime, model


def validate_market_sources():
    expected='a12e1d44f6a4f81785efd3e156474a721b174adcb134ffe24225a32c3224de5a'
    if digest(CACHE/'manifest.json')!=expected:
        raise ValueError('read-only production cache manifest identity changed')
    files=json.loads((CACHE/'manifest.json').read_text(encoding='utf-8'))['files']
    names=['inputs/schema.json','inputs/states.parquet','market-cache/prices.npy',
           'market-cache/prepared/returns.npy',
           *[f'market-cache/raw/{k}.npy' for k in ('close','high','low','volume','amt','pct_chg')]]
    result={}
    for name in names:
        actual=digest(CACHE/name)
        if actual!=files[name]:raise ValueError(f'market source changed: {name}')
        result[name]=actual
    return result


def audit_etf_history(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    dates=np.load(folder/'dates.npy');prices=np.load(folder/'prices.npy');tradable=np.load(folder/'tradable.npy')
    positions={int(d):i for i,d in enumerate(dates)}
    seen=np.zeros(prices.shape,bool)
    for name,sha in manifest['source_hashes'].items():
        blob=Path(name).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=sha:raise ValueError('ETF source changed: '+name)
        for row in csv.DictReader(blob.decode('utf-8-sig').splitlines()):
            if row['TS代码'] not in ETF_CODES:continue
            i,j=positions[int(row['交易日期'])],ETF_CODES.index(row['TS代码'])
            if seen[i,j] or prices[i,j]!=float(row['收盘价(元)'])*float(row['复权因子']):
                raise ValueError('ETF duplicate/price reconciliation failed')
            if tradable[i,j]!=(float(row['成交量(手)'])>0 and float(row['成交额(千元)'])>0):
                raise ValueError('ETF tradability reconciliation failed')
            seen[i,j]=True
    if not seen.all():raise ValueError('ETF row coverage reconciliation failed')
    return {name:digest(folder/name) for name in ('dates.npy','prices.npy','tradable.npy','manifest.json')}


def build_etf_history(output, end=20221230):
    """Keep one source throughout; original close*factor is a research unit."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    schema = json.loads((CACHE/'inputs/schema.json').read_text(encoding='utf-8'))
    dates = np.array([d for d in schema['dates'] if d <= end], dtype=np.int64)
    locations = {int(d): i for i, d in enumerate(dates)}
    prices = np.full((len(dates), 2), np.nan)
    tradable = np.zeros(prices.shape, bool)
    hashes = {}
    for year in range(2016, end//10000+1):
        for path in sorted((REPO.parent/'数据/ETF数据'/str(year)).glob('*.csv')):
            if int(path.name[:8]) > end:
                continue
            blob = path.read_bytes()
            hashes[str(path)] = hashlib.sha256(blob).hexdigest()
            for row in csv.DictReader(blob.decode('utf-8-sig').splitlines()):
                code = row['TS代码']
                if code not in ETF_CODES:
                    continue
                day = int(row['交易日期'])
                if day not in locations:
                    raise ValueError(f'ETF date outside stock calendar: {day}')
                i, j = locations[day], ETF_CODES.index(code)
                close, factor = float(row['收盘价(元)']), float(row['复权因子'])
                if np.isfinite(prices[i,j]) or not np.isfinite(close*factor) or min(close,factor)<=0:
                    raise ValueError(f'duplicate/invalid ETF row {day} {code}')
                prices[i,j] = close*factor
                tradable[i,j] = float(row['成交量(手)']) > 0 and float(row['成交额(千元)']) > 0
    if not np.isfinite(prices).all():
        raise ValueError('ETF calendar incomplete; no backward/forward filling permitted')
    old = np.load(CACHE/'market-cache/prices.npy', mmap_mode='r')
    overlap = []
    for j, code in enumerate(ETF_CODES):
        a = np.asarray(old[:len(dates), schema['codes'].index(code)])
        valid = np.isfinite(a) & (a > 0)
        pair = valid[1:] & valid[:-1]
        old_r = np.divide(a[1:], a[:-1], out=np.full(len(a)-1,np.nan), where=pair)-1
        new_r = prices[1:,j]/prices[:-1,j]-1
        diff = new_r[pair]-old_r[pair]
        overlap.append(dict(code=code, observations=int(pair.sum()),
                            max_abs_return_difference=float(np.max(np.abs(diff))),
                            mean_abs_return_difference=float(np.mean(np.abs(diff)))))
    np.save(output/'dates.npy', dates)
    np.save(output/'prices.npy', prices)
    np.save(output/'tradable.npy', tradable)
    save_json(output/'manifest.json', dict(status='research_unverified', codes=ETF_CODES,
        end=int(dates[-1]), rows=len(dates), source_hashes=hashes,
        price='raw_close * adj_factor; constant research units, not certified physical ETF shares',
        overlap=overlap, availability='assumed available after daily close; not vendor-certified'))
    return overlap


class Market:
    """All accesses are indexed by current date; old matrices stay memory mapped."""
    def __init__(self, forward_dir, etf_dir, *, through=None):
        self.forward_dir = Path(forward_dir)
        self.etf_dir = Path(etf_dir) if etf_dir is not None else None
        schema = json.loads((CACHE/'inputs/schema.json').read_text(encoding='utf-8'))
        self.dates = (np.load(self.etf_dir/'dates.npy') if self.etf_dir is not None
                      else np.asarray(schema['dates'], dtype=np.int64))
        if through is not None:
            self.dates = self.dates[self.dates <= through]
        self.stocks = list(schema['stock_codes'])
        self.codes = self.stocks + (list(ETF_CODES) if self.etf_dir is not None else [])
        self.n = len(self.stocks)
        self.positions = {c:i for i,c in enumerate(self.codes)}
        self.stock_positions = {c:i for i,c in enumerate(self.stocks)}
        self.price_map = np.load(CACHE/'market-cache/prices.npy', mmap_mode='r')
        self.price_columns = [schema['codes'].index(c) for c in self.stocks]
        self.forward = np.load(CACHE/'market-cache/prepared/returns.npy', mmap_mode='r')
        self.raw = {k:np.load(CACHE/f'market-cache/raw/{k}.npy', mmap_mode='r')
                    for k in ('close','high','low','volume','amt','pct_chg')}
        self.etf = (np.load(self.etf_dir/'prices.npy', mmap_mode='r')[:len(self.dates)]
                    if self.etf_dir is not None else None)
        self.etf_tradable = (np.load(self.etf_dir/'tradable.npy', mmap_mode='r')[:len(self.dates)]
                             if self.etf_dir is not None else None)
        self.regime, self.model = original_modules()
        self.states = pd.read_parquet(CACHE/'inputs/states.parquet').set_index('date').reindex(self.dates)
        self.probs = self.states[['p_low','p_normal','p_stress']].to_numpy(float)
        self._q_cache = {}
        self._context = {}

    def attach_scores(self, dates, scores):
        """Scores must be annual-forward artifacts, never frozen-2023 inference."""
        dates = np.asarray(dates)
        rows = np.searchsorted(self.dates, dates)
        if (rows>=len(self.dates)).any() or not np.array_equal(self.dates[rows], dates):
            raise ValueError('forward score dates outside local market')
        ranks, q = self.model.q5_panel(scores, rows, span=15, buffer=2.25)
        self.score_rows, self.ranks, self.q = rows, ranks, q
        self.score_positions = {int(d):i for i,d in enumerate(rows)}

    def signal(self, day):
        i = self.score_positions[day]
        return self.q[i], self.ranks[i]

    def ready(self, day):
        return (day in self.score_positions and day>=252
                and np.isfinite(self.probs[day-252:day+1]).all()
                and int(self.states.iloc[day].fit_cutoff)<int(self.dates[day]))

    def probabilities(self, day):
        return self.regime.scenario_weights(self.probs, day, 252, .5, 4.)

    def scenarios(self, day, ids=None):
        q, _ = self.signal(day)
        r = np.asarray(self.forward[day-252:day], dtype=float)
        peer = r[:, q>0]
        valid = np.isfinite(peer)
        count = valid.sum(axis=1)
        if (count==0).any():
            raise ValueError('no current-Q5 peer for missing historical returns')
        avg = np.where(valid,peer,0).sum(axis=1)/count
        if ids is not None:
            r = r[:,ids]
        r = np.where(np.isfinite(r), r, avg[:,None])
        e = self.etf[day-252:day+1]
        return np.column_stack((r, e[1:]/e[:-1]-1))

    def context(self, day):
        """Cache only tiny exogenous summaries, never full historical stock matrices."""
        if day not in self._context:
            from cvar_portfolio.q5_multiasset.risk import weighted_cvar
            q,_=self.signal(day)
            ids=np.flatnonzero(q>0)
            r=self.scenarios(day,ids)
            categories=np.column_stack((r[:,:len(ids)]@q[ids],r[:,-2:]))
            probabilities=self.probabilities(day)
            state=self.states.iloc[day]
            equity=float(state.hybrid_stock)
            budget=weighted_cvar(-(categories@np.array([equity,1-equity,0.])),probabilities)
            self._context[day]=(categories,probabilities,equity,float(state.single_cap),budget)
        return self._context[day]

    def current_risk(self, day, weights):
        from cvar_portfolio.q5_multiasset.risk import weighted_cvar
        ids=np.flatnonzero(weights[:self.n]>0)
        if not len(ids) and not np.any(weights[self.n:-1]):
            return 0.
        r=self.scenarios(day,ids)
        w=np.r_[weights[ids],weights[self.n:-1]]
        return weighted_cvar(-(r@w),self.context(day)[1])

    def quotes(self, day, codes):
        result = {}
        for code in codes:
            j = self.positions[code]
            if j>=self.n:
                value = self.etf[day,j-self.n]
            else:
                col = self.price_columns[j]
                value = self.price_map[day,col]
                if not np.isfinite(value) or value<=0:
                    past = self.price_map[:day+1,col]
                    valid = np.flatnonzero(np.isfinite(past)&(past>0))
                    if not len(valid):
                        raise ValueError(f'no past valuation {code}')
                    value = past[valid[-1]]
            result[code] = float(value)
        return result

    def flags(self, day, codes):
        buy, sell = {}, {}
        for c in codes:
            j = self.positions[c]
            if j>=self.n:
                buy[c] = sell[c] = bool(self.etf_tradable[day,j-self.n])
                continue
            close, high, low, volume, amount, change = [self.raw[k][day,j] for k in self.raw]
            valid = all(np.isfinite(x) and x>0 for x in (close,high,low,volume,amount))
            valid = valid and low*(1-1e-4)<=close<=high*(1+1e-4)
            one = np.isclose(low,high,rtol=1e-8,atol=1e-8)
            prior_raw = np.asarray(self.raw['close'][:day,j])
            valid_prior = np.flatnonzero(np.isfinite(prior_raw)&(prior_raw>0)) if not np.isfinite(change) else []
            direction = change if np.isfinite(change) else (close-prior_raw[valid_prior[-1]] if len(valid_prior) else np.nan)
            buy[c] = bool(valid and not(one and (direction>0 or not np.isfinite(direction))))
            sell[c] = bool(valid and not(one and (direction<0 or not np.isfinite(direction))))
        return buy, sell
