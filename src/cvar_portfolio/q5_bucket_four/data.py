"""沿用实验二来源、时点及执行数据；追加原缓冲排名。"""
import numpy as np
from cvar_portfolio.q5_hmm_four.data import Inputs as PriorInputs, bind as prior_bind, reference_module
from cvar_portfolio.q5_four_bucket.data import REPO, read, require
from cvar_portfolio.etf.artifacts import sha256

CONFIG=REPO/'configs/q5-bucket-four.json'

def bind():
    sources=prior_bind()
    folder=REPO/'docs/experiment-results'
    for name in ('q5-hmm-four-experiment2-v2.json','q5-5bp-511010-reference-v1.json'):
        path=folder/name;sources[str(path)]=sha256(path)
    return sources

class Inputs(PriorInputs):
    def __init__(self,cfg):
        super().__init__(cfg)
        rows=np.load(self.root/'alpha/frozen_alpha/rows.npy',mmap_mode='r')
        scores=np.load(self.root/'alpha/frozen_alpha/raw_score.npy',mmap_mode='r')[np.searchsorted(rows,self.potential)]
        self.ranks,q=self.original.q5_panel(scores,self.potential,span=15,buffer=2.25)
        np.testing.assert_array_equal(q,self.q)
        require('single_cap' in self.state_index,'original HMM single-stock cap')
