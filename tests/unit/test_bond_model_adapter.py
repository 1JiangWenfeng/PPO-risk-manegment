import pytest
from cvar_portfolio.multiasset_ppo.bond_model_adapter import input_columns

class Model:
    def __init__(self,names):self.names=names
    def feature_name(self):return self.names
    def num_feature(self):return len(self.names)

def test_schema_supports_numeric_only_without_automatically_adding_masks():
    p={'__meta__':{'feature_names':['a','b']}}
    assert input_columns(Model(['a','b']),p)==(('a','b'),('a','b'))
    assert input_columns(Model(['a','b','missing_a','missing_b']),p)[1]==('a','b','missing_a','missing_b')

def test_schema_rejects_reordered_unknown_or_label_inputs():
    p={'__meta__':{'feature_names':['a','b']}}
    for cols in (['b','a'],['a','b','x'],['a']):
        with pytest.raises(ValueError):input_columns(Model(cols),p)
    with pytest.raises(ValueError):input_columns(Model(['return_5d']),{'__meta__':{'feature_names':['return_5d']}})
