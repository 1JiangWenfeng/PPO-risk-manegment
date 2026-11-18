import csv
import hashlib
from datetime import date
import pytest
from cvar_portfolio.etf.contracts import InvalidData
from cvar_portfolio.etf.data import read_quotes, SOURCE_COLUMNS


def source_files(tmp_path, *, duplicate=False, header=None, name='ETF'):
    source=tmp_path/'raw'; source.mkdir()
    path=source/'20200102_quotes.csv'
    row=['20200102','510300.SH',name,'1','1.2','.9','1.1','1','.1','10','0','0','2']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(header or SOURCE_COLUMNS); w.writerow(row)
        if duplicate: w.writerow(row)
    raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','bytes','sha256','rows','encoding']); w.writeheader()
        w.writerow(dict(path=path.name,bytes=len(raw),sha256=digest,rows=2 if duplicate else 1,encoding='utf-8-sig'))
    return source,path,manifest,digest


def test_read_only_hash_gaps_and_zero_amount(tmp_path):
    source,path,manifest,digest=source_files(tmp_path)
    # Unselected future file is never opened (invalid encoding/content intentionally).
    (source/'20261001_quotes.csv').write_bytes(b'bad')
    frame=read_quotes(source,manifest,date(2020,1,1),date(2020,1,4))
    assert frame.height==1 and frame['trade_date'].to_list()==[date(2020,1,2)]
    assert frame['source_sha256'][0]==digest
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    assert frame['amount_cny'][0]==0 and 'tradable' not in frame.columns
    assert frame['source_row'][0]==2


@pytest.mark.parametrize('duplicate,header',[(True,None),(False,tuple(reversed(SOURCE_COLUMNS)))])
def test_duplicate_or_header_rejected(tmp_path,duplicate,header):
    source,_,manifest,_=source_files(tmp_path,duplicate=duplicate,header=header)
    with pytest.raises(InvalidData): read_quotes(source,manifest,date(2020,1,2),date(2020,1,2))


def test_sha_changed_and_traversal_rejected(tmp_path):
    source,path,manifest,_=source_files(tmp_path)
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(InvalidData,match='manifest'): read_quotes(source,manifest,date(2020,1,2),date(2020,1,2))
    manifest.write_text('path,bytes,sha256,rows,encoding\n..\\outside.csv,0,none,0,utf-8\n',encoding='utf-8')
    with pytest.raises(InvalidData,match='escapes'): read_quotes(source,manifest,date(2020,1,2),date(2020,1,2))


def test_post_protocol_date_rejected(tmp_path):
    source,_,manifest,_=source_files(tmp_path)
    with pytest.raises(InvalidData,match='isolated'): read_quotes(source,manifest,date(2026,10,1),date(2026,10,2))


def test_missing_display_name_keeps_row_and_source_hash(tmp_path):
    source,path,manifest,digest=source_files(tmp_path,name='')
    frame=read_quotes(source,manifest,date(2020,1,2),date(2020,1,2))
    assert frame.height == 1
    assert frame['name_snapshot'][0] == ''
    assert frame['ts_code'][0] == '510300.SH'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert 'classification' not in frame.columns
