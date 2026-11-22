"""Versioned, lossless certificates: one JSON tree and one uncompressed byte file.

No pickle, compression, rounding, or producer risk calculations are involved.
The decoder restores the logical diagnostics consumed by the independent audit.
Legacy inline JSON certificates remain readable. File digests bind the journal,
the metadata, and every array; the outer run manifest covers both files as well.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .audit_inputs import contained, require, sha

FORMAT = 'q5-numeric-certificate-v1'
_TAGS = {'$q5array', '$q5dict', '$q5paths'}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _metadata(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate certificate JSON key')
            result[key] = value
        return result
    def constant(value):
        require(False, 'nonfinite certificate JSON token: '+value)
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=constant)


def logical_digest(value):
    """Original strict-JSON SHA; typed byte signatures extend it for NumPy/NaN."""
    def signature(item):
        if isinstance(item, dict):
            return {k: signature(v) for k, v in item.items()}
        if isinstance(item, list):
            return [signature(v) for v in item]
        if isinstance(item, (np.ndarray, np.generic)):
            array = np.asarray(item)
            order = 'F' if array.flags.f_contiguous and not array.flags.c_contiguous else 'C'
            return {'$typed_numeric': [array.dtype.str, list(array.shape), order,
                    array.tobytes(order=order).hex(), isinstance(item, np.generic)]}
        if isinstance(item, float) and not math.isfinite(item):
            return {'$nonfinite_float64': np.asarray(item, dtype='<f8').tobytes().hex()}
        return item
    return _digest(json.dumps(signature(value), sort_keys=True, ensure_ascii=False,
                              separators=(',', ':'), allow_nan=False).encode('utf-8'))


def _dtype(text):
    require(isinstance(text, str), 'certificate dtype string')
    dtype = np.dtype(text)
    require(dtype.str == text and dtype.kind in 'biuf' and dtype.itemsize <= 8
            and not dtype.hasobject and dtype.fields is None, 'certificate numeric dtype')
    return dtype


def _numeric_list(value):
    """Only rectangular, identically typed Python leaves are coalesced."""
    leaves = []

    def shape(node):
        if not isinstance(node, list):
            leaves.append(node)
            return ()
        if not node:
            return (0,)
        shapes = [shape(x) for x in node]
        if any(s != shapes[0] for s in shapes):
            raise ValueError
        return (len(node),) + shapes[0]

    try:
        dims = shape(value)
        kinds = {type(x) for x in leaves if x is not None}
        if len(leaves) < 8 or len(kinds) != 1:
            return None
        kind = kinds.pop()
        if kind not in (bool, int, float):
            return None
        if kind is int and any(x is not None and not -(2**63) <= x < 2**63 for x in leaves):
            return None
        dtype = {bool: '?', int: '<i8', float: '<f8'}[kind]
        array = np.array([0 if x is None else x for x in leaves], dtype=dtype).reshape(dims)
        mask = np.array([x is None for x in leaves], dtype=bool).reshape(dims)
        return array, mask if mask.any() else None
    except (ValueError, TypeError, OverflowError):
        return None


def write_certificate(path, diagnostics):
    """Exclusive creation; return digest for a reference-only solver journal."""
    path = Path(path)
    binary = path.with_suffix('.bin')
    chunks, descriptors, offset = [], [], 0

    def store(array, logical, mask=None):
        nonlocal offset
        dtype = _dtype(array.dtype.str)
        order = 'F' if array.flags.f_contiguous and not array.flags.c_contiguous else 'C'
        raw = array.tobytes(order=order)
        item = dict(dtype=dtype.str, shape=list(array.shape), order=order,
                    offset=offset, nbytes=len(raw), sha256=_digest(raw), logical=logical)
        chunks.append(raw)
        offset += len(raw)
        index = len(descriptors)
        descriptors.append(item)
        if mask is not None:
            item['null_mask'] = store(mask, 'mask')['$q5array']
        return {'$q5array': index}

    def paths(values):
        if not values or not all(isinstance(x, str) and
                re.fullmatch(r'solve(?:\.[a-z_]+|\[\d+\])*', x) for x in values):
            return None
        patterns, rows = [], []
        for value in values:
            pattern = re.sub(r'\[\d+\]', '[]', value)
            if pattern not in patterns:
                patterns.append(pattern)
            indices = [int(x) for x in re.findall(r'\[(\d+)\]', value)]
            rows.append([patterns.index(pattern), *indices])
        width = max(map(len, rows))
        if width > 17 or any(x >= 2**63 for row in rows for x in row):
            return None
        packed = np.array([r + [0]*(width-len(r)) for r in rows], dtype='<i8')
        return {'$q5paths': dict(patterns=patterns, values=store(packed, 'ndarray'))}

    def encode(value, key=None):
        if isinstance(value, dict):
            require(all(isinstance(k, str) for k in value), 'certificate dictionary keys')
            result = {k: encode(v, k) for k, v in value.items()}
            return {'$q5dict': result} if _TAGS.intersection(value) else result
        if isinstance(value, np.ndarray):
            return store(value, 'ndarray')
        if isinstance(value, np.generic):
            return store(np.asarray(value), 'scalar')
        if isinstance(value, float) and not math.isfinite(value):
            return store(np.asarray(value, dtype='<f8'), 'python_float')
        if isinstance(value, list):
            packed = paths(value) if key == 'nonfinite_fields' else None
            if packed is not None:
                return packed
            numeric = _numeric_list(value)
            if numeric is not None:
                return store(numeric[0], 'list', numeric[1])
            return [encode(v) for v in value]
        return value

    payload = encode(diagnostics)
    blob = b''.join(chunks)
    envelope = dict(certificate_format=FORMAT, logical_sha256=logical_digest(diagnostics),
                    payload=payload, arrays=descriptors,
                    binary=dict(path=binary.name, nbytes=len(blob), sha256=_digest(blob)))
    text = json.dumps(envelope, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)
    # A partially written certificate is retained on IO failure and cannot pass
    # a seal/audit; an existing certificate is never silently overwritten.
    with binary.open('xb') as stream:
        stream.write(blob)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text + '\n')
    return sha(path)


class CertificateReader:
    """Read each bound certificate once and reject orphan/aliased payloads."""
    def __init__(self, account):
        self.account = Path(account)
        self.binary_files = set()
        self.digests = {}

    def read(self, ref, journal):
        path = contained(self.account, ref)
        require(path not in self.digests, 'duplicate certificate reference')
        self.digests[path] = sha(path)
        record = _metadata(path)
        require(journal.get('certificate_ref') == ref, 'solver certificate reference binding')
        if 'certificate_format' not in record:
            require(journal.get('schema_version') == 1 and journal.get('diagnostics') == record,
                    'legacy solver journal binding')
            return record
        require(record.get('certificate_format') == FORMAT and
                set(record) == {'certificate_format', 'logical_sha256', 'payload', 'arrays', 'binary'},
                'certificate envelope version/fields')
        require(journal.get('schema_version') == 2 and 'diagnostics' not in journal and
                journal.get('certificate_sha256') == self.digests[path], 'solver certificate digest binding')
        return self._decode(path, record)

    def _decode(self, path, record):
        info = record['binary']
        require(isinstance(info, dict) and set(info) == {'path', 'nbytes', 'sha256'},
                'certificate binary declaration')
        require(info['path'] == path.with_suffix('.bin').name, 'certificate binary ownership')
        binary = contained(path.parent, info['path'])
        require(binary not in self.binary_files, 'duplicate certificate binary reference')
        self.binary_files.add(binary)
        require(type(info['nbytes']) is int and info['nbytes'] >= 0 and
                binary.stat().st_size == info['nbytes'] and sha(binary) == info['sha256'],
                'certificate binary size/digest')
        self.digests[binary] = info['sha256']
        descriptors = record['arrays']
        require(isinstance(descriptors, list), 'certificate array inventory')
        cursor = 0
        for item in descriptors:
            require(isinstance(item, dict) and set(item) in (
                {'dtype','shape','order','offset','nbytes','sha256','logical'},
                {'dtype','shape','order','offset','nbytes','sha256','logical','null_mask'}),
                'certificate array declaration')
            dtype = _dtype(item['dtype'])
            dims = item['shape']
            require(isinstance(dims, list) and len(dims) <= 16 and all(
                type(x) is int and 0 <= x <= 2**31 for x in dims), 'certificate array shape')
            size = math.prod(dims)*dtype.itemsize
            require(type(item['offset']) is int and item['offset'] == cursor and
                    type(item['nbytes']) is int and size == item['nbytes'] and
                    size <= info['nbytes']-cursor and item['order'] in ('C','F') and
                    item['logical'] in ('list','ndarray','scalar','python_float','mask'),
                    'certificate array byte bounds/layout')
            if item['logical'] == 'list':
                # tolist creates a container at every non-leaf prefix, even
                # when a later zero dimension makes the binary payload empty.
                # Bound that work before frombuffer/reshape/astype/tolist. All
                # positive shapes satisfy this bound; zero-element lists get
                # at most rank+1 containers rather than an unbounded prefix.
                prefix, containers = 1, 1
                for dim in dims[:-1]:
                    prefix *= dim
                    containers += prefix
                require(containers <= (math.prod(dims)+1)*(len(dims)+1),
                        'certificate list container bound')
            cursor += size
        require(cursor == info['nbytes'], 'certificate binary coverage')
        used = set()
        with binary.open('rb') as stream:
            def array(index, mask=False):
                require(type(index) is int and 0 <= index < len(descriptors) and index not in used,
                        'certificate array index/duplicate')
                used.add(index)
                item = descriptors[index]
                require((item['logical'] == 'mask') == mask, 'certificate mask reference')
                stream.seek(item['offset'])
                raw = stream.read(item['nbytes'])
                require(_digest(raw) == item['sha256'], 'certificate array digest')
                value = np.frombuffer(raw, dtype=_dtype(item['dtype'])).reshape(item['shape'], order=item['order'])
                if 'null_mask' in item:
                    require(item['logical'] == 'list', 'certificate nullable logical type')
                    null = array(item['null_mask'], True)
                    require(null.dtype.kind == 'b' and null.shape == value.shape, 'certificate null mask shape/type')
                    value = value.astype(object)
                    value[null] = None
                if mask:
                    require('null_mask' not in item, 'nested certificate null mask')
                if item['logical'] == 'list':
                    return value.tolist()
                if item['logical'] in ('scalar', 'python_float'):
                    require(value.shape == (), 'certificate scalar shape')
                    return float(value) if item['logical'] == 'python_float' else value[()]
                return value

            def decode(value):
                if isinstance(value, list):
                    return [decode(v) for v in value]
                if not isinstance(value, dict):
                    return value
                if '$q5dict' in value:
                    require(set(value) == {'$q5dict'} and isinstance(value['$q5dict'], dict), 'escaped certificate dictionary')
                    return {k: decode(v) for k, v in value['$q5dict'].items()}
                if '$q5array' in value:
                    require(set(value) == {'$q5array'}, 'certificate array reference fields')
                    return array(value['$q5array'])
                if '$q5paths' in value:
                    require(set(value) == {'$q5paths'}, 'certificate path reference fields')
                    spec = value['$q5paths']
                    require(set(spec) == {'patterns','values'}, 'certificate path declaration')
                    patterns, rows = spec['patterns'], decode(spec['values'])
                    require(isinstance(patterns, list) and len(patterns) == len(set(patterns)) and all(
                        isinstance(p, str) and re.fullmatch(r'solve(?:\.[a-z_]+|\[\])*', p) for p in patterns),
                        'certificate path patterns')
                    require(isinstance(rows, np.ndarray) and rows.dtype == np.dtype('<i8') and
                            rows.ndim == 2 and 1 <= rows.shape[1] <= 17 and (rows >= 0).all(),
                            'certificate path index layout')
                    result = []
                    for row in rows:
                        require(row[0] < len(patterns), 'certificate path pattern index')
                        pattern = patterns[row[0]]
                        count = pattern.count('[]')
                        require(count < len(row) and not row[1+count:].any(), 'certificate path padding')
                        indices = iter(row[1:1+count])
                        result.append(re.sub(r'\[\]', lambda _: '['+str(next(indices))+']', pattern))
                    return result
                return {k: decode(v) for k, v in value.items()}

            result = decode(record['payload'])
        require(used == set(range(len(descriptors))), 'unreferenced certificate arrays')
        require(isinstance(result, dict), 'certificate logical dictionary')
        require(logical_digest(result) == record['logical_sha256'], 'certificate logical digest')
        return result

    def verify_coverage(self):
        entries = list((self.account/'certificates').iterdir())
        require(all(p.is_file() for p in entries), 'certificate evidence requires flat files')
        actual = {p.resolve() for p in entries}
        require(len(actual) == len(entries) and actual == set(self.digests),
                'orphan/missing certificate evidence')
        for path, digest in self.digests.items():
            require(sha(path) == digest, 'certificate changed during audit')
