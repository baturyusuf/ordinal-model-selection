"""Check the files of this repository against the SHA-256 records of the sealed protocols.

Records: stage3/FREEZE_3AB.json, stage3c/FREEZE_3C.json, novelty/FIXEDCAL_FREEZE.json and novelty/DCS_FREEZE.json. A path in a
record is relative to this repository (prefix "repo:" or no prefix), to research/ordinal_selection_y1 of
the original study (prefix "y1:") or to its validation_m5 folder (prefix "m5:"). Files under local/ are
data tables, splits and stored predictions; they are not distributed here and are counted as absent
unless they have been regenerated in place. A text file that was hashed with Windows line endings (CRLF) and is
checked out with LF is reported as matching after the conversion.

Usage: python tools/verify_freeze.py [--y1 DIR] [--m5 DIR]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crlf_digest(path):
    data = path.read_bytes()
    if b'\0' in data:
        return None
    return hashlib.sha256(data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest()


def records():
    rec = json.loads((ROOT / 'stage3/FREEZE_3AB.json').read_text(encoding='utf-8-sig'))
    yield 'stage3/FREEZE_3AB.json', {rec['file']: rec['sha256']}
    for name in ('stage3c/FREEZE_3C.json', 'novelty/FIXEDCAL_FREEZE.json', 'novelty/DCS_FREEZE.json'):
        yield name, json.loads((ROOT / name).read_text(encoding='utf-8-sig'))['files']


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--y1', help='research/ordinal_selection_y1 of the original study')
    ap.add_argument('--m5', help='research/ordinal_selection_y1/validation_m5 of the original study')
    args = ap.parse_args()
    bases = {'repo': ROOT,
             'y1': Path(args.y1) if args.y1 else None,
             'm5': Path(args.m5) if args.m5 else None}
    mismatches = 0
    for name, files in records():
        n = {'match': 0, 'match (CRLF)': 0, 'mismatch': 0, 'absent (local data)': 0, 'absent': 0, 'not checked': 0}
        for key, digest in files.items():
            prefix, rel = key.split(':', 1) if ':' in key else ('repo', key)
            base = bases[prefix]
            if base is None:
                n['not checked'] += 1
                continue
            path = base / rel
            if not path.is_file():
                if rel.startswith('local/'):
                    n['absent (local data)'] += 1
                else:
                    n['absent'] += 1
                    print(f'  absent: {key}')
                continue
            if sha256(path) == digest:
                n['match'] += 1
            elif crlf_digest(path) == digest:
                n['match (CRLF)'] += 1
            else:
                n['mismatch'] += 1
                print(f'  MISMATCH: {key}')
        mismatches += n['mismatch']
        print(name + ': ' + ', '.join(f'{v} {k}' for k, v in n.items() if v))
    return 1 if mismatches else 0


if __name__ == '__main__':
    sys.exit(main())
