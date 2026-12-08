"""Download the Stage 3C source files and record their sizes and SHA-256 hashes.

Usage: python fetch_3c.py <raw dir> <manifest.json> docs|data [source ...]

Files go to <raw dir>/<source>/. Existing files are not downloaded again. The manifest records
URL, size, SHA-256 and retrieval time of every file and is updated in place. Raw files are never
committed; only the manifest is.
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

UA = 'Mozilla/5.0 (research data download; ordinal-selection study)'
SO = 'https://media.githubusercontent.com/media/StackExchange/Survey/ff9aef06f3eb182b4b3767a8ad4da1a5bd63abb0/packages/archive/2024/'
DV = 'https://dataverse.harvard.edu/api/access/datafile/'

FILES = {
    'stats19': {
        'docs': [('data_guide_2025.xlsx', 'https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/'
                  'dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx')],
        'data': [(f'{t}_2025.csv', f'https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-{t}-2025.csv')
                 for t in ('collision', 'vehicle', 'casualty')]},
    'acs': {
        'docs': [('PUMS_Data_Dictionary_2023.txt',
                  'https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2023.txt')],
        'data': [('csv_pca.zip', 'https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pca.zip')]},
    'meps': {
        'docs': [('h243doc.shtml', 'https://meps.ahrq.gov/data_stats/download_data/pufs/h243/h243doc.shtml')],
        'data': [('h243dta.zip', 'https://meps.ahrq.gov/mepsweb/data_files/pufs/h243/h243dta.zip')]},
    'ces': {
        'docs': [('CES_Guide_2022.pdf', DV + '7359254'), ('ces22_common_pre_qx.pdf', DV + '6987030'),
                 ('ces22_common_post_qx.pdf', DV + '6987031')],
        'data': [('CCES22_Common_OUTPUT_vv_topost.csv', DV + '10140882')]},
    'so': {
        'docs': [('schema.csv', SO + 'schema.csv'), ('survey.pdf', SO + 'survey.pdf')],
        'data': [('results.csv', SO + 'results.csv')]},
    'afro': {
        'docs': [('Merge_Round_10_Codebook_09.09.26.pdf',
                  'https://www.afrobarometer.org/wp-content/uploads/2026/10/Merge_Round_10_Codebook_09.09.26.pdf')],
        'data': [('AB_R10.Merge-Dataset_25Feb26.38ctry.release.sav.zip',
                  'https://www.afrobarometer.org/wp-content/uploads/2026/10/AB_R10.Merge-Dataset_25Feb26.38ctry.release.sav.zip')]},
    'nhamcs': {
        'docs': [('doc22-ed-508.pdf', 'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf'),
                 ('readme2022.txt', 'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/readme2022.txt')],
        'data': [('ed2022.zip', 'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/ed2022.zip')]},
    'nsch': {
        'docs': [('2023-NSCH-Topical-Variable-List.pdf',
                  'https://www2.census.gov/programs-surveys/nsch/technical-documentation/codebook/2023-NSCH-Topical-Variable-List.pdf')],
        'data': [('nsch_2023e_topical_Stata.zip', 'https://www2.census.gov/programs-surveys/nsch/datasets/2023/nsch_2023e_topical_Stata.zip')]},
    'recs': {
        'docs': [('RECS_2020_Codebook_v7.xlsx',
                  'https://www.eia.gov/consumption/residential/data/2020/xls/RECS%202020%20Codebook%20for%20Public%20File%20-%20v7.xlsx')],
        'data': [('recs2020_public_v7.csv', 'https://www.eia.gov/consumption/residential/data/2020/csv/recs2020_public_v7.csv')]},
    'yrbs': {
        'docs': [('2023_National_YRBS_Data_Users_Guide508.pdf',
                  'https://www.cdc.gov/yrbs/media/pdf/2023/2023_National_YRBS_Data_Users_Guide508.pdf')],
        'data': [('XXH2023_YRBS_Data.zip', 'https://www.cdc.gov/yrbs/files/2023/XXH2023_YRBS_Data.zip')]},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest):
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    tmp = dest.with_suffix(dest.suffix + '.part')
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    tmp.replace(dest)


def main():
    raw, manifest, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    sources = sys.argv[4:] or list(FILES)
    rec = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
    for s in sources:
        for name, url in FILES[s][kind]:
            dest = raw / s / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            key = f'{s}/{name}'
            status = 'present'
            if not dest.exists():
                try:
                    fetch(url, dest)
                    status = 'downloaded'
                except Exception as e:                      # recorded, not hidden
                    rec[key] = {'url': url, 'kind': kind, 'error': f'{type(e).__name__}: {e}',
                                'attempted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                    print(key, 'FAILED', rec[key]['error'])
                    continue
            if status == 'downloaded' or key not in rec or 'sha256' not in rec[key]:
                rec[key] = {'url': url, 'kind': kind, 'bytes': dest.stat().st_size, 'sha256': sha256(dest),
                            'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            print(key, status, rec[key]['bytes'])
    manifest.write_text(json.dumps(dict(sorted(rec.items())), indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
