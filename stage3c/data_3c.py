"""Stage 3C source loaders: raw archive -> analysed table. Deterministic, outcome-blind, no fitting.

Conventions of the original stage-5 loaders (validation_m5/data.py): documented person, household or
case ids as groups, otherwise exact-predictor groups ('NA' for missing); unlabelled rows excluded;
rows whose target the source flags as imputed or allocated are excluded (E4); a table with more than
`row_cap` rows is reduced to the longest prefix of whole groups in SHA-256 order of
'<prefix>|<task>|<group>'. Numeric source codes for blank, unknown or not applicable are set to
missing; categorical codes are kept as categories, as in the original loaders.

`build(name, raw_dir)` needs pandas (and pyreadstat for the Afrobarometer SPSS file);
`load(name, table_dir)` needs pandas only.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config_3c.json').read_text(encoding='utf-8'))
PREFIX = CFG['selection_prefix']

FEATURES = {
    'stats19_sev': {
        'numeric': ['age_of_casualty', 'age_of_driver', 'engine_capacity_cc', 'age_of_vehicle', 'speed_limit',
                    'number_of_vehicles', 'number_of_casualties', 'hour'],
        'categorical': ['casualty_class', 'sex_of_casualty', 'casualty_type', 'casualty_imd_decile',
                        'pedestrian_location', 'pedestrian_movement', 'car_passenger', 'bus_or_coach_passenger',
                        'vehicle_type', 'vehicle_manoeuvre', 'first_point_of_impact', 'skidding_and_overturning',
                        'hit_object_off_carriageway', 'vehicle_leaving_carriageway', 'sex_of_driver',
                        'propulsion_code', 'road_type', 'light_conditions', 'weather_conditions',
                        'road_surface_conditions', 'urban_or_rural_area', 'junction_detail', 'first_road_class',
                        'day_of_week']},
    'acs_eng': {
        'numeric': ['AGEP', 'SCHL', 'WKHP', 'PINCP', 'POVPIP', 'YOEP'],
        'categorical': ['SEX', 'MAR', 'CIT', 'NATIVITY', 'WAOB', 'RAC1P', 'HISP', 'ESR', 'DIS', 'HICOV']},
    'meps_mh': {
        'numeric': ['AGE22X', 'POVLEV22', 'FAMINC22', 'OBTOTV22', 'ERTOT22', 'IPDIS22', 'RXTOT22'],
        'categorical': ['SEX', 'RACETHX', 'MARRY22X', 'HIDEG', 'REGION22', 'INSCOV22', 'EMPST53', 'HIBPDX',
                        'CHDDX', 'ANGIDX', 'MIDX', 'OHRTDX', 'STRKDX', 'EMPHDX', 'CHOLDX', 'CANCERDX',
                        'DIABDX_M18', 'ARTHDX', 'ASTHDX', 'ADHDADDX', 'WLKLIM31', 'ACTLIM31', 'COGLIM31',
                        'SOCLIM31']},
    'ces_econ': {
        'numeric': ['birthyr'],
        'categorical': ['gender4', 'race', 'hispanic', 'educ', 'marstat', 'employ', 'faminc_new', 'pid7', 'ideo5',
                        'newsint', 'religpew', 'pew_religimp', 'urbancity', 'region', 'union', 'ownhome',
                        'investor', 'child18', 'presvote20post']},
    'so_jobsat': {
        'numeric': ['YearsCode', 'YearsCodePro', 'WorkExp', 'ConvertedCompYearly'],
        'categorical': ['MainBranch', 'Age', 'RemoteWork', 'EdLevel', 'DevType', 'OrgSize', 'PurchaseInfluence',
                        'Country', 'ICorPM', 'Industry', 'AISelect', 'AISent', 'AIThreat', 'TimeSearching',
                        'TimeAnswering', 'SOVisitFreq', 'SOAccount', 'SOComm']},
    'afro_econ': {
        'numeric': ['Q1', 'Q7A', 'Q7B', 'Q7C', 'Q7D', 'Q7E'],
        'categorical': ['COUNTRY', 'URBRUR', 'Q101', 'Q96', 'Q94A', 'Q97', 'Q90A', 'Q90B', 'Q90C', 'Q90D', 'Q90E',
                        'Q90F', 'Q90G', 'Q93A', 'Q89A']},
    'nhamcs_triage': {
        'numeric': ['AGE', 'TEMPF', 'PULSE', 'RESPR', 'BPSYS', 'BPDIAS', 'POPCT', 'PAINSCALE', 'TOTCHRON', 'HOUR'],
        'categorical': ['VMONTH', 'VDAYR', 'RESIDNCE', 'SEX', 'RACERETH', 'ARREMS', 'PAYTYPER', 'SEEN72',
                        'EPISODE', 'INJURY', 'REGION', 'MSA']},
    'nsch_health': {
        'numeric': ['SC_AGE_YEARS', 'FPL_I1', 'FAMCOUNT'],
        'categorical': ['SC_SEX', 'SC_RACE_R', 'SC_HISPANIC_R', 'HIGRADE', 'FIPSST', 'CURRCOV', 'K4Q01',
                        'BIRTHWT', 'HOUSE_GEN', 'K2Q31A', 'K2Q32A', 'K2Q33A', 'K2Q35A', 'K2Q40A', 'K2Q42A',
                        'K10Q40_R', 'K8Q30', 'A1_PHYSHEALTH', 'A1_MENTHEALTH']},
    'recs_hardship': {
        'numeric': ['TOTROOMS', 'SQFTEST', 'NHSLDMEM', 'NUMCHILD', 'HHAGE', 'MONEYPY', 'EDUCATION',
                    'YEARMADERANGE', 'ATHOME', 'HDD65', 'CDD65', 'TOTALDOL'],
        'categorical': ['REGIONC', 'DIVISION', 'BA_climate', 'UATYP10', 'TYPEHUQ', 'KOWNRENT', 'HHSEX', 'EMPLOYHH',
                        'SDESCENT', 'HOUSEHOLDER_RACE', 'TELLWORK', 'FUELHEAT']},
}
# Excluded by E7 (identifiers, weights, the target, anything derived from it, items of the same battery)
FORBIDDEN = {
    'stats19_sev': ['collision_index', 'collision_ref_no', 'casualty_reference', 'vehicle_reference',
                    'casualty_severity', 'enhanced_casualty_severity', 'collision_severity',
                    'enhanced_collision_severity', 'casualty_adjusted_serious', 'casualty_adjusted_slight',
                    'collision_adjusted_serious', 'collision_adjusted_slight', 'casualty_injury_based',
                    'collision_injury_based', 'did_police_officer_attend_scene_of_collision'],
    'acs_eng': ['SERIALNO', 'SPORDER', 'PWGTP', 'ENG', 'FENGP', 'LANX', 'LANP', 'FLANXP', 'FLANP'],
    'meps_mh': ['DUID', 'DUPERSID', 'PERWT22F', 'FAMWT22F', 'VARSTR', 'VARPSU', 'MNHLTH31', 'MNHLTH42', 'MNHLTH53',
                'RTHLTH31', 'RTHLTH42', 'RTHLTH53', 'K6SUM42', 'PHQ242', 'ADGENH42'],
    'ces_econ': ['caseid', 'commonweight', 'commonpostweight', 'CC22_302', 'CC22_303', 'CC22_304'],
    'so_jobsat': ['ResponseId', 'JobSat'] + [f'JobSatPoints_{i}' for i in range(1, 12)],
    'afro_econ': ['RESPNO', 'withinwt', 'Q3', 'Q4A', 'Q4B', 'Q5A', 'Q5B', 'Q6'],
    'nhamcs_triage': ['HOSPCODE', 'PATCODE', 'PATWT', 'CSTRATM', 'CPSUM', 'IMMEDR', 'WAITTIME', 'LOV'],
    'nsch_health': ['HHID', 'FWC', 'STRATUM', 'K2Q01', 'K2Q01_D'],
    'recs_hardship': ['DOEID', 'NWEIGHT', 'SCALEB', 'ZSCALEB', 'SCALEE', 'SCALEG', 'ENERGYASST', 'PAYHELP',
                      'NOHEATBROKE', 'NOACBROKE', 'COLDMA', 'HOTMA'],
}
DICT = {
    'stats19_sev': {'raw': ['3', '2', '1'], 'direction': 'casualty_severity: 3 slight < 2 serious < 1 fatal'},
    'acs_eng': {'raw': ['1', '2', '3', '4'],
                'direction': 'ENG ability to speak English: 1 very well < 2 well < 3 not well < 4 not at all; '
                             'persons aged 5+ who speak another language at home; allocated values (FENGP=1) excluded'},
    'meps_mh': {'raw': ['1', '2', '3', '4', '5'],
                'direction': 'MNHLTH53 perceived mental health, round 5/3: 1 excellent < ... < 5 poor; negative codes excluded'},
    'ces_econ': {'raw': ['1', '2', '3', '4', '5'],
                 'direction': "CC22_302 nation's economy over the past year: 1 gotten much better < ... < 5 gotten "
                              'much worse; 6 not sure excluded'},
    'so_jobsat': {'raw': [str(i) for i in range(11)], 'direction': 'JobSat 0 (not at all satisfied) < ... < 10'},
    'afro_econ': {'raw': ['1', '2', '3', '4', '5'],
                  'direction': "Q4A country's present economic condition: 1 very bad < ... < 5 very good; 8/9/-1 excluded"},
    'nhamcs_triage': {'raw': ['1', '2', '3', '4', '5'],
                      'direction': 'IMMEDR: 1 immediate < 2 emergent < 3 urgent < 4 semi-urgent < 5 nonurgent; '
                                   '0, 7, -8, -9 excluded'},
    'nsch_health': {'raw': ['1', '2', '3', '4', '5'],
                    'direction': 'K2Q01 general health (or K2Q01_D condition of teeth): 1 excellent < ... < 5 poor'},
    'recs_hardship': {'raw': ['0', '3', '2', '1'],
                      'direction': 'SCALEB: 0 never < 3 one or two months < 2 some months < 1 almost every month; '
                                   'imputed values (ZSCALEB=1) excluded'},
}
GROUP = {'stats19_sev': 'collision_index', 'acs_eng': 'SERIALNO', 'meps_mh': 'DUID', 'ces_econ': 'caseid',
         'so_jobsat': 'ResponseId', 'afro_econ': 'RESPNO', 'nhamcs_triage': None, 'nsch_health': 'HHID',
         'recs_hardship': 'DOEID'}


def columns(name):
    base = name.split('_n')[0] if name.endswith('_n1000') else name
    return FEATURES[base]['numeric'] + FEATURES[base]['categorical']


def base_name(name):
    return name[:-len('_n1000')] if name.endswith('_n1000') else name


def hash_order(ids, name):
    ids = list(map(str, ids))
    if len(ids) != len(set(ids)):
        raise ValueError('Invalid group universe')
    return sorted(ids, key=lambda g: (hashlib.sha256((PREFIX + '|' + name + '|' + g).encode()).hexdigest(), g))


def cap_groups(groups, name, cap):
    counts = pd.Series(np.asarray(groups, dtype=str)).value_counts()
    keep, total = [], 0
    for g in hash_order(counts.index, name):
        n = int(counts[g])
        if total + n > cap:
            break
        keep.append(g)
        total += n
    return set(keep)


def exact_groups(x):
    keys = [tuple('NA' if pd.isna(v) else v for v in row) for row in x.itertuples(index=False, name=None)]
    mapping = {}
    return np.array(['g' + str(mapping.setdefault(key, len(mapping))) for key in keys])


def num(s, missing=()):
    v = pd.to_numeric(s, errors='coerce').astype(float)
    return v.where(~v.isin(list(missing)) & (v >= 0))


def cat(s):
    """Categorical codes as strings; integral floats lose their '.0'; NaN stays missing."""
    def f(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v).strip()
    return s.map(f)


def finish(name, frame, group, target, cap):
    feats = FEATURES[name]
    if set(columns(name)) & set(FORBIDDEN[name]):
        raise ValueError('Forbidden feature in allowlist')
    out = pd.DataFrame(index=frame.index)
    out['group'] = pd.Series(group, index=frame.index).astype(str)
    out['target'] = pd.Series(target, index=frame.index).astype(str)
    for c in feats['numeric']:
        out[c] = frame[c].astype(float)
    for c in feats['categorical']:
        out[c] = cat(frame[c])
    if not set(out['target']) <= set(DICT[name]['raw']):
        raise ValueError('Unknown label')
    n_before = len(out)
    if len(out) > cap:
        keep = cap_groups(out['group'], name, cap)
        out = out[out['group'].isin(keep)]
    out = out.reset_index(drop=True)
    return out, {'rows_labelled': int(n_before), 'rows_analysed': int(len(out))}


# ------------------------------------------------------------------ per-source builders
def build_stats19(raw, cap):
    d = raw / 'stats19'
    cas = pd.read_csv(d / 'casualty_2025.csv', low_memory=False)
    veh = pd.read_csv(d / 'vehicle_2025.csv', low_memory=False)
    col = pd.read_csv(d / 'collision_2025.csv', low_memory=False)
    vcols = ['collision_index', 'vehicle_reference', 'vehicle_type', 'vehicle_manoeuvre', 'first_point_of_impact',
             'skidding_and_overturning', 'hit_object_off_carriageway', 'vehicle_leaving_carriageway',
             'sex_of_driver', 'age_of_driver', 'engine_capacity_cc', 'age_of_vehicle', 'propulsion_code']
    ccols = ['collision_index', 'speed_limit', 'number_of_vehicles', 'number_of_casualties', 'time', 'road_type',
             'light_conditions', 'weather_conditions', 'road_surface_conditions', 'urban_or_rural_area',
             'junction_detail', 'first_road_class', 'day_of_week']
    if veh.duplicated(['collision_index', 'vehicle_reference']).any() or col.collision_index.duplicated().any():
        raise ValueError('Duplicate link keys')
    t = cas.merge(veh[vcols], on=['collision_index', 'vehicle_reference'], how='left', validate='many_to_one')
    t = t.merge(col[ccols], on='collision_index', how='left', validate='many_to_one')
    t = t[t.casualty_severity.isin([1, 2, 3])].copy()
    t['hour'] = pd.to_numeric(t['time'].astype(str).str.slice(0, 2), errors='coerce')
    for c in ('age_of_casualty', 'age_of_driver', 'engine_capacity_cc', 'age_of_vehicle', 'number_of_vehicles',
              'number_of_casualties', 'hour'):
        t[c] = num(t[c])
    t['speed_limit'] = num(t['speed_limit'], missing=(99,))
    for c in FEATURES['stats19_sev']['categorical']:
        t[c] = t[c].where(pd.to_numeric(t[c], errors='coerce') != -1)
    return finish('stats19_sev', t, t.collision_index.astype(str), t.casualty_severity.astype(int), cap)


def build_acs(raw, cap):
    use = ['SERIALNO', 'ENG', 'FENGP'] + columns('acs_eng')
    with zipfile.ZipFile(raw / 'acs' / 'csv_pca.zip') as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        t = pd.read_csv(z.open(name), usecols=use, dtype={'SERIALNO': str}, low_memory=False)
    t = t[t.ENG.isin([1, 2, 3, 4]) & (t.FENGP != 1)].copy()
    for c in FEATURES['acs_eng']['numeric']:
        t[c] = pd.to_numeric(t[c], errors='coerce').astype(float)
    return finish('acs_eng', t, t.SERIALNO, t.ENG.astype(int), cap)


def build_meps(raw, cap):
    use = ['DUID', 'MNHLTH53'] + columns('meps_mh')
    with zipfile.ZipFile(raw / 'meps' / 'h243dta.zip') as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.dta'))
        t = pd.read_stata(io.BytesIO(z.read(name)), columns=use, convert_categoricals=False)
    t = t[t.MNHLTH53.isin([1, 2, 3, 4, 5])].copy()
    for c in FEATURES['meps_mh']['numeric']:
        t[c] = num(t[c])
    return finish('meps_mh', t, t.DUID.astype(int).astype(str), t.MNHLTH53.astype(int), cap)


def build_ces(raw, cap):
    use = ['caseid', 'CC22_302'] + columns('ces_econ')
    t = pd.read_csv(raw / 'ces' / 'CCES22_Common_OUTPUT_vv_topost.csv', usecols=use, low_memory=False)
    t = t[pd.to_numeric(t.CC22_302, errors='coerce').isin([1, 2, 3, 4, 5])].copy()
    if t.caseid.duplicated().any():
        raise ValueError('Duplicate caseid')
    t['birthyr'] = num(t['birthyr'])
    return finish('ces_econ', t, t.caseid.astype(str), pd.to_numeric(t.CC22_302).astype(int), cap)


def _years(s):
    return pd.to_numeric(s.replace({'Less than 1 year': '0.5', 'More than 50 years': '51'}), errors='coerce')


def build_so(raw, cap):
    use = ['ResponseId', 'JobSat'] + columns('so_jobsat')
    t = pd.read_csv(raw / 'so' / 'results.csv', usecols=use, low_memory=False)
    js = pd.to_numeric(t.JobSat, errors='coerce')
    t = t[js.isin(list(range(11)))].copy()
    if t.ResponseId.duplicated().any():
        raise ValueError('Duplicate ResponseId')
    t['YearsCode'], t['YearsCodePro'] = _years(t.YearsCode), _years(t.YearsCodePro)
    for c in ('WorkExp', 'ConvertedCompYearly'):
        t[c] = num(t[c])
    return finish('so_jobsat', t, t.ResponseId.astype(str), pd.to_numeric(t.JobSat).astype(int), cap)


def build_afro(raw, cap):
    import pyreadstat
    use = ['RESPNO', 'Q4A'] + columns('afro_econ')
    with zipfile.ZipFile(raw / 'afro' / 'AB_R10.Merge-Dataset_25Feb26.38ctry.release.sav.zip') as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.sav'))
        tmp = raw / 'afro' / '_extracted.sav'
        if not tmp.exists():
            tmp.write_bytes(z.read(name))
    t, _ = pyreadstat.read_sav(str(tmp), usecols=use, apply_value_formats=False)
    t = t[t.Q4A.isin([1, 2, 3, 4, 5])].copy()
    if t.RESPNO.duplicated().any():
        raise ValueError('Duplicate RESPNO')
    t['Q1'] = num(t['Q1'], missing=(998, 999))
    for c in ('Q7A', 'Q7B', 'Q7C', 'Q7D', 'Q7E'):
        t[c] = num(t[c], missing=(8, 9))
    return finish('afro_econ', t, t.RESPNO.astype(str), t.Q4A.astype(int), cap)


NHAMCS_SPECS = {'VMONTH': (1, 2), 'VDAYR': (3, 3), 'ARRTIME': (4, 7), 'AGE': (16, 18), 'RESIDNCE': (23, 24),
                'SEX': (25, 25), 'RACERETH': (32, 32), 'ARREMS': (33, 34), 'PAYTYPER': (46, 47), 'TEMPF': (48, 51),
                'PULSE': (52, 54), 'RESPR': (55, 57), 'BPSYS': (58, 60), 'BPDIAS': (61, 63), 'POPCT': (64, 66),
                'IMMEDR': (67, 68), 'PAINSCALE': (69, 70), 'SEEN72': (71, 72), 'EPISODE': (98, 99),
                'INJURY': (100, 101), 'TOTCHRON': (175, 176), 'REGION': (628, 628), 'MSA': (629, 629)}


def build_nhamcs(raw, cap):
    with zipfile.ZipFile(raw / 'nhamcs' / 'ed2022.zip') as z:
        name = next(n for n in z.namelist() if not n.endswith('/'))
        buf = z.read(name)
    specs = [(a - 1, b) for a, b in NHAMCS_SPECS.values()]
    t = pd.read_fwf(io.BytesIO(buf), colspecs=specs, names=list(NHAMCS_SPECS), header=None, dtype=str)
    t['IMMEDR'] = pd.to_numeric(t.IMMEDR, errors='coerce')
    t = t[t.IMMEDR.isin([1, 2, 3, 4, 5])].copy()
    arr = num(t.ARRTIME)
    t['HOUR'] = np.floor(arr / 100)
    t['TEMPF'] = num(t.TEMPF) / 10
    for c in ('PULSE', 'RESPR', 'BPSYS', 'BPDIAS', 'POPCT'):
        t[c] = num(t[c], missing=(998,))
    for c in ('AGE', 'PAINSCALE', 'TOTCHRON'):
        t[c] = num(t[c])
    g = exact_groups(t[columns('nhamcs_triage')].assign(**{c: cat(t[c]) for c in FEATURES['nhamcs_triage']['categorical']}))
    return finish('nhamcs_triage', t, g, t.IMMEDR.astype(int), cap)


def build_nsch(raw, cap, target):
    use = ['HHID', target] + columns('nsch_health')
    with zipfile.ZipFile(raw / 'nsch' / 'nsch_2023e_topical_Stata.zip') as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.dta'))
        t = pd.read_stata(io.BytesIO(z.read(name)), columns=[c.lower() for c in use], convert_categoricals=False)
    t.columns = [c.upper() for c in t.columns]          # the 2023 Stata file uses lower-case names
    t = t[t[target].isin([1, 2, 3, 4, 5])].copy()
    if t.HHID.duplicated().any():
        raise ValueError('Duplicate HHID')
    for c in FEATURES['nsch_health']['numeric']:
        t[c] = num(t[c])
    out, info = finish('nsch_health', t, t.HHID.astype(int).astype(str), t[target].astype(int), cap)
    info['target_variable'] = target
    return out, info


def build_recs(raw, cap):
    use = ['DOEID', 'SCALEB', 'ZSCALEB'] + columns('recs_hardship')
    t = pd.read_csv(raw / 'recs' / 'recs2020_public_v7.csv', usecols=use, low_memory=False)
    t = t[t.SCALEB.isin([0, 1, 2, 3]) & (t.ZSCALEB == 0)].copy()
    for c in FEATURES['recs_hardship']['numeric']:
        t[c] = pd.to_numeric(t[c], errors='coerce').astype(float)
    t['TOTALDOL'] = pd.to_numeric(t['TOTALDOL'], errors='coerce').astype(float)     # may be negative (model estimate)
    return finish('recs_hardship', t, t.DOEID.astype(str), t.SCALEB.astype(int), cap)


def endpoint_groups(frame, name):
    raw = DICT[name]['raw']
    return [int(frame.loc[frame.target == raw[0], 'group'].nunique()),
            int(frame.loc[frame.target == raw[-1], 'group'].nunique())]


def build(name, raw):
    """Analysed table and preparation record for one task. NSCH: the first target whose endpoint groups
    after the cap reach the minimum is used (label-marginal rule, no fitting)."""
    cap = CFG['row_cap']
    builders = {'stats19_sev': build_stats19, 'acs_eng': build_acs, 'meps_mh': build_meps, 'ces_econ': build_ces,
                'so_jobsat': build_so, 'afro_econ': build_afro, 'nhamcs_triage': build_nhamcs,
                'recs_hardship': build_recs}
    if name == 'nsch_health':
        tried = {}
        for target in ('K2Q01', 'K2Q01_D'):
            out, info = build_nsch(raw, cap, target)
            eg = endpoint_groups(out, name)
            tried[target] = eg
            if min(eg) >= CFG['minimum_endpoint_groups']:
                info['targets_tried'] = tried
                return out, info
        info['targets_tried'] = tried
        return out, info
    return builders[name](raw, cap)


def reduce(frame, name, cap):
    keep = cap_groups(frame['group'], name, cap)
    return frame[frame['group'].isin(keep)].reset_index(drop=True)


def load(name, table_dir):
    """Numeric -> float, categorical -> object with NaN missing; labels -> ranks 0..K-1."""
    base = base_name(name)
    catc = FEATURES[base]['categorical']
    f = pd.read_csv(Path(table_dir) / f'{name}.csv', dtype={'group': str, 'target': str, **{c: str for c in catc}},
                    keep_default_na=False, na_values=[''])
    x = pd.DataFrame(index=f.index)
    for c in FEATURES[base]['numeric']:
        x[c] = pd.to_numeric(f[c]).astype(float)
    for c in catc:
        x[c] = f[c].astype(object).where(f[c].notna(), np.nan)
    if list(x) != columns(base):
        raise ValueError('Feature order changed')
    y = f['target'].map({v: i for i, v in enumerate(DICT[base]['raw'])})
    if y.isna().any():
        raise ValueError('Unknown label')
    return x, y.to_numpy(dtype=int), f['group'].to_numpy(dtype=str)
