"""Prepare leakage-free spectrogram training index from Class_Labelling_V2.py outputs.

Requirements: pandas, numpy, pyarrow. Run Class_Labelling_V2.py first.
Uses sample-index windows because the instrument's non-standard timestamp encoding
has not yet been decoded/validated. Outputs are PROVISIONAL until then.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd

# EDIT to match Class_Labelling_V2.py
ROOT = Path(os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data"))
RESULTS = ROOT / 'leakage_free_revision'
LABEL_CSV = ROOT / 'label_strategy_comparison' / 'all_selected_window_labels.csv'
FREQ_COLUMN = 'frequency_l1e_c37'
FS = 100
WINDOW_SAMPLES = 1000
STEP_SAMPLES = 500
SPLIT_FRACTIONS = (0.70, 0.10, 0.20)  # whole days, ordered chronologically


def chronological_split(days):
    n = len(days)
    if n < 3:
        raise ValueError('At least three distinct day folders are needed.')
    nt = max(1, int(n*SPLIT_FRACTIONS[0]))
    nv = max(1, int(n*SPLIT_FRACTIONS[1]))
    if nt+nv >= n:
        nv = 1
        nt = n-2
    return {day: ('train' if i < nt else 'val' if i < nt+nv else 'test')
            for i, day in enumerate(days)}


def extract_events(labels, day):
    """Return contiguous nonzero excursions; labels are sample-based, not physical-fault ground truth."""
    active = (labels > 0)
    transitions = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    result=[]
    for eid, (start, stop) in enumerate(zip(starts, stops), 1):
        # Exclude any invalid samples, if present, by construction of 'active'.
        result.append({'day':day, 'event_id':f'{day}_E{eid:06d}',
                       'start_sample':int(start), 'stop_sample_exclusive':int(stop),
                       'duration_nominal_ms':int((stop-start)*1000/FS),
                       'peak_class':int(np.max(labels[start:stop]))})
    return result


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/'frequency_arrays').mkdir(exist_ok=True)
    if not LABEL_CSV.exists():
        raise FileNotFoundError(f'Run Class_Labelling_V2.py first: {LABEL_CSV}')
    windows = pd.read_csv(LABEL_CSV)
    needed={'day','start_sample','maximum'}
    if not needed.issubset(windows.columns):
        raise ValueError(f'Window-label CSV requires: {needed}')
    days = sorted(windows['day'].unique())
    mapping=chronological_split(days)
    windows['split']=windows['day'].map(mapping)
    windows['label']=windows['maximum'].astype('int64')
    windows['start_sample']=windows['start_sample'].astype('int64')
    windows['stop_sample_exclusive']=windows['start_sample']+WINDOW_SAMPLES
    windows['window_id']=[f'{d}_W{s:09d}' for d,s in zip(windows.day,windows.start_sample)]
    windows['npy_file']=windows.day.map(lambda d: str(RESULTS/'frequency_arrays'/f'{d}.npy'))
    all_events=[]
    valid_rows=[]
    for day in days:
        parquet = ROOT / day / f'{day}_merged_labelled.parquet'
        if not parquet.exists():
            raise FileNotFoundError(f'Missing labelled parquet: {parquet}')
        df=pd.read_parquet(parquet, columns=[FREQ_COLUMN,'class'])
        frequencies=df[FREQ_COLUMN].to_numpy(dtype=np.float32)
        labels=df['class'].to_numpy(dtype=np.int8)
        np.save(RESULTS/'frequency_arrays'/f'{day}.npy',frequencies)
        all_events.extend(extract_events(labels,day))
        subset=windows[windows.day==day]
        # Defensive revalidation of manifest windows and class labels.
        for ix, row in subset.iterrows():
            a=int(row.start_sample); b=a+WINDOW_SAMPLES
            if 0<=a and b<=len(labels) and np.isfinite(frequencies[a:b]).all() and (labels[a:b]>=0).all():
                if int(labels[a:b].max())!=int(row.label):
                    raise ValueError(f'Label mismatch in {day}, start={a}')
                valid_rows.append(ix)
        print(f'{day}: {len(subset):,} candidate windows, split={mapping[day]}, '
              f'{len(all_events):,} cumulative unique threshold excursions')
    manifest=windows.loc[valid_rows, ['window_id','day','split','start_sample',
                  'stop_sample_exclusive','label','npy_file']].copy()
    if manifest.window_id.duplicated().any():
        raise ValueError('Duplicated window IDs: check input manifest.')
    manifest.to_csv(RESULTS/'window_manifest.csv',index=False)
    events=pd.DataFrame(all_events,columns=['day','event_id','start_sample',
                 'stop_sample_exclusive','duration_nominal_ms','peak_class'])
    events['split']=events.day.map(mapping)
    events.to_csv(RESULTS/'reference_threshold_events.csv',index=False)
    pd.DataFrame([{'day':d,'split':s} for d,s in mapping.items()]).to_csv(
        RESULTS/'day_splits.csv',index=False)
    counts=pd.crosstab(manifest.split,manifest.label).reindex(
        index=['train','val','test'],columns=[0,1,2],fill_value=0)
    counts.to_csv(RESULTS/'class_counts_by_split.csv')
    print('\nWindow counts by chronological split:\n',counts)
    print('\nThreshold-defined events by split:\n',
          pd.crosstab(events.split,events.peak_class))
    if (counts.loc['train']==0).any():
        print('\nWARNING: Train split lacks one or more classes. Do not fabricate or '
              'leak test examples into training. A different predeclared temporal '
              'validation design or a larger dataset will be needed.')
    if (counts.loc['test']==0).any():
        print('\nWARNING: Test split lacks one or more classes. Report missing '
              'class support; do not present unsupported Class 2 performance.')
    print(f'\nSaved to {RESULTS}')
    print('PROVISIONAL: sample-index durations require timestamp-continuity validation.')

if __name__=='__main__':
    main()
