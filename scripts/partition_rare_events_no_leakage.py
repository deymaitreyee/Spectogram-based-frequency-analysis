# -*- coding: utf-8 -*-
"""Rare-event-aware partitioning of ORIGINAL, overlapping 10-second µPMU windows.

Input: outputs from prepare_leakage_free_dataset.py (which itself uses
Class_Labelling_V2.py). No synthetic samples and NO split of duplicate/overlapping
windows between partitions.

Two scientifically distinct evaluation protocols:
  DAY_GROUPED: complete days are independent groups (preferred).
  BLOCK_GROUPED: 30-minute time blocks with 10-second exclusion margins;
                 connected blocks sharing the same threshold-defined event are
                 consolidated into one group. This is a supplementary, less strict
                 alternative when fewer than three days contain Class 2.

The script searches for train/val/test partitions containing Class 2, but fails
clearly if the available *independent* event groups do not permit that outcome.
The procedure is GROUP-STRATIFIED, NOT a chronological holdout; do not describe
it as a chronological evaluation in the manuscript.

Outputs: window_manifest.csv, reference_threshold_events.csv,
         class_counts_by_split.csv, group_inventory.csv,
         day_split_summary.csv, partition_audit.txt, split_metadata.json.

Use with train_evaluate_revision.py by changing its DIR variable to OUTPUT.
"""
from pathlib import Path
import os
from collections import defaultdict
import json
import numpy as np
import pandas as pd

# ================= USER SETTINGS =================
ROOT = Path(os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data"))
SOURCE = ROOT / "leakage_free_revision"  # Run prepare_leakage_free_dataset.py first
OUTPUT = ROOT / "rare_event_revision"
MODE = "AUTO"              # AUTO, DAY_GROUPED, or BLOCK_GROUPED
FS = 100
WINDOW_SAMPLES = 1000
BLOCK_MINUTES = 30
EXCLUSION_SECONDS = 10  # Keep windows ≥10 seconds away from block edges
TARGET_FRACTIONS = (0.70, 0.10, 0.20)  # approximate, counted by window
REQUIRE_ALL_THREE_CLASSES = True
N_TRIALS = 15000
RANDOM_SEED = 42
# ================================================


class UnionFind:
    def __init__(self, xs):
        self.p = {x: x for x in xs}
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, x, y):
        a, b = self.find(x), self.find(y)
        if a != b: self.p[b] = a


def read_source():
    mf = SOURCE / 'window_manifest.csv'
    ev = SOURCE / 'reference_threshold_events.csv'
    if not mf.exists() or not ev.exists():
        raise FileNotFoundError('First run prepare_leakage_free_dataset.py. Missing ' + str(mf if not mf.exists() else ev))
    windows = pd.read_csv(mf)
    events = pd.read_csv(ev)
    required = {'day','start_sample','stop_sample_exclusive','label','npy_file','window_id'}
    if not required.issubset(windows.columns):
        raise ValueError('Source manifest missing columns: ' + str(required - set(windows.columns)))
    if windows.window_id.duplicated().any(): raise ValueError('Duplicate window IDs in input')
    windows = windows.sort_values(['day','start_sample']).reset_index(drop=True)
    windows['label'] = windows.label.astype(int)
    return windows, events


def build_day_groups(w):
    out = w.copy()
    out['initial_group'] = 'DAY:' + out.day.astype(str)
    out['group'] = out.initial_group
    return out, 0


def build_block_groups(w, events):
    block_size = BLOCK_MINUTES * 60 * FS
    margin = EXCLUSION_SECONDS * FS
    if block_size <= 2 * margin + WINDOW_SAMPLES:
        raise ValueError('BLOCK_MINUTES too short for exclusion margins + full window')
    out = w.copy()
    out['block_no'] = (out.start_sample // block_size).astype(int)
    block_start = out.block_no * block_size
    keep = ((out.start_sample >= block_start + margin) &
            (out.stop_sample_exclusive <= block_start + block_size - margin))
    removed = int((~keep).sum())
    out = out.loc[keep].copy()
    out['initial_group'] = out.day.astype(str) + '|B' + out.block_no.astype(str).str.zfill(3)
    uf = UnionFind(out.initial_group.unique())
    # Ensure ALL positive excursions represented by windows remain in one partition.
    # This also prevents a long excursion crossing a block boundary from being split.
    # The exclusion margin keeps adjacent groups' actual input samples disjoint.
    for day, ew in events.groupby('day'):
        dw = out[out.day == day]
        if dw.empty: continue
        starts = dw.start_sample.to_numpy(dtype=np.int64)
        ends = dw.stop_sample_exclusive.to_numpy(dtype=np.int64)
        groups = dw.initial_group.to_numpy()
        for ev in ew.itertuples(index=False):
            a,b = int(ev.start_sample),int(ev.stop_sample_exclusive)
            # Intersect positive event interval with window coverage.
            hit = np.flatnonzero((starts < b) & (ends > a))
            if len(hit) > 1:
                first = groups[hit[0]]
                for j in hit[1:]: uf.union(first,groups[j])
    out['group'] = out.initial_group.map(uf.find)
    return out.drop(columns=['block_no']),removed


def group_inventory(w):
    per_group = pd.crosstab(w.group, w.label).reindex(columns=[0,1,2],fill_value=0)
    per_group.columns = ['class0','class1','class2']
    per_group['total'] = per_group[['class0','class1','class2']].sum(axis=1)
    per_group['days'] = w.groupby('group').day.nunique()
    return per_group.reset_index()


def partition_groups(w):
    inv = group_inventory(w)
    vals = inv[['class0','class1','class2','total']].to_numpy(dtype=np.int64)
    n = len(vals)
    rare_idx = np.flatnonzero(vals[:,2] > 0)
    if len(rare_idx) < 3:
        raise RuntimeError(
            f'IMPOSSIBLE: only {len(rare_idx)} independent groups contain Class 2; '
            'at least three are needed to put real Class 2 observations into '
            'training, validation and testing without leakage. Examine group_inventory.csv. '
            'Do NOT split overlapping images from the same event just to fill classes.'
        )
    if REQUIRE_ALL_THREE_CLASSES and any((vals[:,j] > 0).sum() < 3 for j in [0,1,2]):
        raise RuntimeError('Fewer than 3 independent groups contain one of the classes.')
    rng = np.random.default_rng(RANDOM_SEED)
    total = vals.sum(axis=0)
    best = None
    best_score = float('inf')
    for trial in range(N_TRIALS):
        # Force one independent Class-2 group into each of train, val and test;
        # assign remaining groups for approximate size balance.
        anchors = rng.choice(rare_idx,3,replace=False)
        assignment = np.full(n,-1,dtype=int)
        assignment[anchors] = [0,1,2]
        counts = np.zeros((3,4),dtype=np.int64)
        for k,a in enumerate(anchors): counts[k] += vals[a]
        remaining = np.flatnonzero(assignment < 0)
        rng.shuffle(remaining)
        target = np.asarray(TARGET_FRACTIONS)*total[3]
        for idx in remaining:
            # Prefer underfilled partitions by total unbalanced window support.
            scores = [abs(counts[k,3] + vals[idx,3] - target[k]) - abs(counts[k,3]-target[k])
                      for k in range(3)]
            k = int(np.argmin(np.asarray(scores) + rng.random(3)*0.01))
            assignment[idx] = k
            counts[k] += vals[idx]
        if (counts[:,2] == 0).any(): continue
        if REQUIRE_ALL_THREE_CLASSES and (counts[:,:3] == 0).any(): continue
        # Encourage approximate fractions AND reasonable allocation of rare classes.
        fraction_error = np.sum(((counts[:,3]-target)/max(1,total[3]))**2)
        rare_target = np.asarray(TARGET_FRACTIONS)*total[2]
        rare_error = np.sum(((counts[:,2]-rare_target)/max(1,total[2]))**2)
        score = fraction_error + .1*rare_error
        if score < best_score:
            best_score=score
            best=assignment.copy()
    if best is None:
        raise RuntimeError('Could not find a valid three-class group split. Review group_inventory.csv.')
    mapping = dict(zip(inv.group, [ ['train','val','test'][i] for i in best ]))
    out = w.copy()
    out['split'] = out.group.map(mapping)
    return out, inv.assign(split=inv.group.map(mapping)), best_score


def assign_reference_events(events,w):
    # Only events with a candidate observation window in exactly one partition
    # can be used as represented reference events under this protocol.
    result = []
    for day, e in events.groupby('day'):
        dw = w[w.day==day]
        starts = dw.start_sample.to_numpy(dtype=np.int64)
        ends = dw.stop_sample_exclusive.to_numpy(dtype=np.int64)
        splits = dw.split.to_numpy()
        for ev in e.itertuples(index=False):
            entry=ev._asdict()
            hit = (starts < int(ev.stop_sample_exclusive)) & (ends > int(ev.start_sample))
            found = set(splits[hit])
            if len(found)>1:
                raise RuntimeError('Event crosses train/val/test splits: ' + str(ev.event_id))
            entry['split'] = next(iter(found)) if found else 'excluded'
            result.append(entry)
    return pd.DataFrame(result)


def leakage_audit(w):
    # No shared window IDs, and no overlapping signal support across splits.
    for day, ddf in w.groupby('day'):
        for a,sa in ddf.groupby('split'):
            for b,sb in ddf.groupby('split'):
                if a>=b: continue
                ar = sa[['start_sample','stop_sample_exclusive']].to_numpy()
                br = sb[['start_sample','stop_sample_exclusive']].to_numpy()
                ar=ar[np.argsort(ar[:,0])];br=br[np.argsort(br[:,0])]
                i=j=0
                while i<len(ar) and j<len(br):
                    if ar[i,0]<br[j,1] and br[j,0]<ar[i,1]:
                        raise RuntimeError(f'SIGNAL LEAKAGE in {day} between {a} and {b}')
                    if ar[i,1]<=br[j,1]:i+=1
                    else:j+=1
    return 'PASS — no overlapping source-sample intervals across partitions'


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    w,events=read_source()
    day2 = (w.groupby('day').label.apply(lambda x:int((x==2).sum())))
    print('\nDays with Class 2 windows:\n',day2[day2>0].to_string())
    days_class2=int((day2>0).sum())
    mode = MODE.upper()
    if mode=='AUTO':
        mode = 'DAY_GROUPED' if days_class2>=3 else 'BLOCK_GROUPED'
    if mode=='DAY_GROUPED':
        working,removed=build_day_groups(w)
    elif mode=='BLOCK_GROUPED':
        working,removed=build_block_groups(w,events)
    else:
        raise ValueError('MODE must be AUTO, DAY_GROUPED or BLOCK_GROUPED')
    inv=group_inventory(working)
    inv.to_csv(OUTPUT/'group_inventory.csv',index=False)
    print('\nSplit mode:',mode,' | Excluded boundary windows:',removed)
    print('Independent groups with Class 2:',int((inv.class2>0).sum()))
    try:
        assigned,inv2,score=partition_groups(working)
    except RuntimeError as ex:
        (OUTPUT/'partition_audit.txt').write_text(str(ex)+'\n',encoding='utf-8')
        print('\n',ex,'\nInventory saved:',OUTPUT/'group_inventory.csv')
        return
    assigned=assigned.drop(columns=[x for x in ['initial_group'] if x in assigned.columns])
    if assigned.window_id.duplicated().any():raise RuntimeError('Duplicate windows')
    audit=leakage_audit(assigned)
    ref=assign_reference_events(events,assigned)
    assigned.to_csv(OUTPUT/'window_manifest.csv',index=False)
    ref.to_csv(OUTPUT/'reference_threshold_events.csv',index=False)
    inv2.to_csv(OUTPUT/'group_inventory.csv',index=False)
    counts=pd.crosstab(assigned.split,assigned.label).reindex(index=['train','val','test'],columns=[0,1,2],fill_value=0)
    counts.to_csv(OUTPUT/'class_counts_by_split.csv')
    summary=pd.crosstab(assigned.day,assigned.split).reindex(columns=['train','val','test'],fill_value=0)
    summary.to_csv(OUTPUT/'day_split_summary.csv')
    meta={'evaluation_protocol':mode,'is_chronological':False,
          'block_minutes':BLOCK_MINUTES if mode=='BLOCK_GROUPED' else None,
          'exclusion_seconds':EXCLUSION_SECONDS if mode=='BLOCK_GROUPED' else None,
          'window_samples':WINDOW_SAMPLES,'total_windows':len(assigned),
          'excluded_boundary_windows':removed,'allocation_score':score,
          'continuity_verified':False,
          'source':'Class_Labelling_V2 -> prepare_leakage_free_dataset'}
    (OUTPUT/'split_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    audit_text=(f'{audit}\nMode: {mode} (NOT chronological)\n'
                f'Groups: {len(inv2)}; severe-event groups: {(inv2.class2>0).sum()}\n'
                f'Windows omitted at block boundaries: {removed}\n'
                'SOURCE TIMESTAMP CONTINUITY STILL REQUIRES VALIDATION.\n'
                'Class 2 windows may represent fewer independent excursions.\n')
    (OUTPUT/'partition_audit.txt').write_text(audit_text,encoding='utf-8')
    print('\n',audit_text,'\nSplit class counts:\n',counts)
    print('\nReference threshold events by split:\n',ref.split.value_counts().to_string())
    print('\nOutput:',OUTPUT)
    print('NEXT: change DIR = ROOT / "rare_event_revision" in train_evaluate_revision.py')
    print('NOTE: this protocol is stratified group holdout, NOT chronological forecasting.')

if __name__=='__main__':
    main()
