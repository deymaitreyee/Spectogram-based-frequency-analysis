"""Sensitivity analysis of threshold-defined frequency episodes against cached CNN predictions.

Use sample-index intervals on the DAY_GROUPED test partition. Times are *nominal* at
FS=100 and must not be presented as verified seconds until source timestamps are decoded.
This is offline retrospective alarm coverage, NOT physical-fault identification or latency.

Inputs: reference_threshold_events.csv and {resnet18,vgg19,customcnn}_test_predictions.csv.
Outputs: corrected_event_sensitivity.csv, corrected_event_by_day.csv,
         event_duration_diagnostics.csv, corrected_event_methodology.txt.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data")) / "rare_event_revision"
FS=100
GAPS_SECONDS=(0, .1, .5, 1, 2, 5, 10)
MODELS=('resnet18','vgg19','customcnn')


def merge_intervals(starts, stops, max_gap=0):
    if len(starts)==0:
        return np.empty((0,2),dtype=np.int64)
    a=np.stack([np.asarray(starts,dtype=np.int64),np.asarray(stops,dtype=np.int64)],axis=1)
    a=a[np.argsort(a[:,0],kind='stable')]
    groups=[]; s,e=map(int,a[0])
    for ss,ee in a[1:]:
        ss,ee=int(ss),int(ee)
        if ss<=e+max_gap: e=max(e,ee)
        else: groups.append((s,e));s,e=ss,ee
    groups.append((s,e))
    return np.array(groups,dtype=np.int64)


def match_events(refs,alarms):
    """One-to-one maximum overlapping-interval match; each episode counts once.
    Conservative relative to event coverage when a single alarm spans multiple events.
    """
    candidate=[]
    i=j=0
    while i<len(refs) and j<len(alarms):
        a,b=refs[i]; c,d=alarms[j]
        overlap=min(b,d)-max(a,c)
        if overlap>0: candidate.append((int(overlap),int(i),int(j)))
        if b<=d:i+=1
        else:j+=1
    candidate.sort(reverse=True)
    used_r=set(); used_a=set()
    for _,r,a in candidate:
        if r not in used_r and a not in used_a:
            used_r.add(r);used_a.add(a)
    tp=len(used_r);fp=len(alarms)-len(used_a);fn=len(refs)-tp
    return tp,fp,fn


def main():
    references=pd.read_csv(ROOT/'reference_threshold_events.csv')
    references=references[references.split=='test']
    if references.empty: raise ValueError('No test reference events')
    diagnostics=[]
    for day, g in references.groupby('day'):
        lengths=g.stop_sample_exclusive-g.start_sample
        diagnostics.append({'day':day,'raw_excursions':len(g),'raw_severe_excursions':int((g.peak_class==2).sum()),
                            'single_sample_excursions':int((lengths==1).sum()),
                            'nominal_median_duration_ms':float(lengths.median()*1000/FS),
                            'nominal_max_duration_ms':float(lengths.max()*1000/FS)})
    pd.DataFrame(diagnostics).to_csv(ROOT/'event_duration_diagnostics.csv',index=False)
    all_results=[]; daily_results=[]
    for model in MODELS:
        preds=pd.read_csv(ROOT/f'{model}_test_predictions.csv')
        if not (preds.day.isin(references.day.unique())).all():
            raise ValueError(f'Prediction days differ from reference days for {model}')
        # Only evaluate days where predictions exist, which are all three test days.
        for gap_sec in GAPS_SECONDS:
            gap_samples=int(round(gap_sec*FS))
            records=[]
            for day, p in preds.groupby('day'):
                r=references[references.day==day]
                ref_episode=merge_intervals(r.start_sample.values,r.stop_sample_exclusive.values,max_gap=gap_samples)
                positives=p[p.predicted_label>0]
                alarm_episode=merge_intervals(positives.start_sample.values,positives.stop_sample_exclusive.values)
                tp,fp,fn=match_events(ref_episode,alarm_episode)
                records.append({'model':model,'merge_gap_nominal_s':gap_sec,'day':day,
                                'reference_episodes':len(ref_episode),'alarm_episodes':len(alarm_episode),
                                'TP':tp,'FP':fp,'FN':fn})
            daily_results.extend(records)
            d=pd.DataFrame(records)
            nref=int(d.reference_episodes.sum());nalarm=int(d.alarm_episodes.sum())
            tp=int(d.TP.sum());fp=int(d.FP.sum());fn=int(d.FN.sum())
            all_results.append({'model':model,'merge_gap_nominal_s':gap_sec,
                                'reference_episodes':nref,'alarm_episodes':nalarm,
                                'TP':tp,'FP':fp,'FN':fn,
                                'event_recall':tp/nref if nref else np.nan,
                                'event_precision':tp/nalarm if nalarm else np.nan,
                                'FP_per_test_day':fp/len(d)})
    summary=pd.DataFrame(all_results)
    summary.to_csv(ROOT/'corrected_event_sensitivity.csv',index=False)
    pd.DataFrame(daily_results).to_csv(ROOT/'corrected_event_by_day.csv',index=False)
    (ROOT/'corrected_event_methodology.txt').write_text(
        'Threshold-defined retrospective alarm episodes (NOT independently verified physical faults).\n'
        'Reference events: contiguous source sample labels with class >0, merged if separated by at most the stated nominal gap. '
        'Severe class is not evaluated separately in this binary alarm analysis.\n'
        'Predicted alarms: windows labelled 1 or 2 merged whenever their sample intervals touch/overlap.\n'
        'A one-to-one overlapping-interval match counts TP once per matched reference/alarm pair. '
        'Unmatched reference episodes are FN and unmatched alarm episodes are FP. '
        'This is a conservative choice; results depend strongly on gap choice and merging broad 10-second windows.\n'
        'Nominal 100 Hz timing is NOT validated against the source timestamp encoding. '
        'Do not report event rates per physical time or claims of physical faults until timestamp continuity is validated.\n'
        'The 20-day selection and severe-event paucity constrain interpretation; 3 test days used.\n',encoding='utf-8')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nSaved:', ROOT/'corrected_event_sensitivity.csv')

if __name__=='__main__':main()
