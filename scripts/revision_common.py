"""Shared training/evaluation functions for three independent model scripts.
Only reads cached PNG images. Requires build_spectrogram_cache.py first.
"""
from pathlib import Path
import os
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data"))
DIR = ROOT / 'rare_event_revision'
SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 10
TRAIN_SAMPLES_PER_EPOCH = 3000
NUM_WORKERS = 0  # Windows/Spyder safe
VAL_MAX_PER_EPOCH = 3000  # stratified fixed validation subset per epoch (FULL validation optional)
USE_IMAGENET_PRETRAINED = True
# VGG19 is very slow and memory intensive: freeze feature extractor initially.
# Compare with full fine-tuning only if feasible; disclose this setting.
VGG_FREEZE_FEATURES = True


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class CachedSpectrogramDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(row.image_file) as img:
            tensor = self.transform(img.convert('RGB'))
        return tensor, int(row.label)


def stratified_validation_subset(df, max_items):
    if max_items is None or len(df) <= max_items:
        return df.reset_index(drop=True)
    # Keep ALL minority-class examples, sample normal examples only.
    minority = df[df.label != 0]
    remaining = max_items - len(minority)
    if remaining < 0:
        raise ValueError('VAL_MAX_PER_EPOCH is smaller than the number of event windows.')
    normal = df[df.label == 0].sample(n=min(remaining, int((df.label == 0).sum())), random_state=SEED)
    return pd.concat([minority, normal]).sort_index().reset_index(drop=True)


def build_loaders(batch_size):
    path = DIR / 'spectrogram_cache_manifest.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Run build_spectrogram_cache.py first: {path}')
    df = pd.read_csv(path)
    if df.image_file.isna().any():
        raise ValueError('Missing image filename in manifest.')
    from_file = DIR / 'window_manifest.csv'
    if len(df) != len(pd.read_csv(from_file, usecols=['window_id'])):
        raise ValueError('Cached manifest and window manifest lengths differ.')
    train = df[df.split == 'train'].reset_index(drop=True)
    val = df[df.split == 'val'].reset_index(drop=True)
    test = df[df.split == 'test'].reset_index(drop=True)
    support = train.label.value_counts().reindex([0, 1, 2], fill_value=0)
    if (support == 0).any():
        raise RuntimeError('Training partition is missing a class.')
    weights = np.array([1.0 / support[int(y)] for y in train.label], dtype=float)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=TRAIN_SAMPLES_PER_EPOCH, replacement=True)
    val_epoch = stratified_validation_subset(val, VAL_MAX_PER_EPOCH)
    mk = lambda d, **kw: DataLoader(CachedSpectrogramDataset(d), batch_size=batch_size,
                                    num_workers=NUM_WORKERS, **kw)
    return mk(train, sampler=sampler), mk(val_epoch, shuffle=False), mk(test, shuffle=False), test, val


def make_model(name):
    if name == 'resnet18':
        weights = models.ResNet18_Weights.DEFAULT if USE_IMAGENET_PRETRAINED else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 3)
    elif name == 'vgg19':
        weights = models.VGG19_Weights.DEFAULT if USE_IMAGENET_PRETRAINED else None
        model = models.vgg19(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 3)
        if VGG_FREEZE_FEATURES:
            for param in model.features.parameters():
                param.requires_grad = False
            # Frozen pretrained conv layers; train original VGG classifier layers.
    elif name == 'customcnn':
        model = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64*56*56,128), nn.ReLU(), nn.Linear(128,3))
    else:
        raise ValueError(name)
    return model.to(DEVICE)


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        out = model(x.to(DEVICE))
        ps.extend(out.argmax(1).cpu().tolist())
        ys.extend(y.tolist())
    return np.asarray(ys, dtype=int), np.asarray(ps, dtype=int)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total, n = 0.0, 0
    for x,y in loader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits,y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def event_evaluation(predictions, events):
    """One-to-one interval-overlap matching on SAMPLE indices, not verified faults.
    Unlike a per-window FP rate, an alarm episode is contiguous overlapping
    positive-window coverage. Brief references may be missed by this protocol.
    Results are exploratory until continuity and event definitions are validated.
    """
    rows = []
    for day, pred_day in predictions.groupby('day', sort=True):
        refs = events[events.day == day].sort_values('start_sample')
        ref_int = [(int(r.start_sample), int(r.stop_sample_exclusive)) for r in refs.itertuples()]
        positives = pred_day[pred_day.predicted_label > 0].sort_values('start_sample')
        alarms = []
        for r in positives.itertuples():
            a,b = int(r.start_sample),int(r.stop_sample_exclusive)
            if alarms and a <= alarms[-1][1]:
                alarms[-1] = (alarms[-1][0], max(b, alarms[-1][1]))
            else:
                alarms.append((a,b))
        # Construct overlaps via sorted intervals (rather than NxM all pairs).
        overlaps = []
        i=j=0
        while i<len(alarms) and j<len(ref_int):
            a,b=alarms[i];c,d=ref_int[j]
            ov=max(0,min(b,d)-max(a,c))
            if ov>0: overlaps.append((ov,i,j))
            if b<=d: i+=1
            else: j+=1
        used_a,used_r=set(),set()
        for _,a,r in sorted(overlaps,reverse=True):
            if a not in used_a and r not in used_r:
                used_a.add(a);used_r.add(r)
        rows.append({'day':day,'reference_events':len(ref_int),'alarm_episodes':len(alarms),
                     'TP':len(used_r),'FP':len(alarms)-len(used_a),
                     'FN':len(ref_int)-len(used_r)})
    daily = pd.DataFrame(rows)
    total = daily[['reference_events','alarm_episodes','TP','FP','FN']].sum()
    total['event_recall'] = total.TP/(total.TP+total.FN) if total.TP+total.FN else np.nan
    total['event_precision'] = total.TP/(total.TP+total.FP) if total.TP+total.FP else np.nan
    total['FP_per_day'] = total.FP/max(1,len(daily))
    return daily,total


def run_single_model(name, batch_size=8, learning_rate=0.001):
    seed_all()
    print(f'Model={name}; device={DEVICE}; split=DAY_GROUPED (not chronological)')
    print(f'Cached spectrograms only. Epoch validation subset max={VAL_MAX_PER_EPOCH}')
    print(f'VGG frozen pretrained features: {VGG_FREEZE_FEATURES if name=="vgg19" else "N/A"}')
    tr, va, te, test_df, full_val = build_loaders(batch_size)
    model = make_model(name)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_score = -np.inf
    best_path = DIR / f'{name}_best_state.pt'
    for epoch in range(EPOCHS):
        loss = train_epoch(model, tr, optimizer, loss_fn)
        truth, predictions = predict(model, va)
        scores = [(predictions[truth==c] == c).mean() if np.any(truth==c) else np.nan for c in range(3)]
        score = float(np.nanmean(scores))
        history.append({'epoch':epoch+1,'train_loss':loss,'val_macro_recall_subset':score})
        print(f'{name} epoch {epoch+1}/{EPOCHS}: loss={loss:.4f}, val_macro_recall={score:.4f}', flush=True)
        if score > best_score:
            best_score = score
            # Save immediately; avoids holding second full model in memory.
            torch.save(model.state_dict(), best_path)
    pd.DataFrame(history).to_csv(DIR / f'{name}_training_history.csv', index=False)
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    truth, pred = predict(model, te)
    out = test_df[['window_id','day','start_sample','stop_sample_exclusive']].copy()
    out['true_label'] = truth
    out['predicted_label'] = pred
    out.to_csv(DIR / f'{name}_test_predictions.csv', index=False)
    cm = confusion_matrix(truth, pred, labels=[0,1,2])
    pd.DataFrame(cm, index=['True0','True1','True2'], columns=['Pred0','Pred1','Pred2']).to_csv(
        DIR / f'{name}_confusion_matrix.csv')
    fig,ax = plt.subplots(figsize=(5,4))
    im=ax.imshow(cm,cmap='Blues')
    ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
    ax.set_xlabel('Predicted class');ax.set_ylabel('True class')
    ax.set_title(f'{name} — day-grouped test set')
    for (r,c),value in np.ndenumerate(cm):
        ax.text(c,r,str(value),ha='center',va='center')
    fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(DIR / f'{name}_confusion_matrix.png', dpi=300)
    plt.close(fig)
    rep=classification_report(truth,pred,labels=[0,1,2], output_dict=True,zero_division=0)
    pd.DataFrame(rep).transpose().to_csv(DIR / f'{name}_classwise_metrics.csv')
    events_file=DIR / 'reference_threshold_events.csv'
    if events_file.exists():
        events=pd.read_csv(events_file)
        daily,totals=event_evaluation(out,events[events.split=='test'])
        daily.to_csv(DIR / f'{name}_event_results_by_day.csv', index=False)
        totals.to_frame().T.to_csv(DIR / f'{name}_event_results_summary.csv', index=False)
    summary={'model':name,'test_accuracy':accuracy_score(truth,pred),
             'macro_f1':rep['macro avg']['f1-score'],
             'test_class0':int((truth==0).sum()),
             'test_class1':int((truth==1).sum()),
             'test_class2':int((truth==2).sum()),
             'best_validation_macro_recall_subset':best_score,
             'vgg_frozen_features':VGG_FREEZE_FEATURES if name=='vgg19' else np.nan}
    pd.DataFrame([summary]).to_csv(DIR / f'{name}_summary.csv', index=False)
    print(f'Finished {name}. Confusion matrix:\n{cm}\nResults saved to {DIR}')
    print('Event counts are sample-level threshold episodes, NOT verified physical faults.')
    print('Source timestamp continuity still needs validation before publication.')

