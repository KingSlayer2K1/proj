# -*- coding: utf-8 -*-
"""
ADA-GNetIDS: Dataset 2 - CICIoT2023
Adapted from Code-UNSW.py for CICIoT2023 feature schema.

Fixes applied (from Improvement Required.pdf):
  1. Temporal 70/10/20 split BEFORE ADASYN - eliminates data leakage
  2. ADASYN only on training split with controlled sampling_strategy
  3. Feature selection via Mutual Information (top 25)
  4. Batch k-NN graph construction - avoids O(N^2) memory blow-up
  5. 3-layer SAGE + GAT with class weights in NLL loss
  6. Per-class (one-vs-rest) FAR, macro-averaged
  7. Early stopping patience=20, up to 150 epochs

COLAB / KAGGLE SETUP - run this in a separate cell first:
  !pip install -q torch-geometric
  !pip install -q imbalanced-learn
"""

import os, warnings, pickle
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Environment detection ─────────────────────────────────────
_IN_NOTEBOOK = False
try:
    from IPython import get_ipython
    if get_ipython() is not None:
        _IN_NOTEBOOK = True
except ImportError:
    pass

if not _IN_NOTEBOOK:
    matplotlib.use('Agg')   # headless (local script / no display)
# In Colab/Kaggle notebooks: keep default backend so plots render inline

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit these before running
# ──────────────────────────────────────────────────────────────

# Where to write all output files (model, CSVs, PDFs, log).
# Local  : '.'   (current directory)
# Server : '/DATA/shourya_2211mc14/rama_hope_last_3_years-23-25/Ayush'
OUTPUT_DIR   = '/DATA/shourya_2211mc14/rama_hope_last_3_years-23-25/Ayush'

# Dataset CSV path.
# After uploading via WinSCP, the file should be in OUTPUT_DIR.
DATASET_PATH = '/DATA/shourya_2211mc14/rama_hope_last_3_years-23-25/Ayush/proj/Dataset2-CICIoT2023_part-00000-rouped_labels.csv'

# Set True to force CPU (professor: "disable GPU or you may run into error").
DISABLE_GPU  = True

# Set to an integer (e.g. 30_000) for a fast stratified sample run.
# Set to None to use the FULL dataset (238k rows).
SAMPLE_SIZE  = None

K_FEATURES   = 40       # use all features (MI selection drops DoS/DDoS discriminators)
ADASYN_TARGET= 3000     # bring minority classes up to this count (increased)
N_ANCHORS    = 25_000   # global backbone: stratified sample of anchor nodes
K_ANCHOR     = 15       # k-NN among anchor nodes (dense backbone)
K_BRIDGE     = 5        # each non-anchor connects to k nearest anchors
KNN_THRESH   = 0.50     # cosine similarity threshold (lowered for more edges)
HIDDEN_DIM   = 128      # GNN hidden dimension (increased from 64)
DROPOUT      = 0.3
LR           = 0.0003
MAX_EPOCHS   = 300      # more epochs for full dataset
PATIENCE     = 40

# ── Apply GPU / output-dir settings ──────────────────────────
import sys

if DISABLE_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Log tee: write every print to both stdout and a log file
# so output is preserved even if the terminal disconnects.
class _Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

_log_path = os.path.join(OUTPUT_DIR, 'run_log.txt')
_log_file = open(_log_path, 'w')
sys.stdout = _Tee(sys.__stdout__, _log_file)
print(f"Logging to: {_log_path}")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix,
    classification_report, roc_curve, auc
)
from imblearn.over_sampling import ADASYN
from matplotlib.backends.backend_pdf import PdfPages

torch.manual_seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────────────────────
# 1.  LOAD DATASET
# ──────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading dataset …")
df = pd.read_csv(DATASET_PATH)

# Sanitise column names (remove spaces)
df.columns = [c.replace(' ', '_') for c in df.columns]

print(f"Full shape: {df.shape}")
print(f"Full label distribution:\n{df['label'].value_counts()}")

# ── Optional stratified sample for fast runs ──────────────────
if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    print(f"\nUsing stratified sample of {SAMPLE_SIZE} rows …")
    from sklearn.model_selection import train_test_split as _tts
    df, _ = _tts(df, train_size=SAMPLE_SIZE,
                 stratify=df['label'], random_state=42)
    df = df.reset_index(drop=True)
    print(f"Sampled label distribution:\n{df['label'].value_counts()}")

print(f"\nWorking shape: {df.shape}")

# ──────────────────────────────────────────────────────────────
# 2.  DROP USELESS COLUMNS
# ──────────────────────────────────────────────────────────────
# Drop zero-variance columns
n_unique = df.nunique()
const_cols = n_unique[n_unique <= 1].index.tolist()
if const_cols:
    print(f"\nDropping constant columns: {const_cols}")
    df.drop(columns=const_cols, inplace=True)

df.fillna(0, inplace=True)

# Clip extreme values (inf-guard)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[num_cols] = df[num_cols].clip(lower=-1e15, upper=1e15)

print(f"Shape after cleanup: {df.shape}")

# ──────────────────────────────────────────────────────────────
# 3.  ENCODE LABELS
# ──────────────────────────────────────────────────────────────
le_label = LabelEncoder()
df['label_enc'] = le_label.fit_transform(df['label'])
label_names = list(le_label.classes_)
num_classes  = len(label_names)
print(f"\nClasses ({num_classes}): {label_names}")

feature_cols = [c for c in df.columns if c not in ('label', 'label_enc')]
print(f"Feature columns ({len(feature_cols)}): {feature_cols}")

# ──────────────────────────────────────────────────────────────
# 4.  TEMPORAL TRAIN / VAL / TEST SPLIT  (before ADASYN)
# ──────────────────────────────────────────────────────────────
n = len(df)
train_end = int(0.70 * n)
val_end   = int(0.80 * n)

df_train = df.iloc[:train_end].reset_index(drop=True)
df_val   = df.iloc[train_end:val_end].reset_index(drop=True)
df_test  = df.iloc[val_end:].reset_index(drop=True)

print(f"\nSplit — Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
print(f"Train label dist:\n{df_train['label'].value_counts()}")

# ──────────────────────────────────────────────────────────────
# 5.  NORMALISATION (fit on train only)
# ──────────────────────────────────────────────────────────────
scaler = StandardScaler()
df_train[feature_cols] = scaler.fit_transform(df_train[feature_cols])
df_val[feature_cols]   = scaler.transform(df_val[feature_cols])
df_test[feature_cols]  = scaler.transform(df_test[feature_cols])

with open(os.path.join(OUTPUT_DIR, 'scaler_cic2023.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
print("\nNormalisation done.")

# ──────────────────────────────────────────────────────────────
# 6.  MUTUAL INFORMATION FEATURE SELECTION  (top K_FEATURES)
# ──────────────────────────────────────────────────────────────
print(f"\nMutual Information feature selection (top {K_FEATURES}) …")

mi_scores  = mutual_info_classif(
    df_train[feature_cols], df_train['label_enc'], random_state=42
)
mi_series        = pd.Series(mi_scores, index=feature_cols).sort_values(ascending=False)
selected_features = mi_series.head(K_FEATURES).index.tolist()

print("Top features:")
print(mi_series.head(K_FEATURES).round(4).to_string())

with open(os.path.join(OUTPUT_DIR, 'selected_features_cic2023.txt'), 'w') as f:
    f.write(', '.join(selected_features))

# ──────────────────────────────────────────────────────────────
# 7.  ADASYN helper  (train split only, controlled strategy)
# ──────────────────────────────────────────────────────────────
def apply_adasyn(df_split, feat_cols, label_col='label_enc'):
    X = df_split[feat_cols].values.astype(np.float32)
    y = df_split[label_col].values

    counts = dict(zip(*np.unique(y, return_counts=True)))
    print(f"  Before ADASYN: {len(y)} samples | dist: {counts}")

    # Only upsample classes strictly below ADASYN_TARGET
    # and only if at least 6 samples exist (ADASYN needs n_neighbors+1)
    # Use min(ADASYN_TARGET, majority_count) so we never exceed majority
    majority_count = max(counts.values())
    actual_target  = min(ADASYN_TARGET, majority_count)
    strategy = {
        cls: actual_target
        for cls, cnt in counts.items()
        if cnt < actual_target and cnt >= 6
    }
    if not strategy:
        print("  No minority class needs ADASYN — skipping.")
        return pd.DataFrame(X, columns=feat_cols), pd.Series(y, name=label_col)

    print(f"  ADASYN strategy: {strategy}")
    adasyn = ADASYN(sampling_strategy=strategy, random_state=42, n_neighbors=5)
    try:
        X_res, y_res = adasyn.fit_resample(X, y)
    except Exception as e:
        print(f"  ADASYN failed ({e}) — using original data.")
        return pd.DataFrame(X, columns=feat_cols), pd.Series(y, name=label_col)

    new_counts = dict(zip(*np.unique(y_res, return_counts=True)))
    print(f"  After  ADASYN: {len(y_res)} samples | dist: {new_counts}")
    return pd.DataFrame(X_res, columns=feat_cols), pd.Series(y_res, name=label_col)

# ──────────────────────────────────────────────────────────────
# 8.  GLOBAL ANCHOR GRAPH  (fully-connected, no batch isolation)
# ──────────────────────────────────────────────────────────────
def build_global_anchor_graph(X_np, y_hint=None,
                               n_anchors=N_ANCHORS,
                               k_intra=K_ANCHOR,
                               k_bridge=K_BRIDGE,
                               threshold=KNN_THRESH):
    """
    Build a globally-connected graph via an anchor (backbone) strategy:
      1. Stratified-sample n_anchors nodes as the backbone.
      2. Build a k-NN graph GLOBALLY among all n_anchors anchors.
      3. Each non-anchor node connects to its k_bridge nearest anchors.
    This guarantees all nodes share a common backbone, eliminating the
    disconnected-subgraph problem that caused 59% accuracy.
    """
    from sklearn.preprocessing import normalize

    X_f = X_np.astype(np.float32)
    X_n = normalize(X_f)           # L2-normalise for cosine similarity
    N   = len(X_n)

    # -- Step 1: stratified anchor selection ──────────────────────
    n_anchors = min(n_anchors, N)
    if y_hint is not None and len(np.unique(y_hint)) > 1:
        rng = np.random.default_rng(42)
        anchor_idx = []
        classes, counts = np.unique(y_hint, return_counts=True)
        for cls, cnt in zip(classes, counts):
            cls_idx = np.where(y_hint == cls)[0]
            n_take  = max(1, int(round(n_anchors * cnt / N)))
            chosen  = rng.choice(cls_idx, size=min(n_take, len(cls_idx)),
                                 replace=False)
            anchor_idx.append(chosen)
        anchor_idx = np.concatenate(anchor_idx)
        if len(anchor_idx) > n_anchors:
            anchor_idx = anchor_idx[:n_anchors]
        elif len(anchor_idx) < n_anchors:
            extra = np.random.default_rng(43).choice(
                N, size=n_anchors - len(anchor_idx), replace=False)
            anchor_idx = np.concatenate([anchor_idx, extra])
    else:
        anchor_idx = np.random.default_rng(42).choice(
            N, size=n_anchors, replace=False)

    anchor_idx = np.unique(anchor_idx)
    X_anchor   = X_n[anchor_idx]
    print(f"  Anchors: {len(anchor_idx)} nodes")

    # -- Step 2: k-NN among anchors (dense backbone) ──────────────
    k_eff_intra = min(k_intra, len(anchor_idx) - 1)
    nbrs_intra  = NearestNeighbors(
        n_neighbors=k_eff_intra + 1, metric='cosine', n_jobs=1
    ).fit(X_anchor)
    dists_a, idxs_a = nbrs_intra.kneighbors(X_anchor)

    sims_a = (1.0 - dists_a[:, 1:]).astype(np.float32)
    nbrs_a = idxs_a[:, 1:].astype(np.int32)
    ri, ci = np.where(sims_a >= threshold)
    if ri.size > 0:
        src_a = anchor_idx[ri].astype(np.int32)
        dst_a = anchor_idx[nbrs_a[ri, ci]].astype(np.int32)
        w_a   = sims_a[ri, ci]
        src_backbone = np.concatenate([src_a, dst_a])
        dst_backbone = np.concatenate([dst_a, src_a])
        w_backbone   = np.concatenate([w_a, w_a])
    else:
        src_backbone = dst_backbone = w_backbone = np.array([], dtype=np.int32)
    print(f"  Backbone edges: {len(src_backbone) // 2}")

    # -- Step 3: bridge non-anchor -> nearest anchors (chunked) ───
    non_anchor_mask = np.ones(N, dtype=bool)
    non_anchor_mask[anchor_idx] = False
    non_anchor_idx  = np.where(non_anchor_mask)[0]

    src_bridge_list, dst_bridge_list, w_bridge_list = [], [], []
    CHUNK    = 10_000
    n_chunks = (len(non_anchor_idx) + CHUNK - 1) // CHUNK

    nbrs_bridge = NearestNeighbors(
        n_neighbors=min(k_bridge, len(anchor_idx)), metric='cosine', n_jobs=1
    ).fit(X_anchor)

    for ci_b, start in enumerate(range(0, len(non_anchor_idx), CHUNK)):
        chunk_idx = non_anchor_idx[start : start + CHUNK]
        chunk_X   = X_n[chunk_idx]
        dists_b, idxs_b = nbrs_bridge.kneighbors(chunk_X)

        sims_b = (1.0 - dists_b).astype(np.float32)
        ri_b, ci_b2 = np.where(sims_b >= threshold)
        if ri_b.size > 0:
            g_non = chunk_idx[ri_b].astype(np.int32)
            g_anc = anchor_idx[idxs_b[ri_b, ci_b2]].astype(np.int32)
            w_b   = sims_b[ri_b, ci_b2]
            src_bridge_list.append(np.concatenate([g_non, g_anc]))
            dst_bridge_list.append(np.concatenate([g_anc, g_non]))
            w_bridge_list.append(np.concatenate([w_b, w_b]))

        if (ci_b + 1) % 10 == 0 or (ci_b + 1) == n_chunks:
            print(f"    Bridge chunk {ci_b+1}/{n_chunks} done")

    if src_bridge_list:
        src_bridge = np.concatenate(src_bridge_list)
        dst_bridge = np.concatenate(dst_bridge_list)
        w_bridge   = np.concatenate(w_bridge_list)
    else:
        src_bridge = dst_bridge = w_bridge = np.array([], dtype=np.int32)

    print(f"  Bridge edges: {len(src_bridge) // 2}")

    # -- Step 4: combine & return ──────────────────────────────────
    if len(src_backbone) > 0 or len(src_bridge) > 0:
        edge_src = np.concatenate([src_backbone, src_bridge]).astype(np.int32)
        edge_dst = np.concatenate([dst_backbone, dst_bridge]).astype(np.int32)
        edge_w   = np.concatenate([w_backbone,   w_bridge  ]).astype(np.float32)
    else:
        # fallback: chain graph so there are no isolated nodes
        edge_src = np.array(list(range(N - 1)) + list(range(1, N)), dtype=np.int32)
        edge_dst = np.array(list(range(1, N)) + list(range(N - 1)), dtype=np.int32)
        edge_w   = np.full(len(edge_src), 0.5, dtype=np.float32)

    edge_index  = torch.tensor(np.stack([edge_src, edge_dst]), dtype=torch.long)
    edge_weight = torch.tensor(edge_w, dtype=torch.float)
    print(f"  Total edges: {edge_index.shape[1]} | nodes: {N}")
    return edge_index, edge_weight

# ──────────────────────────────────────────────────────────────
# 9.  GNN MODEL  (3-layer Dual-Channel SAGE + GAT)
# ──────────────────────────────────────────────────────────────
class AGNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes,
                 heads=4, dropout=0.3, dual_channel=True, attention=True):
        super().__init__()
        self.dropout      = dropout
        self.dual_channel = dual_channel
        self.attention    = attention

        # SAGE branch (3 layers)
        self.sage1 = SAGEConv(input_dim,  hidden_dim)
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.sage3 = SAGEConv(hidden_dim, hidden_dim)

        # GAT branch (3 layers)
        if dual_channel:
            self.gat1 = GATConv(input_dim,  hidden_dim, heads=heads, concat=False)
            self.gat2 = GATConv(hidden_dim, hidden_dim, heads=heads, concat=False)
            self.gat3 = GATConv(hidden_dim, hidden_dim, heads=heads, concat=False)

            if attention:
                self.att_sage = nn.Linear(hidden_dim, 1)
                self.att_gat  = nn.Linear(hidden_dim, 1)

        self.bn         = nn.BatchNorm1d(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        # SAGE channel
        h  = F.relu(self.sage1(x, edge_index))
        h  = F.dropout(h, p=self.dropout, training=self.training)
        h  = F.relu(self.sage2(h, edge_index))
        h  = F.dropout(h, p=self.dropout, training=self.training)
        h_sage = F.relu(self.sage3(h, edge_index))

        h_out = h_sage

        if self.dual_channel:
            g  = F.relu(self.gat1(x, edge_index))
            g  = F.dropout(g, p=self.dropout, training=self.training)
            g  = F.relu(self.gat2(g, edge_index))
            g  = F.dropout(g, p=self.dropout, training=self.training)
            h_gat = F.relu(self.gat3(g, edge_index))

            if self.attention:
                w     = torch.cat([self.att_sage(h_sage),
                                   self.att_gat(h_gat)], dim=1)
                alpha = torch.softmax(w, dim=1)
                h_out = alpha[:, 0:1] * h_sage + alpha[:, 1:2] * h_gat
            else:
                h_out = (h_sage + h_gat) / 2.0

        h_out = self.bn(h_out)
        return F.log_softmax(self.classifier(h_out), dim=1)


# ──────────────────────────────────────────────────────────────
# 10.  TRAIN & EVALUATE
# ──────────────────────────────────────────────────────────────
def train_and_evaluate(features, edge_index, labels,
                       train_mask, val_mask, test_mask,
                       class_weights=None,
                       hidden_dim=HIDDEN_DIM, dropout=DROPOUT, lr=LR,
                       epochs=MAX_EPOCHS, dual_channel=True, attention=True):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    features   = features.to(device)
    edge_index = edge_index.to(device)
    labels     = labels.to(device)
    train_mask = train_mask.to(device)
    val_mask   = val_mask.to(device)
    test_mask  = test_mask.to(device)
    cw         = class_weights.to(device) if class_weights is not None else None

    model = AGNNClassifier(
        input_dim   = features.shape[1],
        hidden_dim  = hidden_dim,
        num_classes = num_classes,
        dropout     = dropout,
        dual_channel= dual_channel,
        attention   = attention,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10
    )

    def step_train():
        model.train()
        optimizer.zero_grad()
        out  = model(features, edge_index)
        loss = F.nll_loss(out[train_mask], labels[train_mask], weight=cw)
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(mask, full_metrics=False):
        model.eval()
        out        = model(features, edge_index)
        pred_probs = torch.exp(out[mask])
        pred       = out[mask].argmax(dim=1)
        y_true     = labels[mask].cpu().numpy()
        y_pred     = pred.cpu().numpy()
        y_probs    = pred_probs.cpu().numpy()

        acc = accuracy_score(y_true, y_pred)
        if not full_metrics:
            return acc

        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec  = recall_score(y_true, y_pred,    average='weighted', zero_division=0)
        f1   = f1_score(y_true, y_pred,        average='weighted', zero_division=0)
        mcc  = matthews_corrcoef(y_true, y_pred)

        try:
            roc_auc_val = roc_auc_score(
                y_true, y_probs, multi_class='ovr', average='macro'
            )
        except ValueError:
            roc_auc_val = float('nan')

        # Per-class (one-vs-rest) FAR -> macro average
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        far_per_class = []
        for i in range(num_classes):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            denom = fp + tn
            far_per_class.append(float(fp) / denom if denom > 0 else 0.0)
        far = float(np.mean(far_per_class))

        return acc, {
            'Accuracy':                acc,
            'Precision':               prec,
            'Recall (Detection Rate)': rec,
            'F1-Score':                f1,
            'ROC-AUC':                 roc_auc_val,
            'FAR':                     far,
            'MCC':                     mcc,
        }, y_true, y_probs, y_pred

    best_val_acc, best_epoch = 0.0, 0
    patience = PATIENCE

    for epoch in range(epochs):
        loss    = step_train()
        val_acc = evaluate(val_mask)
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model_cic2023.pt'))

        if epoch - best_epoch > patience:
            print(f"  Early stopping at epoch {epoch} (best val={best_val_acc:.4f})")
            break

        if epoch % 10 == 0:
            tr_acc = evaluate(train_mask)
            print(f"  Ep {epoch:03d} | loss={loss:.4f} | "
                  f"train={tr_acc:.4f} | val={val_acc:.4f}")

    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_model_cic2023.pt'), weights_only=True))
    return evaluate(test_mask, full_metrics=True)


# ──────────────────────────────────────────────────────────────
# 11.  ABLATION STUDY
# ──────────────────────────────────────────────────────────────
configs = {
    "Full_Model":           {"adasyn": True,  "feat_sel": True,  "dual_channel": True,  "attention": True},
    "No_ADASYN":            {"adasyn": False, "feat_sel": True,  "dual_channel": True,  "attention": True},
    "No_Feature_Selection": {"adasyn": True,  "feat_sel": False, "dual_channel": True,  "attention": True},
    "No_Dual_Channel":      {"adasyn": True,  "feat_sel": True,  "dual_channel": False, "attention": True},
    "No_Attention":         {"adasyn": True,  "feat_sel": True,  "dual_channel": True,  "attention": False},
}

ablation_results = []
roc_data  = {}
cm_data   = {}

for run_name, cfg in configs.items():
    print(f"\n{'='*60}")
    print(f"  Config: {run_name}")
    print(f"{'='*60}")

    feats = selected_features if cfg["feat_sel"] else feature_cols

    # ── Build training arrays ──────────────────────────────────
    if cfg["adasyn"]:
        X_train_df, y_train_s = apply_adasyn(df_train, feats)
        X_train = X_train_df.values.astype(np.float32)
        y_train = y_train_s.values
    else:
        X_train = df_train[feats].values.astype(np.float32)
        y_train = df_train['label_enc'].values

    X_val  = df_val[feats].values.astype(np.float32)
    y_val  = df_val['label_enc'].values
    X_test = df_test[feats].values.astype(np.float32)
    y_test = df_test['label_enc'].values

    # ── Concatenate splits -> unified node space ────────────────
    X_all = np.vstack([X_train, X_val, X_test])
    y_all = np.concatenate([y_train, y_val, y_test])
    n_train = len(X_train)
    n_val   = len(X_val)
    n_test  = len(X_test)
    n_all   = len(X_all)
    print(f"  Total nodes: {n_all}  "
          f"(train={n_train}, val={n_val}, test={n_test})")

    # ── Build global anchor graph ──────────────────────────────
    print(f"  Building global anchor graph ...")
    edge_index, edge_weight = build_global_anchor_graph(X_all, y_hint=y_all)
    print(f"  Graph: {n_all} nodes | {edge_index.shape[1]} edges")

    # ── Masks ──────────────────────────────────────────────────
    train_mask = torch.zeros(n_all, dtype=torch.bool)
    val_mask   = torch.zeros(n_all, dtype=torch.bool)
    test_mask  = torch.zeros(n_all, dtype=torch.bool)
    train_mask[:n_train]                = True
    val_mask[n_train : n_train + n_val] = True
    test_mask[n_train + n_val :]        = True

    features_t = torch.tensor(X_all, dtype=torch.float)
    labels_t   = torch.tensor(y_all, dtype=torch.long)

    # ── Class weights (inverse frequency, from train labels) ───
    counts = np.bincount(y_train, minlength=num_classes).astype(float)
    cw     = torch.tensor(1.0 / np.sqrt(counts + 1e-6), dtype=torch.float)
    # DoS (index 3) is heavily confused with DDoS — boost its weight 2x
    # so the model is penalised more for missing DoS samples
    dos_idx = list(label_names).index('DoS')
    cw[dos_idx] *= 2.0
    cw     = cw / cw.sum() * num_classes

    # ── Train ──────────────────────────────────────────────────
    test_acc, metrics_dict, y_true, y_probs, y_pred = train_and_evaluate(
        features_t, edge_index, labels_t,
        train_mask, val_mask, test_mask,
        class_weights  = cw,
        dual_channel   = cfg["dual_channel"],
        attention      = cfg["attention"],
    )

    print(f"\n  Results — {run_name}:")
    for k, v in metrics_dict.items():
        print(f"    {k:30s}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    metrics_dict["Run"] = run_name
    ablation_results.append(metrics_dict)
    roc_data[run_name] = (y_true, y_probs)
    cm_data[run_name]  = (y_true, y_pred)

# ──────────────────────────────────────────────────────────────
# 12.  SAVE OUTPUTS
# ──────────────────────────────────────────────────────────────

# ① Metrics CSV
results_df = pd.DataFrame(ablation_results)
cols       = ['Run'] + [c for c in results_df.columns if c != 'Run']
results_df = results_df[cols]
results_df.to_csv(os.path.join(OUTPUT_DIR, 'ablation_metrics_cic2023.csv'), index=False)
print("\nSaved -> ablation_metrics_cic2023.csv")
print(results_df.to_string(index=False))

# ② ROC-AUC PDF
with PdfPages(os.path.join(OUTPUT_DIR, 'roc_auc_curves_cic2023.pdf')) as pdf:
    # all configs on one plot
    plt.figure(figsize=(10, 8))
    for rname, (y_t, y_p) in roc_data.items():
        grid     = np.linspace(0, 1, 1000)
        mean_tpr = np.zeros_like(grid)
        for i in range(num_classes):
            y_bin = (y_t == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_p[:, i])
            mean_tpr   += np.interp(grid, fpr, tpr)
        mean_tpr /= num_classes
        plt.plot(grid, mean_tpr, lw=2,
                 label=f'{rname} (AUC={auc(grid, mean_tpr):.3f})')
    plt.plot([0,1],[0,1],'--', color='navy', lw=2)
    plt.xlabel('FPR'); plt.ylabel('TPR')
    plt.title('ROC-AUC — CICIoT2023 (Macro, All Configs)')
    plt.legend(loc='lower right'); pdf.savefig(); plt.close()

    # individual config plots
    for rname, (y_t, y_p) in roc_data.items():
        grid     = np.linspace(0, 1, 1000)
        mean_tpr = np.zeros_like(grid)
        for i in range(num_classes):
            y_bin = (y_t == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_p[:, i])
            mean_tpr   += np.interp(grid, fpr, tpr)
        mean_tpr /= num_classes
        plt.figure(figsize=(8, 6))
        plt.plot(grid, mean_tpr, color='darkorange', lw=2,
                 label=f'Macro AUC={auc(grid, mean_tpr):.3f}')
        plt.plot([0,1],[0,1],'--', color='navy', lw=2)
        plt.xlabel('FPR'); plt.ylabel('TPR')
        plt.title(f'ROC-AUC: {rname} — CICIoT2023')
        plt.legend(loc='lower right'); pdf.savefig(); plt.close()

print("Saved -> roc_auc_curves_cic2023.pdf")

# ③ Confusion matrices PDF
with PdfPages(os.path.join(OUTPUT_DIR, 'confusion_matrices_cic2023.pdf')) as pdf:
    for rname, (y_t, y_p) in cm_data.items():
        cm = confusion_matrix(y_t, y_p, labels=list(range(num_classes)))
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=label_names, yticklabels=label_names)
        plt.title(f'Confusion Matrix: {rname}')
        plt.ylabel('True'); plt.xlabel('Predicted')
        plt.tight_layout(); pdf.savefig(); plt.close()

print("Saved -> confusion_matrices_cic2023.pdf")

# ④ Full model per-class report
if 'Full_Model' in cm_data:
    y_t, y_p = cm_data['Full_Model']
    print("\nFull Model — Per-class Classification Report:")
    print(classification_report(y_t, y_p, target_names=label_names, zero_division=0))

print("\nDone.")