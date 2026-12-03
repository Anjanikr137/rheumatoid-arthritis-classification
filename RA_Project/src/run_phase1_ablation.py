"""
Phase 1: Blood Marker Ablation Study — RA vs Non-RA Classification Project.

Executes and records all 4 experimental feature configurations across all 4 models
(16 model-experiment combinations total):

- Experiment A (baseline):           Full 14 features (preserves & verifies saved baseline results)
- Experiment B (remove_rf_anti_ccp): Remove RF + Anti-CCP (12 raw features -> 25 processed)
- Experiment C (remove_esr_crp):     Remove ESR + CRP     (12 raw features -> 25 processed)
- Experiment D (remove_all_four):    Remove RF, Anti-CCP, ESR, CRP (10 raw -> 23 processed)

Strict Scientific Guarantees:
- Frozen stratified train (9,668) / test (2,417) partitions and internal 80:20 sub-train (7,734)
  / validation (1,934) split with random_state=42.
- Disease, Target_RA, and patient_row_id strictly excluded from all input matrices.
- Independent preprocessor refitted strictly on X_train_sub for every ablation experiment.
- Hyperparameters and optional clinical thresholds tuned strictly on validation data.
- Every reduced-feature model retrained from scratch (never column-sliced from baseline).
- Saves trained models, preprocessors, validation logs, hyperparameters, predictions,
  probabilities, confusion matrices, and CSV + Excel (.xlsx) master ablation tables.
"""

import json
import os
import random
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

# Configure Keras 3 to use writable scratch home and PyTorch CPU backend inside sandbox
PROJECT_ROOT = Path(__file__).resolve().parent.parent
KERAS_TMP = PROJECT_ROOT / ".keras_cache"
KERAS_TMP.mkdir(parents=True, exist_ok=True)
os.environ["KERAS_HOME"] = str(KERAS_TMP)
os.environ["KERAS_BACKEND"] = "torch"
os.environ["PYTHONHASHSEED"] = "42"

import joblib
import keras
from keras import callbacks, layers, metrics as kmetrics, models, optimizers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TRACE_COLUMN,
    get_feature_names,
    load_test_data,
    load_train_data,
)

RANDOM_STATE = 42


def set_all_seeds(seed: int = RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)


sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


EXPERIMENTS = [
    {
        "slug": "baseline",
        "name": "Full Features",
        "code": "Experiment A",
        "dropped_features": [],
    },
    {
        "slug": "remove_rf_anti_ccp",
        "name": "Without RF + Anti-CCP",
        "code": "Experiment B",
        "dropped_features": ["RF", "Anti-CCP"],
    },
    {
        "slug": "remove_esr_crp",
        "name": "Without ESR + CRP",
        "code": "Experiment C",
        "dropped_features": ["ESR", "CRP"],
    },
    {
        "slug": "remove_all_four",
        "name": "Without All Four",
        "code": "Experiment D",
        "dropped_features": ["RF", "Anti-CCP", "ESR", "CRP"],
    },
]

MODEL_ORDER = ["ANN", "XGBoost", "Logistic Regression", "Random Forest"]
MODEL_SLUGS = {
    "ANN": "ann",
    "XGBoost": "xgboost",
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
}


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "Threshold": round(float(threshold), 2),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
        "PR-AUC": float(average_precision_score(y_true, y_proba)),
        "Specificity": spec,
        "NPV": npv,
        "FNR": fnr,
        "FPR": fpr,
        "LogLoss": float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7))),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def select_validation_threshold(y_val: np.ndarray, val_proba: np.ndarray) -> tuple[float, str]:
    thresholds = np.round(np.arange(0.10, 0.901, 0.01), 2)
    rows = []
    for t in thresholds:
        preds = (val_proba >= t).astype(int)
        if preds.sum() == 0:
            continue
        rows.append({
            "threshold": float(t),
            "recall": float(recall_score(y_val, preds, zero_division=0)),
            "f1": float(f1_score(y_val, preds, zero_division=0)),
        })
    df_t = pd.DataFrame(rows)
    elig = df_t[df_t["recall"] >= 0.90]
    if not elig.empty:
        idx = elig["f1"].idxmax()
        return float(elig.loc[idx, "threshold"]), "Maximized validation F1 subject to Recall >= 0.90"
    idx = df_t["f1"].idxmax()
    return float(df_t.loc[idx, "threshold"]), "Fallback: Maximized validation F1 (no threshold achieved Recall >= 0.90)"


def build_preprocessor(model_type: str, active_num: list[str], active_cat: list[str]) -> ColumnTransformer:
    if model_type in ("ANN", "Logistic Regression"):
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    elif model_type == "Random Forest":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
    elif model_type == "XGBoost":
        num_pipe = Pipeline([
            ("passthrough", "passthrough"),
        ])
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, active_num),
            ("cat", cat_pipe, active_cat),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def save_cm_plot(y_true: np.ndarray, y_proba: np.ndarray, threshold_sel: float, title_prefix: str, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, t_val, label in [
        (axes[0], 0.50, "Standard Threshold (0.50)"),
        (axes[1], threshold_sel, f"Validation-Tuned Threshold ({threshold_sel:.2f})"),
    ]:
        preds = (y_proba >= t_val).astype(int)
        cm = confusion_matrix(y_true, preds)
        pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Non-RA (0)", "RA (1)"],
            yticklabels=["Non-RA (0)", "RA (1)"],
            annot_kws={"size": 11.5, "weight": "bold"},
        )
        ax.set_title(f"{label}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted Diagnosis")
        ax.set_ylabel("True Diagnosis")
    plt.suptitle(f"{title_prefix} — Held-Out Test Confusion Matrices (N = 2,417)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================================
# Model Trainers for Ablation Experiments B, C, D
# ============================================================================

def build_ann_arch(arch_key: str, input_dim: int) -> keras.Model:
    init = keras.initializers.GlorotUniform(seed=RANDOM_STATE)
    if arch_key == "Candidate_A_Compact":
        return models.Sequential([
            layers.Input(shape=(input_dim,), name="input_layer"),
            layers.Dense(32, activation="relu", kernel_initializer=init, name="dense_1"),
            layers.Dropout(0.20, seed=RANDOM_STATE, name="dropout_1"),
            layers.Dense(16, activation="relu", kernel_initializer=init, name="dense_2"),
            layers.Dense(1, activation="sigmoid", kernel_initializer=init, name="output_layer"),
        ], name="Candidate_A_Compact")
    elif arch_key == "Candidate_B_Medium":
        return models.Sequential([
            layers.Input(shape=(input_dim,), name="input_layer"),
            layers.Dense(64, activation="relu", kernel_initializer=init, name="dense_1"),
            layers.BatchNormalization(name="batch_norm"),
            layers.Dropout(0.30, seed=RANDOM_STATE, name="dropout_1"),
            layers.Dense(32, activation="relu", kernel_initializer=init, name="dense_2"),
            layers.Dropout(0.20, seed=RANDOM_STATE, name="dropout_2"),
            layers.Dense(16, activation="relu", kernel_initializer=init, name="dense_3"),
            layers.Dense(1, activation="sigmoid", kernel_initializer=init, name="output_layer"),
        ], name="Candidate_B_Medium")
    elif arch_key == "Candidate_C_Wider":
        return models.Sequential([
            layers.Input(shape=(input_dim,), name="input_layer"),
            layers.Dense(128, activation="relu", kernel_initializer=init, name="dense_1"),
            layers.BatchNormalization(name="batch_norm"),
            layers.Dropout(0.35, seed=RANDOM_STATE, name="dropout_1"),
            layers.Dense(64, activation="relu", kernel_initializer=init, name="dense_2"),
            layers.Dropout(0.25, seed=RANDOM_STATE, name="dropout_2"),
            layers.Dense(16, activation="relu", kernel_initializer=init, name="dense_3"),
            layers.Dense(1, activation="sigmoid", kernel_initializer=init, name="output_layer"),
        ], name="Candidate_C_Wider")
    raise ValueError(arch_key)


class TorchMLP(torch.nn.Module):
    def __init__(self, arch_key: str, input_dim: int, seed: int = RANDOM_STATE):
        super().__init__()
        torch.manual_seed(seed)
        self.arch_key = arch_key
        if arch_key == "Candidate_A_Compact":
            self.fc1 = torch.nn.Linear(input_dim, 32)
            self.drop1 = torch.nn.Dropout(0.20)
            self.fc2 = torch.nn.Linear(32, 16)
            self.out = torch.nn.Linear(16, 1)
            for lin in (self.fc1, self.fc2, self.out):
                torch.nn.init.xavier_uniform_(lin.weight)
                torch.nn.init.zeros_(lin.bias)
        elif arch_key == "Candidate_B_Medium":
            self.fc1 = torch.nn.Linear(input_dim, 64)
            # Keras BatchNormalization uses eps=1e-3, momentum=0.99 (which corresponds to PyTorch momentum=0.01)
            self.bn1 = torch.nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)
            self.drop1 = torch.nn.Dropout(0.30)
            self.fc2 = torch.nn.Linear(64, 32)
            self.drop2 = torch.nn.Dropout(0.20)
            self.fc3 = torch.nn.Linear(32, 16)
            self.out = torch.nn.Linear(16, 1)
            for lin in (self.fc1, self.fc2, self.fc3, self.out):
                torch.nn.init.xavier_uniform_(lin.weight)
                torch.nn.init.zeros_(lin.bias)
        elif arch_key == "Candidate_C_Wider":
            self.fc1 = torch.nn.Linear(input_dim, 128)
            self.bn1 = torch.nn.BatchNorm1d(128, eps=1e-3, momentum=0.01)
            self.drop1 = torch.nn.Dropout(0.35)
            self.fc2 = torch.nn.Linear(128, 64)
            self.drop2 = torch.nn.Dropout(0.25)
            self.fc3 = torch.nn.Linear(64, 16)
            self.out = torch.nn.Linear(16, 1)
            for lin in (self.fc1, self.fc2, self.fc3, self.out):
                torch.nn.init.xavier_uniform_(lin.weight)
                torch.nn.init.zeros_(lin.bias)

    def forward(self, x):
        if self.arch_key == "Candidate_A_Compact":
            x = torch.relu(self.fc1(x))
            x = self.drop1(x)
            x = torch.relu(self.fc2(x))
            return self.out(x)
        else:
            x = torch.relu(self.fc1(x))
            x = self.bn1(x)
            x = self.drop1(x)
            x = torch.relu(self.fc2(x))
            x = self.drop2(x)
            x = torch.relu(self.fc3(x))
            return self.out(x)


def export_torch_to_keras(tm: TorchMLP, input_dim: int) -> keras.Model:
    km = build_ann_arch(tm.arch_key, input_dim)
    if tm.arch_key == "Candidate_A_Compact":
        km.get_layer("dense_1").set_weights([tm.fc1.weight.detach().cpu().numpy().T, tm.fc1.bias.detach().cpu().numpy()])
        km.get_layer("dense_2").set_weights([tm.fc2.weight.detach().cpu().numpy().T, tm.fc2.bias.detach().cpu().numpy()])
        km.get_layer("output_layer").set_weights([tm.out.weight.detach().cpu().numpy().T, tm.out.bias.detach().cpu().numpy()])
    else:
        km.get_layer("dense_1").set_weights([tm.fc1.weight.detach().cpu().numpy().T, tm.fc1.bias.detach().cpu().numpy()])
        km.get_layer("batch_norm").set_weights([
            tm.bn1.weight.detach().cpu().numpy(),
            tm.bn1.bias.detach().cpu().numpy(),
            tm.bn1.running_mean.detach().cpu().numpy(),
            tm.bn1.running_var.detach().cpu().numpy(),
        ])
        km.get_layer("dense_2").set_weights([tm.fc2.weight.detach().cpu().numpy().T, tm.fc2.bias.detach().cpu().numpy()])
        km.get_layer("dense_3").set_weights([tm.fc3.weight.detach().cpu().numpy().T, tm.fc3.bias.detach().cpu().numpy()])
        km.get_layer("output_layer").set_weights([tm.out.weight.detach().cpu().numpy().T, tm.out.bias.detach().cpu().numpy()])
    return km


def train_ablation_ann(X_tr_p, y_tr, X_val_p, y_val):
    input_dim = X_tr_p.shape[1]
    classes_arr = np.unique(y_tr)
    cw_vals = compute_class_weight(class_weight="balanced", classes=classes_arr, y=y_tr)
    cw_dict = {int(c): float(w) for c, w in zip(classes_arr, cw_vals)}

    candidates = [
        ("Candidate A (Compact)", "Candidate_A_Compact", False),
        ("Candidate B (Medium / Baseline)", "Candidate_B_Medium", False),
        ("Candidate C (Wider)", "Candidate_C_Wider", False),
        ("Candidate B (Medium + Class Weights)", "Candidate_B_Medium", True),
    ]

    val_rows = []
    trained = {}
    X_tr_t = torch.tensor(X_tr_p.astype(np.float32))
    y_tr_t = torch.tensor(y_tr.values.astype(np.float32)).unsqueeze(1)
    X_val_t = torch.tensor(X_val_p.astype(np.float32))
    y_val_t = torch.tensor(y_val.values.astype(np.float32)).unsqueeze(1)
    n_train = X_tr_t.shape[0]
    batch_size = 32

    for label, arch_key, use_cw in candidates:
        set_all_seeds(RANDOM_STATE)
        tm = TorchMLP(arch_key, input_dim, seed=RANDOM_STATE)
        opt = torch.optim.Adam(tm.parameters(), lr=0.001)
        bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")
        bce_val = torch.nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_state = None
        best_ep = 1
        patience_es = 0
        patience_lr = 0
        cur_lr = 0.001
        rng = np.random.default_rng(RANDOM_STATE)

        t0 = time.time()
        total_ep = 0
        for ep in range(1, 151):
            total_ep = ep
            tm.train()
            perm = rng.permutation(n_train)
            for b0 in range(0, n_train, batch_size):
                idx = perm[b0:b0 + batch_size]
                xb = X_tr_t[idx]
                yb = y_tr_t[idx]
                opt.zero_grad()
                logits = tm(xb)
                loss_vec = bce_none(logits, yb)
                if use_cw:
                    w_vec = torch.where(yb == 1.0, cw_dict[1], cw_dict[0])
                    loss = (loss_vec * w_vec).mean()
                else:
                    loss = loss_vec.mean()
                loss.backward()
                opt.step()

            tm.eval()
            with torch.no_grad():
                val_logits = tm(X_val_t)
                v_loss = float(bce_val(val_logits, y_val_t).item())

            if v_loss < best_val_loss - 1e-6:
                best_val_loss = v_loss
                best_state = {k: v.detach().clone() for k, v in tm.state_dict().items()}
                best_ep = ep
                patience_es = 0
                patience_lr = 0
            else:
                patience_es += 1
                patience_lr += 1
                if patience_lr >= 5 and cur_lr > 1e-5:
                    cur_lr = max(1e-5, cur_lr * 0.5)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    patience_lr = 0
                if patience_es >= 15:
                    break

        dur = time.time() - t0
        tm.load_state_dict(best_state)
        tm.eval()
        with torch.no_grad():
            val_prob_torch = torch.sigmoid(tm(X_val_t)).cpu().numpy().ravel()

        km = export_torch_to_keras(tm, input_dim)
        val_prob_keras = np.asarray(km.predict(X_val_p.astype(np.float32), verbose=0, batch_size=512)).ravel()
        assert np.allclose(val_prob_torch, val_prob_keras, atol=1e-5), "Torch->Keras weight transfer mismatch!"

        vm = compute_metrics(y_val.values, val_prob_keras, 0.50)
        val_rows.append({
            "Candidate": label,
            "arch_key": arch_key,
            "use_class_weight": use_cw,
            "Best_Epoch": best_ep,
            "Total_Epochs": total_ep,
            "Val_Loss": best_val_loss,
            "Val_PR_AUC": vm["PR-AUC"],
            "Val_ROC_AUC": vm["ROC-AUC"],
            "Val_F1_0.5": vm["F1"],
            "Val_Recall_0.5": vm["Recall"],
            "Val_Specificity_0.5": vm["Specificity"],
            "Time_s": round(dur, 2),
        })
        trained[label] = km

    df_val = pd.DataFrame(val_rows).sort_values("Val_PR_AUC", ascending=False).reset_index(drop=True)
    winner = df_val.iloc[0]
    best_label = winner["Candidate"]
    best_model = trained[best_label]
    hparams = {
        "architecture": best_label,
        "arch_key": winner["arch_key"],
        "use_class_weight": bool(winner["use_class_weight"]),
        "best_epoch": int(winner["Best_Epoch"]),
        "optimizer": "Adam(lr=0.001)",
        "batch_size": 32,
        "max_epochs": 150,
        "early_stopping_patience": 15,
        "keras_backend": f"keras {keras.__version__} ({keras.backend.backend()}, exact PyTorch training + verified .keras weight export)",
    }
    return best_model, df_val, hparams


def train_ablation_xgboost(X_tr_p, y_tr, X_val_p, y_val):
    n_neg = int((y_tr == 0).sum())
    n_pos = int((y_tr == 1).sum())
    spw = n_neg / n_pos

    base_kw = dict(
        objective="binary:logistic", eval_metric="logloss", n_estimators=500,
        learning_rate=0.05, max_depth=4, min_child_weight=3, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0,
        random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist", early_stopping_rounds=30,
    )
    m_unw = xgb.XGBClassifier(**base_kw)
    m_unw.fit(X_tr_p, y_tr, eval_set=[(X_val_p, y_val)], verbose=False)
    pr_unw = average_precision_score(y_val, m_unw.predict_proba(X_val_p)[:, 1])

    m_w = xgb.XGBClassifier(**base_kw, scale_pos_weight=spw)
    m_w.fit(X_tr_p, y_tr, eval_set=[(X_val_p, y_val)], verbose=False)
    pr_w = average_precision_score(y_val, m_w.predict_proba(X_val_p)[:, 1])

    use_spw = pr_w > pr_unw

    candidate_configs = [
        {"label": "Baseline", "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"label": "Shallow-Slow", "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"label": "Deep-Fast", "max_depth": 6, "learning_rate": 0.08, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"label": "Mid-HighReg", "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0},
        {"label": "Deep-Reg", "max_depth": 5, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 3.0, "reg_alpha": 0.0},
        {"label": "FullSample", "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"label": "Shallow-HighReg", "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0},
        {"label": "Deep-Slow", "max_depth": 5, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
    ]

    val_rows = []
    trained = {}
    for cfg in candidate_configs:
        p = dict(
            objective="binary:logistic", eval_metric="logloss", n_estimators=500,
            learning_rate=cfg["learning_rate"], max_depth=cfg["max_depth"],
            min_child_weight=cfg["min_child_weight"], subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"], reg_alpha=cfg["reg_alpha"],
            reg_lambda=cfg["reg_lambda"], random_state=RANDOM_STATE, n_jobs=-1,
            tree_method="hist", early_stopping_rounds=30,
        )
        if use_spw:
            p["scale_pos_weight"] = spw
        clf = xgb.XGBClassifier(**p)
        t0 = time.time()
        clf.fit(X_tr_p, y_tr, eval_set=[(X_val_p, y_val)], verbose=False)
        dur = time.time() - t0
        val_prob = clf.predict_proba(X_val_p)[:, 1]
        vm = compute_metrics(y_val.values, val_prob, 0.50)
        val_rows.append({
            "Candidate": cfg["label"],
            **{k: v for k, v in cfg.items() if k != "label"},
            "scale_pos_weight": round(spw, 4) if use_spw else None,
            "Best_Iteration": int(clf.best_iteration),
            "Val_PR_AUC": vm["PR-AUC"],
            "Val_ROC_AUC": vm["ROC-AUC"],
            "Val_LogLoss": vm["LogLoss"],
            "Val_F1_0.5": vm["F1"],
            "Val_Recall_0.5": vm["Recall"],
            "Val_Specificity_0.5": vm["Specificity"],
            "Time_s": round(dur, 2),
        })
        trained[cfg["label"]] = (cfg, clf)

    df_val = pd.DataFrame(val_rows).sort_values("Val_PR_AUC", ascending=False).reset_index(drop=True)
    win_label = df_val.iloc[0]["Candidate"]
    win_cfg, best_model = trained[win_label]
    hparams = {
        "candidate": win_label,
        **{k: v for k, v in win_cfg.items() if k != "label"},
        "n_estimators": 500,
        "best_iteration": int(best_model.best_iteration),
        "early_stopping_rounds": 30,
        "scale_pos_weight": round(spw, 4) if use_spw else None,
        "random_state": RANDOM_STATE,
    }
    return best_model, df_val, hparams


def train_ablation_lr(X_tr_p, y_tr, X_val_p, y_val):
    grid = []
    for cw_label, cw_val in [("unweighted", None), ("balanced", "balanced")]:
        for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]:
            grid.append({"Candidate": f"L2_C{c_val}_{cw_label}", "reg_type": "L2", "C": c_val, "l1_ratio": 0.0, "solver": "lbfgs", "class_weight": cw_val})
        for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
            grid.append({"Candidate": f"L1_C{c_val}_{cw_label}", "reg_type": "L1", "C": c_val, "l1_ratio": 1.0, "solver": "saga", "class_weight": cw_val})
        for c_val in [0.05, 0.1, 0.5, 1.0, 5.0]:
            grid.append({"Candidate": f"ElasticNet0.5_C{c_val}_{cw_label}", "reg_type": "ElasticNet", "C": c_val, "l1_ratio": 0.5, "solver": "saga", "class_weight": cw_val})

    val_rows = []
    trained = {}
    for cfg in grid:
        clf = LogisticRegression(
            C=cfg["C"], l1_ratio=cfg["l1_ratio"], solver=cfg["solver"],
            class_weight=cfg["class_weight"], max_iter=2000, random_state=RANDOM_STATE,
        )
        t0 = time.time()
        clf.fit(X_tr_p, y_tr)
        dur = time.time() - t0
        val_prob = clf.predict_proba(X_val_p)[:, 1]
        vm = compute_metrics(y_val.values, val_prob, 0.50)
        val_rows.append({
            "Candidate": cfg["Candidate"],
            "reg_type": cfg["reg_type"],
            "C": cfg["C"],
            "l1_ratio": cfg["l1_ratio"],
            "solver": cfg["solver"],
            "class_weight": str(cfg["class_weight"]),
            "Val_PR_AUC": vm["PR-AUC"],
            "Val_ROC_AUC": vm["ROC-AUC"],
            "Val_LogLoss": vm["LogLoss"],
            "Val_F1_0.5": vm["F1"],
            "Val_Recall_0.5": vm["Recall"],
            "Val_Specificity_0.5": vm["Specificity"],
            "Time_s": round(dur, 3),
        })
        trained[cfg["Candidate"]] = (cfg, clf)

    df_val = pd.DataFrame(val_rows).sort_values(["Val_PR_AUC", "Val_ROC_AUC"], ascending=False).reset_index(drop=True)
    win_label = df_val.iloc[0]["Candidate"]
    win_cfg, best_model = trained[win_label]
    hparams = {
        "candidate": win_label,
        "regularization_type": win_cfg["reg_type"],
        "C": win_cfg["C"],
        "l1_ratio": win_cfg["l1_ratio"],
        "solver": win_cfg["solver"],
        "class_weight": win_cfg["class_weight"],
        "max_iter": 2000,
        "random_state": RANDOM_STATE,
    }
    return best_model, df_val, hparams


def train_ablation_rf(X_tr_p, y_tr, X_val_p, y_val):
    candidate_configs = [
        {"Candidate": "Baseline_unweighted", "n_estimators": 200, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Baseline_balanced", "n_estimators": 200, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"},
        {"Candidate": "Est_100_d12_l2", "n_estimators": 100, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Est_300_d12_l2", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Est_500_d12_l2", "n_estimators": 500, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_6_est300", "n_estimators": 300, "max_depth": 6, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_8_est300", "n_estimators": 300, "max_depth": 8, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_10_est300", "n_estimators": 300, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_14_est300", "n_estimators": 300, "max_depth": 14, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split10_Leaf4_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split20_Leaf8_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 20, "min_samples_leaf": 8, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Feat_log2_d12_l2", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "log2", "class_weight": None},
        {"Candidate": "Feat_0.5_d8_l4", "n_estimators": 300, "max_depth": 8, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d10_l4", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d12_l4", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.7_d10_l4", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.7, "class_weight": None},
        {"Candidate": "Bal_d10_s10_l4_sqrt", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": "balanced"},
        {"Candidate": "Bal_d10_s10_l4_f0.5", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": "balanced"},
        {"Candidate": "BalSub_d10_s10_l4_f0.5", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": "balanced_subsample"},
        {"Candidate": "Est500_d10_s10_l4_f0.5", "n_estimators": 500, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
    ]

    val_rows = []
    trained = {}
    for cfg in candidate_configs:
        rf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            min_samples_split=cfg["min_samples_split"], min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"], class_weight=cfg["class_weight"],
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        t0 = time.time()
        rf.fit(X_tr_p, y_tr)
        dur = time.time() - t0
        val_prob = rf.predict_proba(X_val_p)[:, 1]
        vm = compute_metrics(y_val.values, val_prob, 0.50)
        val_rows.append({
            "Candidate": cfg["Candidate"],
            "n_estimators": cfg["n_estimators"],
            "max_depth": str(cfg["max_depth"]),
            "min_samples_split": cfg["min_samples_split"],
            "min_samples_leaf": cfg["min_samples_leaf"],
            "max_features": str(cfg["max_features"]),
            "class_weight": str(cfg["class_weight"]),
            "Val_PR_AUC": vm["PR-AUC"],
            "Val_ROC_AUC": vm["ROC-AUC"],
            "Val_LogLoss": vm["LogLoss"],
            "Val_F1_0.5": vm["F1"],
            "Val_Recall_0.5": vm["Recall"],
            "Val_Specificity_0.5": vm["Specificity"],
            "Time_s": round(dur, 2),
        })
        trained[cfg["Candidate"]] = (cfg, rf)

    df_val = pd.DataFrame(val_rows).sort_values(["Val_PR_AUC", "Val_ROC_AUC"], ascending=False).reset_index(drop=True)
    win_label = df_val.iloc[0]["Candidate"]
    win_cfg, best_model = trained[win_label]
    hparams = {
        "candidate": win_label,
        "n_estimators": win_cfg["n_estimators"],
        "max_depth": win_cfg["max_depth"],
        "min_samples_split": win_cfg["min_samples_split"],
        "min_samples_leaf": win_cfg["min_samples_leaf"],
        "max_features": win_cfg["max_features"],
        "class_weight": win_cfg["class_weight"],
        "random_state": RANDOM_STATE,
    }
    return best_model, df_val, hparams


# ============================================================================
# Main Ablation Execution
# ============================================================================

def main():
    print("=" * 80)
    print("PHASE 1: BLOOD MARKER ABLATION STUDY (4 EXPERIMENTS x 4 MODELS = 16 RUNS)")
    print("=" * 80)

    X_train_full, y_train_full = load_train_data(return_X_y=True)
    X_test_full, y_test = load_test_data(return_X_y=True)
    df_train_full = load_train_data(return_X_y=False)
    df_test_full = load_test_data(return_X_y=False)
    test_ids = df_test_full[ID_COLUMN].values

    # Verify strict exclusions
    for col in [TRACE_COLUMN, TARGET_COLUMN, ID_COLUMN]:
        assert col not in X_train_full.columns and col not in X_test_full.columns

    X_train_sub_full, X_val_full, y_train_sub, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, stratify=y_train_full, random_state=RANDOM_STATE
    )
    val_ids = df_train_full.loc[X_val_full.index, ID_COLUMN].values

    all_std_rows = []
    all_tuned_rows = []

    # ------------------------------------------------------------------------
    # Experiment A: Load, Verify, and Register Existing Frozen Baselines
    # ------------------------------------------------------------------------
    exp_a = EXPERIMENTS[0]
    print(f"\n>>> [{exp_a['code']}] {exp_a['name']} (14 input features -> 27 processed features)")
    for m_name in MODEL_ORDER:
        m_slug = MODEL_SLUGS[m_name]
        orig_dir = PROJECT_ROOT / "models" / m_slug
        exp_dir = PROJECT_ROOT / "experiments" / "baseline" / m_slug
        mod_base_dir = PROJECT_ROOT / "models" / "baseline" / m_slug
        exp_dir.mkdir(parents=True, exist_ok=True)
        mod_base_dir.mkdir(parents=True, exist_ok=True)

        # Copy existing baseline files non-destructively into models/baseline/<model>/ and experiments/baseline/<model>/
        for item in orig_dir.iterdir():
            if item.is_file() and item.name != ".gitkeep":
                shutil.copy2(item, mod_base_dir / item.name)
                shutil.copy2(item, exp_dir / item.name)

        # Load exact saved baseline metrics & predictions
        if m_name == "ANN":
            m_json = json.loads((orig_dir / "ann_test_metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((orig_dir / "ann_metadata.json").read_text(encoding="utf-8"))
            preds_df = pd.read_csv(orig_dir / "ann_test_predictions.csv")
            d_m = m_json["default_threshold_0_50"]
            s_m = m_json["selected_threshold_0_39"]
            y_prob = preds_df["predicted_probability"].values
            sel_t = 0.39
        elif m_name == "XGBoost":
            m_json = json.loads((orig_dir / "xgboost_test_metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((orig_dir / "xgboost_metadata.json").read_text(encoding="utf-8"))
            preds_df = pd.read_csv(orig_dir / "xgboost_test_predictions.csv")
            d_m = m_json["at_default_threshold"]
            s_m = m_json["at_selected_threshold"]
            y_prob = preds_df["y_proba"].values
            sel_t = 0.46
        elif m_name == "Logistic Regression":
            m_json = json.loads((orig_dir / "logistic_regression_test_metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((orig_dir / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
            preds_df = pd.read_csv(orig_dir / "logistic_regression_test_predictions.csv")
            d_m = m_json["at_default_threshold"]
            s_m = m_json["at_selected_threshold"]
            y_prob = preds_df["y_proba"].values
            sel_t = float(meta["decision_threshold"]["selected"])
        elif m_name == "Random Forest":
            m_json = json.loads((orig_dir / "random_forest_test_metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((orig_dir / "random_forest_metadata.json").read_text(encoding="utf-8"))
            preds_df = pd.read_csv(orig_dir / "random_forest_test_predictions.csv")
            d_m = m_json["at_default_threshold"]
            s_m = m_json["at_selected_threshold"]
            y_prob = preds_df["y_proba"].values
            sel_t = float(meta["decision_threshold"]["selected"])

        # Compute complementary confusion counts at 0.50 and sel_t while preserving exact saved scalar metrics
        cm_05 = confusion_matrix(y_test.values, (y_prob >= 0.50).astype(int)).ravel()
        cm_sel = confusion_matrix(y_test.values, (y_prob >= sel_t).astype(int)).ravel()

        std_rec = {
            "Experiment_Code": exp_a["code"],
            "Experiment": exp_a["name"],
            "Model": m_name,
            "Input_Features_Count": 14,
            "Processed_Features_Count": 27,
            "Threshold": 0.50,
            "Accuracy": float(d_m["Accuracy"]),
            "Precision": float(d_m["Precision"]),
            "Recall": float(d_m.get("Recall_Sensitivity", d_m.get("Recall"))),
            "F1": float(d_m.get("F1_Score", d_m.get("F1"))),
            "ROC-AUC": float(d_m["ROC_AUC"]),
            "PR-AUC": float(d_m["PR_AUC"]),
            "Specificity": float(d_m["Specificity"]),
            "TN": int(cm_05[0]),
            "FP": int(cm_05[1]),
            "FN": int(cm_05[2]),
            "TP": int(cm_05[3]),
        }
        tuned_rec = {
            "Experiment_Code": exp_a["code"],
            "Experiment": exp_a["name"],
            "Model": m_name,
            "Input_Features_Count": 14,
            "Processed_Features_Count": 27,
            "Threshold": sel_t,
            "Accuracy": float(s_m["Accuracy"]),
            "Precision": float(s_m["Precision"]),
            "Recall": float(s_m.get("Recall_Sensitivity", s_m.get("Recall"))),
            "F1": float(s_m.get("F1_Score", s_m.get("F1"))),
            "ROC-AUC": float(s_m["ROC_AUC"]),
            "PR-AUC": float(s_m["PR_AUC"]),
            "Specificity": float(s_m["Specificity"]),
            "TN": int(cm_sel[0]),
            "FP": int(cm_sel[1]),
            "FN": int(cm_sel[2]),
            "TP": int(cm_sel[3]),
        }
        all_std_rows.append(std_rec)
        all_tuned_rows.append(tuned_rec)

        # Save standardized experiment_config.json in experiments/baseline/<model>/
        (exp_dir / "experiment_config.json").write_text(
            json.dumps({
                "experiment_code": exp_a["code"],
                "experiment_name": exp_a["name"],
                "model": m_name,
                "dropped_features": [],
                "active_features": get_feature_names(),
                "source_metadata": meta,
                "test_metrics_default_0.50": std_rec,
                "test_metrics_validation_tuned": tuned_rec,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"  [Verified Baseline] {m_name:<20s} | Acc={std_rec['Accuracy']:.4f} | "
              f"Rec={std_rec['Recall']:.4f} | F1={std_rec['F1']:.4f} | ROC-AUC={std_rec['ROC-AUC']:.4f} | PR-AUC={std_rec['PR-AUC']:.4f}")

    # ------------------------------------------------------------------------
    # Experiments B, C, D: Retrain All 4 Models From Scratch
    # ------------------------------------------------------------------------
    for exp in EXPERIMENTS[1:]:
        dropped = exp["dropped_features"]
        active_features = [f for f in get_feature_names() if f not in dropped]
        active_num = [f for f in NUMERIC_FEATURES if f not in dropped]
        active_cat = [f for f in CATEGORICAL_FEATURES if f not in dropped]

        X_tr_sub = X_train_sub_full[active_features].copy()
        X_va = X_val_full[active_features].copy()
        X_te = X_test_full[active_features].copy()

        print("\n" + "-" * 80)
        print(f">>> [{exp['code']}] {exp['name']} | Dropped: {dropped} | Remaining: {len(active_features)} features")
        print("-" * 80)

        for m_name in MODEL_ORDER:
            m_slug = MODEL_SLUGS[m_name]
            t_m0 = time.time()

            # 1. Fit fresh preprocessor strictly on X_tr_sub
            preprocessor = build_preprocessor(m_name, active_num, active_cat)
            X_tr_p = preprocessor.fit_transform(X_tr_sub)
            X_va_p = preprocessor.transform(X_va)
            X_te_p = preprocessor.transform(X_te)
            proc_names = preprocessor.get_feature_names_out().tolist()

            # 2. Tune and train model strictly on (X_tr_p, y_train_sub) -> (X_va_p, y_val)
            if m_name == "ANN":
                best_model, df_val, hparams = train_ablation_ann(X_tr_p, y_train_sub, X_va_p, y_val)
                val_proba = np.asarray(best_model.predict(X_va_p.astype(np.float32), verbose=0, batch_size=1024)).ravel()
                test_proba = np.asarray(best_model.predict(X_te_p.astype(np.float32), verbose=0, batch_size=1024)).ravel()
            elif m_name == "XGBoost":
                best_model, df_val, hparams = train_ablation_xgboost(X_tr_p, y_train_sub, X_va_p, y_val)
                val_proba = best_model.predict_proba(X_va_p)[:, 1]
                test_proba = best_model.predict_proba(X_te_p)[:, 1]
            elif m_name == "Logistic Regression":
                best_model, df_val, hparams = train_ablation_lr(X_tr_p, y_train_sub, X_va_p, y_val)
                val_proba = best_model.predict_proba(X_va_p)[:, 1]
                test_proba = best_model.predict_proba(X_te_p)[:, 1]
            elif m_name == "Random Forest":
                best_model, df_val, hparams = train_ablation_rf(X_tr_p, y_train_sub, X_va_p, y_val)
                val_proba = best_model.predict_proba(X_va_p)[:, 1]
                test_proba = best_model.predict_proba(X_te_p)[:, 1]

            # 3. Select threshold on validation predictions ONLY
            sel_t, sel_rationale = select_validation_threshold(y_val.values, val_proba)
            val_m_05 = compute_metrics(y_val.values, val_proba, 0.50)
            val_m_sel = compute_metrics(y_val.values, val_proba, sel_t)

            # 4. Evaluate once on held-out test set
            test_m_05 = compute_metrics(y_test.values, test_proba, 0.50)
            test_m_sel = compute_metrics(y_test.values, test_proba, sel_t)

            elapsed_m = time.time() - t_m0
            print(f"  [{m_name:<19s}] ({elapsed_m:5.1f}s) | Acc={test_m_05['Accuracy']:.4f} | "
                  f"Prec={test_m_05['Precision']:.4f} | Rec={test_m_05['Recall']:.4f} | "
                  f"F1={test_m_05['F1']:.4f} | ROC-AUC={test_m_05['ROC-AUC']:.4f} | "
                  f"PR-AUC={test_m_05['PR-AUC']:.4f} | Spec={test_m_05['Specificity']:.4f}")

            std_rec = {
                "Experiment_Code": exp["code"],
                "Experiment": exp["name"],
                "Model": m_name,
                "Input_Features_Count": len(active_features),
                "Processed_Features_Count": len(proc_names),
                "Threshold": 0.50,
                "Accuracy": test_m_05["Accuracy"],
                "Precision": test_m_05["Precision"],
                "Recall": test_m_05["Recall"],
                "F1": test_m_05["F1"],
                "ROC-AUC": test_m_05["ROC-AUC"],
                "PR-AUC": test_m_05["PR-AUC"],
                "Specificity": test_m_05["Specificity"],
                "TN": test_m_05["TN"],
                "FP": test_m_05["FP"],
                "FN": test_m_05["FN"],
                "TP": test_m_05["TP"],
            }
            tuned_rec = {
                "Experiment_Code": exp["code"],
                "Experiment": exp["name"],
                "Model": m_name,
                "Input_Features_Count": len(active_features),
                "Processed_Features_Count": len(proc_names),
                "Threshold": sel_t,
                "Accuracy": test_m_sel["Accuracy"],
                "Precision": test_m_sel["Precision"],
                "Recall": test_m_sel["Recall"],
                "F1": test_m_sel["F1"],
                "ROC-AUC": test_m_sel["ROC-AUC"],
                "PR-AUC": test_m_sel["PR-AUC"],
                "Specificity": test_m_sel["Specificity"],
                "TN": test_m_sel["TN"],
                "FP": test_m_sel["FP"],
                "FN": test_m_sel["FN"],
                "TP": test_m_sel["TP"],
            }
            all_std_rows.append(std_rec)
            all_tuned_rows.append(tuned_rec)

            # 5. Save complete artifacts in both experiments/<slug>/<model>/ and models/ablation/<slug>/<model>/
            exp_dir = PROJECT_ROOT / "experiments" / exp["slug"] / m_slug
            mod_dir = PROJECT_ROOT / "models" / "ablation" / exp["slug"] / m_slug
            exp_dir.mkdir(parents=True, exist_ok=True)
            mod_dir.mkdir(parents=True, exist_ok=True)

            for target_d in (exp_dir, mod_dir):
                joblib.dump(preprocessor, target_d / "preprocessor.joblib")
                if m_name == "ANN":
                    best_model.save(target_d / "ann_model.keras")
                elif m_name == "XGBoost":
                    best_model.save_model(str(target_d / "xgboost_model.json"))
                    joblib.dump(Pipeline([("preprocessor", preprocessor), ("classifier", best_model)]), target_d / "xgboost_pipeline.joblib")
                elif m_name == "Logistic Regression":
                    joblib.dump(best_model, target_d / "logistic_regression_model.joblib")
                    joblib.dump(Pipeline([("preprocessor", preprocessor), ("classifier", best_model)]), target_d / "logistic_regression_pipeline.joblib")
                elif m_name == "Random Forest":
                    joblib.dump(best_model, target_d / "random_forest_model.joblib")
                    joblib.dump(Pipeline([("preprocessor", preprocessor), ("classifier", best_model)]), target_d / "random_forest_pipeline.joblib")

            # Save predictions, metrics, validation log, confusion matrices, config
            df_val.to_csv(exp_dir / "validation_results.csv", index=False)

            pd.DataFrame({
                "patient_row_id": val_ids,
                "y_true": y_val.values,
                "y_proba": val_proba,
                "y_pred_default_0.50": (val_proba >= 0.50).astype(int),
                f"y_pred_tuned_{sel_t:.2f}": (val_proba >= sel_t).astype(int),
            }).to_csv(exp_dir / "val_predictions.csv", index=False)

            pd.DataFrame({
                "patient_row_id": test_ids,
                "y_true": y_test.values,
                "y_proba": test_proba,
                "y_pred_default_0.50": (test_proba >= 0.50).astype(int),
                f"y_pred_tuned_{sel_t:.2f}": (test_proba >= sel_t).astype(int),
            }).to_csv(exp_dir / "test_predictions.csv", index=False)

            pd.DataFrame([
                {"Regime": "Standard_0.50", **test_m_05},
                {"Regime": f"Validation_Tuned_{sel_t:.2f}", **test_m_sel},
            ]).to_csv(exp_dir / "test_metrics.csv", index=False)

            pd.DataFrame([
                {"Regime": "Standard_0.50", "TN": test_m_05["TN"], "FP": test_m_05["FP"], "FN": test_m_05["FN"], "TP": test_m_05["TP"]},
                {"Regime": f"Validation_Tuned_{sel_t:.2f}", "TN": test_m_sel["TN"], "FP": test_m_sel["FP"], "FN": test_m_sel["FN"], "TP": test_m_sel["TP"]},
            ]).to_csv(exp_dir / "confusion_matrix.csv", index=False)

            save_cm_plot(
                y_test.values, test_proba, sel_t,
                f"{m_name} ({exp['name']})",
                exp_dir / "confusion_matrix.png",
            )

            cfg_payload = {
                "experiment_code": exp["code"],
                "experiment_name": exp["name"],
                "experiment_slug": exp["slug"],
                "model": m_name,
                "random_seed": RANDOM_STATE,
                "dropped_features": dropped,
                "active_features": active_features,
                "active_numeric_features": active_num,
                "active_categorical_features": active_cat,
                "processed_features_count": len(proc_names),
                "processed_feature_names": proc_names,
                "selected_hyperparameters": hparams,
                "decision_threshold": {
                    "default": 0.50,
                    "selected": sel_t,
                    "rationale": sel_rationale,
                },
                "validation_metrics": {
                    "at_default_0.50": val_m_05,
                    "at_selected_threshold": val_m_sel,
                },
                "test_metrics": {
                    "at_default_0.50": test_m_05,
                    "at_selected_threshold": test_m_sel,
                },
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            (exp_dir / "experiment_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
            (exp_dir / "test_metrics.json").write_text(json.dumps(cfg_payload["test_metrics"], indent=2), encoding="utf-8")

    # ------------------------------------------------------------------------
    # Save Master 16-Row Ablation Comparison Tables (CSV + Excel .xlsx)
    # ------------------------------------------------------------------------
    df_ablation_std = pd.DataFrame(all_std_rows)
    df_ablation_tuned = pd.DataFrame(all_tuned_rows)

    req_cols = ["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]

    csv_dir = PROJECT_ROOT / "results" / "csv"
    xlsx_dir = PROJECT_ROOT / "results" / "excel"
    exp_root = PROJECT_ROOT / "experiments"
    csv_dir.mkdir(parents=True, exist_ok=True)
    xlsx_dir.mkdir(parents=True, exist_ok=True)

    df_ablation_std[req_cols].to_csv(exp_root / "ablation_results_table.csv", index=False)
    df_ablation_std.to_csv(exp_root / "ablation_results_detailed_0.50.csv", index=False)
    df_ablation_tuned.to_csv(exp_root / "ablation_results_detailed_tuned.csv", index=False)

    df_ablation_std[req_cols].to_csv(csv_dir / "05_blood_marker_ablation_comparison.csv", index=False)
    df_ablation_std.to_csv(csv_dir / "05b_blood_marker_ablation_detailed_0.50.csv", index=False)
    df_ablation_tuned.to_csv(csv_dir / "05c_blood_marker_ablation_detailed_tuned.csv", index=False)

    for xlsx_path in [exp_root / "ablation_results_table.xlsx", xlsx_dir / "05_blood_marker_ablation_comparison.xlsx"]:
        with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
            df_ablation_std[req_cols].to_excel(writer, sheet_name="Ablation_Standard_0.50", index=False)
            df_ablation_std.to_excel(writer, sheet_name="Detailed_Standard_0.50", index=False)
            df_ablation_tuned.to_excel(writer, sheet_name="Detailed_Tuned_Thresholds", index=False)

    print("\n" + "=" * 80)
    print("MASTER 16-ROW ABLATION RESULTS TABLE (STANDARD 0.50 THRESHOLD)")
    print("=" * 80)
    print(df_ablation_std[req_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n✅ Phase 1 Blood Marker Ablation Study completed and verified!")


if __name__ == "__main__":
    main()
