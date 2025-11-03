#!/usr/bin/env python3
"""
Federated Learning for Anomaly Detection on UNSW NB15
Single file, minimal dependencies. Includes
1) Binary baselines, CNN and DNN
2) Simple FedAvg for binary labels
3) Multiclass IID and non IID FL baselines with a DNN

Usage examples
--------------
python fl_anomaly_unsw.py binary_cnn --csv UNSW-NB15_1.csv
python fl_anomaly_unsw.py binary_dnn --csv UNSW-NB15_1.csv
python fl_anomaly_unsw.py fedavg_binary --csv UNSW-NB15_1.csv --clients 5 --rounds 20 --local_epochs 5
python fl_anomaly_unsw.py fedavg_multiclass_iid --csv UNSW-NB_new.csv --clients 5 --rounds 10
python fl_anomaly_unsw.py fedavg_multiclass_noniid --csv UNSW-NB_new.csv --clients 10 --rounds 10

Notes
- CSVs must be downloaded separately and provided via --csv
- Categorical columns expected, proto, state, service
- Label column required. For binary, drop attack_cat
"""

import os
import argparse
import random
import numpy as np
import pandas as pd

from typing import List, Tuple, Dict, Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# -------------- Reproducibility --------------

def set_seeds(seed: int = 42):
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# -------------- Data utilities --------------

DROP_COLS_DEFAULT = ['srcip', 'dstip', 'Stime', 'Ltime']
CATEGORICAL_COLS_DEFAULT = ['proto', 'state', 'service']

def read_csv_safely(path: str) -> pd.DataFrame:
    # low_memory False avoids mixed type inference issues
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    return df

def split_numeric_categorical(df: pd.DataFrame,
                              categorical_cols: List[str],
                              label_col: str) -> Tuple[np.ndarray, np.ndarray, OneHotEncoder, StandardScaler]:
    # numerical columns are non categorical and not the label
    numerical_cols = [
        c for c in df.columns
        if c not in categorical_cols + [label_col]
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    # encode categoricals
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    cat_mat = ohe.fit_transform(df[categorical_cols])

    # scale numeric
    num_data = df[numerical_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    scaler = StandardScaler()
    num_mat = scaler.fit_transform(num_data)

    X = np.hstack([num_mat, cat_mat])
    y = df[label_col].values
    return X, y, ohe, scaler

def prepare_binary(df: pd.DataFrame,
                   drop_cols: Optional[List[str]] = None,
                   categorical_cols: Optional[List[str]] = None,
                   label_col: str = 'Label',
                   n_attack: int = 1500,
                   n_normal: int = 1500,
                   seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    drop_cols = drop_cols if drop_cols is not None else (DROP_COLS_DEFAULT + ['attack_cat'])
    categorical_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_COLS_DEFAULT

    # balance classes
    df_attack = df[df[label_col] == 1].sample(n=n_attack, random_state=seed)
    df_normal = df[df[label_col] == 0].sample(n=n_normal, random_state=seed)
    df_bal = pd.concat([df_attack, df_normal]).sample(frac=1, random_state=seed).reset_index(drop=True)

    # drop unwanted
    cols_to_drop = [c for c in drop_cols if c in df_bal.columns]
    df_bal = df_bal.drop(columns=cols_to_drop)

    X, y, _, _ = split_numeric_categorical(df_bal, categorical_cols, label_col)
    y = y.astype(np.float32)
    return X, y

def prepare_multiclass(df: pd.DataFrame,
                       drop_cols: Optional[List[str]] = None,
                       categorical_cols: Optional[List[str]] = None,
                       label_col: str = 'Label',
                       seed: int = 42) -> Tuple[np.ndarray, np.ndarray, LabelEncoder, int]:
    drop_cols = drop_cols if drop_cols is not None else DROP_COLS_DEFAULT
    categorical_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_COLS_DEFAULT

    # drop unwanted
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # encode features
    X, y_raw, _, _ = split_numeric_categorical(df, categorical_cols, label_col)

    # encode labels
    le = LabelEncoder()
    y_int = le.fit_transform(y_raw)
    num_classes = len(le.classes_)

    # one hot targets
    y = np.eye(num_classes, dtype=np.float32)[y_int]
    return X, y, le, num_classes


# -------------- Models --------------

def build_binary_dnn(input_dim: int, lr: float = 1e-4) -> Sequential:
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def build_multiclass_dnn(input_dim: int, num_classes: int, lr: float = 1e-4) -> Sequential:
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_binary_cnn(input_len: int, lr: float = 1e-3) -> Sequential:
    model = Sequential([
        Input(shape=(input_len, 1)),
        Conv1D(32, 3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        Conv1D(64, 3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model


# -------------- Federated utilities --------------

def shard_equal(X: np.ndarray, y: np.ndarray, num_clients: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    size = len(X)
    shard = size // num_clients
    parts = []
    for i in range(num_clients):
        s = i * shard
        e = (i + 1) * shard if i < num_clients - 1 else size
        parts.append((X[s:e], y[s:e]))
    return parts

def noniid_trios_uneven(X: np.ndarray, y_onehot: np.ndarray, num_clients: int = 10,
                        min_size: int = 3000, max_size: int = 5000, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    y_onehot is shape [n, C]. Build clients with 60 percent from three dominant classes
    and 40 percent from remaining classes. Client sizes are uneven in [min_size, max_size].
    """
    rng = np.random.default_rng(seed)
    C = y_onehot.shape[1]
    all_classes = list(range(C))

    # make a rolling window of 3 dominant classes per client
    dominant_map = []
    for i in range(num_clients):
        dominant_map.append([(i + k) % C for k in range(3)])

    y_int = np.argmax(y_onehot, axis=1)
    indices_all = np.arange(len(X))
    clients = []

    for i in range(num_clients):
        dom = set(dominant_map[i])
        client_size = int(rng.integers(min_size, max_size + 1))
        dom_size = int(client_size * 0.6)
        rest_size = client_size - dom_size

        dom_pool = indices_all[np.isin(y_int, list(dom))]
        rest_pool = indices_all[~np.isin(y_int, list(dom))]

        dom_sample = rng.choice(dom_pool, size=dom_size, replace=len(dom_pool) < dom_size)
        rest_sample = rng.choice(rest_pool, size=rest_size, replace=len(rest_pool) < rest_size)
        idx = np.concatenate([dom_sample, rest_sample])

        clients.append((X[idx], y_onehot[idx], len(idx)))
    return clients

def fedavg(weights_list: List[List[np.ndarray]], sample_counts: Optional[List[int]] = None) -> List[np.ndarray]:
    """
    Aggregate a list of weight tensors per client.
    If sample_counts is provided, compute weighted average, else simple mean.
    """
    if sample_counts is None:
        return [np.mean(w, axis=0) for w in zip(*weights_list)]
    else:
        total = float(sum(sample_counts))
        weighted = []
        for tensors in zip(*weights_list):
            # tensors is a list over clients of one layer
            agg = np.zeros_like(tensors[0])
            for t, n in zip(tensors, sample_counts):
                agg += (n / total) * t
            weighted.append(agg)
        return weighted


# -------------- Runners --------------

def run_binary_cnn(args):
    set_seeds(args.seed)
    df = read_csv_safely(args.csv)
    X, y = prepare_binary(df, n_attack=args.n_attack, n_normal=args.n_normal, seed=args.seed)
    # expand dims for Conv1D
    X = np.expand_dims(X, axis=2)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=args.seed)
    model = build_binary_cnn(input_len=X_tr.shape[1], lr=args.lr)
    model.fit(X_tr, y_tr, validation_data=(X_te, y_te),
              epochs=args.epochs, batch_size=args.batch_size, verbose=2)
    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"Binary CNN, test accuracy, {acc:.4f}")

def run_binary_dnn(args):
    set_seeds(args.seed)
    df = read_csv_safely(args.csv)
    X, y = prepare_binary(df, n_attack=args.n_attack, n_normal=args.n_normal, seed=args.seed)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=args.seed)
    model = build_binary_dnn(input_dim=X_tr.shape[1], lr=args.lr)
    model.fit(X_tr, y_tr, validation_data=(X_te, y_te),
              epochs=args.epochs, batch_size=args.batch_size, verbose=2)
    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"Binary DNN, test accuracy, {acc:.4f}")

def run_fedavg_binary(args):
    set_seeds(args.seed)
    df = read_csv_safely(args.csv)
    X, y = prepare_binary(df, n_attack=args.n_attack, n_normal=args.n_normal, seed=args.seed)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=args.seed)
    clients = shard_equal(X_tr, y_tr, args.clients)

    global_model = build_binary_dnn(input_dim=X_tr.shape[1], lr=args.lr)
    global_weights = global_model.get_weights()

    for r in range(1, args.rounds + 1):
        local_weights = []
        sample_counts = []
        for i, (Xc, yc) in enumerate(clients, start=1):
            model = build_binary_dnn(input_dim=X_tr.shape[1], lr=args.lr)
            model.set_weights(global_weights)
            model.fit(Xc, yc, epochs=args.local_epochs, batch_size=args.batch_size, verbose=0)
            local_weights.append(model.get_weights())
            sample_counts.append(len(Xc))

        if args.weighted:
            global_weights = fedavg(local_weights, sample_counts)
        else:
            global_weights = fedavg(local_weights, None)

        global_model.set_weights(global_weights)
        loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
        print(f"Round {r}, global test accuracy, {acc:.4f}")

    loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
    print(f"Final global test accuracy, {acc:.4f}")

def run_fedavg_multiclass_iid(args):
    set_seeds(args.seed)
    df = read_csv_safely(args.csv)
    X, y, le, num_classes = prepare_multiclass(df, label_col='Label', seed=args.seed)

    # stratify on integer labels for balanced split
    y_int = np.argmax(y, axis=1)
    X_tr, X_te, y_tr, y_te, ytr_int, yte_int = train_test_split(
        X, y, y_int, stratify=y_int, test_size=0.2, random_state=args.seed
    )
    clients = shard_equal(X_tr, y_tr, args.clients)

    global_model = build_multiclass_dnn(input_dim=X_tr.shape[1], num_classes=num_classes, lr=args.lr)
    global_weights = global_model.get_weights()

    for r in range(1, args.rounds + 1):
        local_weights = []
        sample_counts = []
        for i, (Xc, yc) in enumerate(clients, start=1):
            model = build_multiclass_dnn(input_dim=X_tr.shape[1], num_classes=num_classes, lr=args.lr)
            model.set_weights(global_weights)
            model.fit(Xc, yc, epochs=args.local_epochs, batch_size=args.batch_size, verbose=0)
            local_weights.append(model.get_weights())
            sample_counts.append(len(Xc))

        if args.weighted:
            global_weights = fedavg(local_weights, sample_counts)
        else:
            global_weights = fedavg(local_weights, None)

        global_model.set_weights(global_weights)
        loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
        print(f"Round {r}, global test accuracy, {acc:.4f}")

    loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
    print(f"Final global test accuracy, {acc:.4f}")

def run_fedavg_multiclass_noniid(args):
    set_seeds(args.seed)
    df = read_csv_safely(args.csv)
    X, y, le, num_classes = prepare_multiclass(df, label_col='Label', seed=args.seed)

    clients = noniid_trios_uneven(X, y, num_clients=args.clients,
                                  min_size=args.min_client, max_size=args.max_client,
                                  seed=args.seed)

    X_te, y_te = X[:8000], y[:8000]  # simple fixed test slice for demonstration
    global_model = build_multiclass_dnn(input_dim=X.shape[1], num_classes=num_classes, lr=args.lr)
    global_weights = global_model.get_weights()

    for r in range(1, args.rounds + 1):
        local_weights = []
        sample_counts = []
        for Xc, yc, n in clients:
            model = build_multiclass_dnn(input_dim=X.shape[1], num_classes=num_classes, lr=args.lr)
            model.set_weights(global_weights)
            model.fit(Xc, yc, epochs=args.local_epochs, batch_size=args.batch_size, verbose=0)
            local_weights.append(model.get_weights())
            sample_counts.append(n)

        if args.weighted:
            global_weights = fedavg(local_weights, sample_counts)
        else:
            global_weights = fedavg(local_weights, None)

        global_model.set_weights(global_weights)
        loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
        print(f"Round {r}, global test accuracy, {acc:.4f}")

    loss, acc = global_model.evaluate(X_te, y_te, verbose=0)
    print(f"Final global test accuracy, {acc:.4f}")


# -------------- CLI --------------

def build_parser():
    p = argparse.ArgumentParser(description="UNSW NB15 baselines and simple FL")
    sub = p.add_subparsers(dest="cmd", required=True)

    # shared
    def add_shared(sp):
        sp.add_argument("--csv", type=str, required=True, help="Path to CSV file")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--batch_size", type=int, default=64)
        sp.add_argument("--epochs", type=int, default=20)
        sp.add_argument("--lr", type=float, default=1e-4)

    # binary CNN
    sp = sub.add_parser("binary_cnn", help="Binary CNN over tabular features")
    add_shared(sp)
    sp.add_argument("--n_attack", type=int, default=1500)
    sp.add_argument("--n_normal", type=int, default=1500)
    sp.set_defaults(func=run_binary_cnn)

    # binary DNN
    sp = sub.add_parser("binary_dnn", help="Binary DNN baseline")
    add_shared(sp)
    sp.add_argument("--n_attack", type=int, default=1500)
    sp.add_argument("--n_normal", type=int, default=1500)
    sp.set_defaults(func=run_binary_dnn)

    # fedavg, binary
    sp = sub.add_parser("fedavg_binary", help="FedAvg, binary labels")
    add_shared(sp)
    sp.add_argument("--clients", type=int, default=5)
    sp.add_argument("--rounds", type=int, default=20)
    sp.add_argument("--local_epochs", type=int, default=5)
    sp.add_argument("--weighted", action="store_true", help="Use weighted FedAvg by client sample counts")
    sp.add_argument("--n_attack", type=int, default=1500)
    sp.add_argument("--n_normal", type=int, default=1500)
    sp.set_defaults(func=run_fedavg_binary)

    # fedavg, multiclass iid
    sp = sub.add_parser("fedavg_multiclass_iid", help="FedAvg, multiclass, IID clients")
    add_shared(sp)
    sp.add_argument("--clients", type=int, default=5)
    sp.add_argument("--rounds", type=int, default=10)
    sp.add_argument("--local_epochs", type=int, default=10)
    sp.add_argument("--weighted", action="store_true")
    sp.set_defaults(func=run_fedavg_multiclass_iid)

    # fedavg, multiclass non iid
    sp = sub.add_parser("fedavg_multiclass_noniid", help="FedAvg, multiclass, non IID clients with uneven sizes")
    add_shared(sp)
    sp.add_argument("--clients", type=int, default=10)
    sp.add_argument("--rounds", type=int, default=10)
    sp.add_argument("--local_epochs", type=int, default=10)
    sp.add_argument("--min_client", type=int, default=3000)
    sp.add_argument("--max_client", type=int, default=5000)
    sp.add_argument("--weighted", action="store_true")
    sp.set_defaults(func=run_fedavg_multiclass_noniid)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
