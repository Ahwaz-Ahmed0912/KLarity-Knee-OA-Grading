"""M-7 (framework): PyTorch MLP with a scikit-learn interface, so it plugs into the same CV and stats code."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from knee_ccp.neural.torch_utils import class_weights, get_device

ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


def make_mlp(d_in, hidden, n_out, activation="relu", dropout=0.0, batch_norm=False) -> nn.Sequential:
    layers, prev = [], d_in
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        if batch_norm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(ACT[activation]())
        if dropout:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


class TorchMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=(256, 128), activation="relu", dropout=0.3, weight_decay=1e-4, batch_norm=True,
                 lr=1e-3, batch_size=128, max_epochs=200, patience=15, device="auto", seed=0):
        self.hidden = hidden
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.batch_norm = batch_norm
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device
        self.seed = seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = np.searchsorted(self.classes_, y)
        K = len(self.classes_)
        dev = get_device(self.device)
        # feature standardisation is fitted here, on this training data only
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        X = (X - self.mu_) / self.sd_
        tr, va = train_test_split(np.arange(len(Y)), test_size=0.1, stratify=Y, random_state=self.seed)
        net = make_mlp(X.shape[1], self.hidden, K, self.activation, self.dropout, self.batch_norm).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = nn.CrossEntropyLoss(weight=class_weights(Y[tr], K).to(dev))
        Xt, Yt = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
        best, best_state, wait = -1.0, None, 0
        self.history_ = {"train_loss": [], "val_loss": [], "val_f1": []}
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.max_epochs):
            net.train()
            perm = torch.tensor(tr)[torch.randperm(len(tr), generator=g)]
            tot = 0.0
            for s in range(0, len(perm), self.batch_size):
                b = perm[s:s + self.batch_size].to(dev)
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = lossf(net(Xt[b]), Yt[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            net.eval()
            with torch.no_grad():
                out = net(Xt[va])
                vl = lossf(out, Yt[va]).item()
                vf = f1_score(Y[va], out.argmax(1).cpu().numpy(), average="macro")
            self.history_["train_loss"].append(tot / len(tr))
            self.history_["val_loss"].append(vl)
            self.history_["val_f1"].append(vf)
            if vf > best:
                best, best_state, wait = vf, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net.cpu().eval()
        return self

    def predict_proba(self, X):
        X = (np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_
        with torch.no_grad():
            return torch.softmax(self.net_(torch.tensor(X)), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
