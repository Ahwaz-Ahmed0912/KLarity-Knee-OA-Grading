"""M-8 CNNs (custom + pretrained ResNet, staged fine-tuning) and M-9 (CNN embeddings -> softmax/KNN/SVM).

Protocol (same splits as every other model):
  * outer-fold CV on the train+val pool -> out-of-fold predictions (CNN and M-9 heads); hyper-parameters fixed
    from configs/models/neural.yaml (full nested CV for CNNs is too costly; stated in the report)
  * final model: train on the published train split, early-stop on the published val split,
    then predict the locked test set and the K4 external set once
  * M-9 heads are always fitted on embeddings of the *training part* only (no label leakage via the CNN)
"""
from __future__ import annotations

import copy
import io
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from knee_ccp.core.config import Config
from knee_ccp.core.utils import log_run, set_seed, write_json
from knee_ccp.data.images import load_cache, load_pool
from knee_ccp.data.splits import load_splits
from knee_ccp.evaluation.metrics import compute_all, mean_sd
from knee_ccp.evaluation.predictions import save_predictions
from knee_ccp.neural.torch_utils import (CoralHead, class_weights, coral_loss, coral_to_proba, get_device,
                                         n_params, safe_split)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ------------------------------------------------------------------------------------------------ data
class XrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None, train: bool, aug: dict, channels: int):
        self.X, self.y, self.train, self.channels = X, y, train, channels
        tf = []
        if train:
            tf = [v2.RandomHorizontalFlip(aug.get("hflip", 0.5)),
                  v2.RandomAffine(degrees=aug.get("rotate_deg", 10),
                                  translate=(aug.get("translate", 0.05),) * 2, scale=tuple(aug.get("scale", (0.9, 1.1)))),
                  v2.ColorJitter(brightness=aug.get("brightness", 0.15), contrast=aug.get("contrast", 0.15))]
        self.tf = v2.Compose(tf) if tf else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).float().div(255).unsqueeze(0)  # (1, H, W)
        if self.tf is not None:
            x = self.tf(x)
        if self.channels == 3:
            x = x.repeat(3, 1, 1)
            x = v2.functional.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
        else:
            x = (x - 0.5) / 0.25
        return x, int(self.y[i]) if self.y is not None else -1


# ---------------------------------------------------------------------------------------------- models
def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    """4 conv blocks (each: 2 x [conv3x3-BN-ReLU] + maxpool), global average pooling, dropout, head.
    Receptive field after 4 blocks at 224 px covers the whole joint space; ~1.2 M parameters."""

    channels_in = 1

    def __init__(self, n_classes: int, channels=(32, 64, 128, 256), dropout=0.4, head="ce"):
        super().__init__()
        blocks, cin = [], 1
        for c in channels:
            blocks.append(_block(cin, c))
            cin = c
        self.body = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head_type = head
        self.head = CoralHead(cin, n_classes) if head == "coral" else nn.Linear(cin, n_classes)
        self.embed_dim = cin

    def features(self, x):
        return self.pool(self.body(x)).flatten(1)

    def forward(self, x):
        return self.head(self.drop(self.features(x)))

    def gradcam_layer(self):
        return self.body[-1][3]  # last conv of the last block


class ResNetClassifier(nn.Module):
    channels_in = 3

    def __init__(self, n_classes: int, arch="resnet18", head="ce", pretrained=True):
        super().__init__()
        import torchvision.models as tvm
        weights = None
        if pretrained:
            weights = {"resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
                       "resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2}[arch]
        try:
            self.backbone = getattr(tvm, arch)(weights=weights)
        except Exception as e:  # offline: no ImageNet weights
            print(f"[warn] could not load pretrained {arch} weights ({e}); training from scratch")
            self.backbone = getattr(tvm, arch)(weights=None)
        dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head_type = head
        self.head = CoralHead(dim, n_classes) if head == "coral" else nn.Linear(dim, n_classes)
        self.embed_dim = dim

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.features(x))

    def set_trainable(self, groups: list[str]) -> None:
        all_ = "all" in groups
        for name, p in self.named_parameters():
            top = name.split(".")[1] if name.startswith("backbone.") else name.split(".")[0]
            p.requires_grad = all_ or top in groups or (name.startswith("head") and "fc" in groups)

    def gradcam_layer(self):
        return self.backbone.layer4[-1]


def build_model(arch: str, n_classes: int, ncfg: dict) -> nn.Module:
    if arch == "custom":
        c = ncfg["cnn_custom"]
        return CustomCNN(n_classes, tuple(c["channels"]), c["dropout"], c.get("head", "ce"))
    c = ncfg["cnn_pretrained"]
    return ResNetClassifier(n_classes, arch, c.get("head", "ce"), pretrained=True)


# -------------------------------------------------------------------------------------------- training
def _logits_to_proba(model, logits):
    return coral_to_proba(logits) if model.head_type == "coral" else torch.softmax(logits, 1)


@torch.no_grad()
def predict_proba(model, X, device, batch_size=128, channels=None) -> np.ndarray:
    model.eval().to(device)
    dl = DataLoader(XrayDataset(X, None, False, {}, channels or model.channels_in), batch_size=batch_size)
    out = []
    for x, _ in dl:
        out.append(_logits_to_proba(model, model(x.to(device))).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embeddings(model, X, device, batch_size=128) -> np.ndarray:
    model.eval().to(device)
    dl = DataLoader(XrayDataset(X, None, False, {}, model.channels_in), batch_size=batch_size)
    return np.concatenate([model.features(x.to(device)).float().cpu().numpy() for x, _ in dl])


def _stages(arch: str, ncfg: dict, epoch_scale: float):
    if arch == "custom":
        c = ncfg["cnn_custom"]
        return [{"name": "full", "unfreeze": ["all"], "epochs": max(1, int(c["max_epochs"] * epoch_scale)),
                 "lr": c["lr"]}], c
    c = ncfg["cnn_pretrained"]
    return [{**s, "epochs": max(1, int(s["epochs"] * epoch_scale))} for s in c["stages"]], c


def train_model(arch, Xtr, ytr, Xva, yva, cfg: Config, epoch_scale: float = 1.0, log_prefix: str = ""):
    K = cfg.n_classes
    device = get_device(cfg.get("project.compute.device", "auto"))
    model = build_model(arch, K, cfg.neural).to(device)
    stages, c = _stages(arch, cfg.neural, epoch_scale)
    aug = cfg.neural["augmentation"]
    nw = int(cfg.get("project.compute.num_workers", 0))
    dl_tr = DataLoader(XrayDataset(Xtr, ytr, True, aug, model.channels_in), batch_size=c["batch_size"],
                       shuffle=True, num_workers=nw, persistent_workers=nw > 0, drop_last=len(Xtr) > c["batch_size"],
                       pin_memory=device.type == "cuda")
    w = class_weights(ytr, K).to(device)
    ce = nn.CrossEntropyLoss(weight=w)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1, best_state, history = -1.0, None, []
    for st in stages:
        if hasattr(model, "set_trainable"):
            model.set_trainable(st["unfreeze"])
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=c.get("weight_decay", 1e-4))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=st["epochs"])
        wait = 0
        for ep in range(st["epochs"]):
            model.train()
            tot, n = 0.0, 0
            for x, y in dl_tr:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = coral_loss(logits.float(), y, K, w) if model.head_type == "coral" else ce(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(y)
                n += len(y)
            sched.step()
            pv = predict_proba(model, Xva, device)
            vf = f1_score(yva, pv.argmax(1), average="macro")
            vloss = float(-np.log(np.clip(pv[np.arange(len(yva)), yva], 1e-9, None)).mean())
            history.append({"stage": st["name"], "epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss,
                            "val_f1": vf})
            print(f"  {log_prefix}[{arch}:{st['name']}] ep {ep:02d} train {tot / max(n, 1):.4f} "
                  f"val_loss {vloss:.4f} val_f1 {vf:.3f}")
            if vf > best_f1:
                best_f1, best_state, wait = vf, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= c.get("patience", 10):
                    break
        model.load_state_dict(best_state)  # next stage starts from the best weights so far
    return model, history


# ---------------------------------------------------------------------------------------------- M-9
def m9_heads(seed: int) -> dict:
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    mk = lambda clf, grid: GridSearchCV(  # noqa: E731
        Pipeline([("s", StandardScaler()), ("p", PCA(0.95, random_state=seed)), ("clf", clf)]), grid, cv=inner,
        scoring="f1_macro", n_jobs=-1)
    return {
        "softmax": mk(LogisticRegression(max_iter=4000, class_weight="balanced"), {"clf__C": [0.1, 1, 10]}),
        "knn": mk(KNeighborsClassifier(weights="distance"), {"clf__n_neighbors": [5, 15, 31]}),
        "svm": mk(SVC(kernel="rbf", probability=True, class_weight="balanced"), {"clf__C": [1, 10]}),
    }


def _fit_heads(Etr, ytr, seed):
    return {k: h.fit(Etr, ytr).best_estimator_ for k, h in m9_heads(seed).items()}


# -------------------------------------------------------------------------------------------- runner
def _state_size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def run_cnn(cfg: Config, arch: str = "custom", cv_folds: list[int] | None = None, epoch_scale: float = 1.0) -> None:
    set_seed(cfg.seed)
    K = cfg.n_classes
    device = get_device(cfg.get("project.compute.device", "auto"))
    tag = "M8_custom_cnn" if arch == "custom" else f"M8_{arch}"
    head = (cfg.neural["cnn_custom"] if arch == "custom" else cfg.neural["cnn_pretrained"]).get("head", "ce")
    if head == "coral":
        tag += "_coral"
    out = cfg.path("artifacts") / "taskC" / tag
    out.mkdir(parents=True, exist_ok=True)
    X, y, keys, folds = load_pool(cfg)
    Xt, yt, kt = load_cache(cfg, "test")
    split = load_splits(cfg)
    has_ext = bool(split["external"])
    if has_ext:
        Xe, ye, ke = load_cache(cfg, "external")
    folds_to_run = sorted(np.unique(folds)) if cv_folds is None else cv_folds
    oof = np.full((len(y), K), np.nan)
    oof_heads = {h: np.full((len(y), K), np.nan) for h in ("softmax", "knn", "svm")}
    fms = []
    for f in folds_to_run:
        tr_all, te = np.where(folds != f)[0], np.where(folds == f)[0]
        tr, va = safe_split(tr_all, y, 0.1, cfg.seed)
        model, _ = train_model(arch, X[tr], y[tr], X[va], y[va], cfg, epoch_scale, log_prefix=f"fold {f} ")
        oof[te] = predict_proba(model, X[te], device)
        fms.append(compute_all(y[te], oof[te], K))
        Etr, Ete = embeddings(model, X[tr_all], device), embeddings(model, X[te], device)
        for hname, h in _fit_heads(Etr, y[tr_all], cfg.seed).items():
            oof_heads[hname][te] = h.predict_proba(Ete)
        print(f"[{tag}] fold {f}: f1_macro={fms[-1]['f1_macro']:.3f} qwk={fms[-1]['qwk']:.3f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # ---- final model: published train / val
    tr_idx = np.array([i for i, k in enumerate(keys) if k in set(split["train"])])
    va_idx = np.array([i for i, k in enumerate(keys) if k in set(split["val"])])
    t0 = time.perf_counter()
    model, hist = train_model(arch, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], cfg, epoch_scale, "final ")
    train_s = time.perf_counter() - t0
    model_cpu = copy.deepcopy(model).cpu()
    t0 = time.perf_counter()
    predict_proba(model_cpu, Xt[: min(200, len(Xt))], torch.device("cpu"), batch_size=1)
    infer_ms = 1000 * (time.perf_counter() - t0) / min(200, len(Xt))  # CPU latency per image (brief D.1)
    res = {"test_proba": predict_proba(model, Xt, device), "test_y": yt, "test_keys": kt}
    if has_ext:
        res.update(ext_proba=predict_proba(model, Xe, device), ext_y=ye, ext_keys=ke)
    ran = ~np.isnan(oof).any(1)
    res.update(oof_proba=np.nan_to_num(oof), oof_y=y, oof_fold=np.where(ran, folds, -1), oof_keys=keys)
    meta = {"model": tag, "family": "M-8 CNN", "kind": "cnn", "arch": arch, "head": head,
            "train_seconds": train_s, "infer_ms_per_sample": infer_ms, "n_params": n_params(model),
            "size_mb": _state_size_mb(model), "cv_folds_run": [int(f) for f in folds_to_run],
            "epoch_scale": epoch_scale}
    save_predictions(cfg, tag, meta, **res)
    ckpt_dir = cfg.path("artifacts") / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "head": head, "n_classes": K,
                "image_size": int(cfg.get("project.image.size", 224)), "class_names": cfg.class_names,
                "neural_cfg": cfg.neural, "split_checksum": split["checksum"]}, ckpt_dir / f"{cfg.code}_{tag}.pt")
    write_json(hist, out / "history.json")
    _plot_history(hist, tag, out / "loss_curves.png")
    # ---- M-9: final-CNN embeddings of train+val pool -> heads -> test / external
    E_pool, E_test = embeddings(model, X, device), embeddings(model, Xt, device)
    E_ext = embeddings(model, Xe, device) if has_ext else None
    np.savez_compressed(out / "embeddings.npz", pool=E_pool, pool_y=y, test=E_test, test_y=yt)
    _plot_embeddings(E_test, yt, cfg, out / "embeddings_test_pca_tsne.png")
    for hname, h in _fit_heads(E_pool, y, cfg.seed).items():
        name = f"M9_{arch}_emb_{hname}"
        r = {"test_proba": h.predict_proba(E_test), "test_y": yt, "test_keys": kt,
             "oof_proba": np.nan_to_num(oof_heads[hname]), "oof_y": y, "oof_fold": np.where(ran, folds, -1),
             "oof_keys": keys}
        if has_ext:
            r.update(ext_proba=h.predict_proba(E_ext), ext_y=ye, ext_keys=ke)
        save_predictions(cfg, name, {"model": name, "family": "M-9 CNN features + classical", "kind": "m9",
                                     "backbone": tag, "head": hname, "params": str(h.named_steps["clf"])}, **r)
    s = mean_sd(fms) if fms else {}
    log_run(cfg.path("runs_csv"), problem=cfg.code, stage="cnn", model=tag, variant=arch, fold="outer-cv",
            split_checksum=split["checksum"], seed=cfg.seed, params={"arch": arch, "head": head, "epoch_scale": epoch_scale},
            metrics={k: v[0] for k, v in s.items()}, train_seconds=train_s, infer_ms_per_sample=infer_ms,
            n_params=meta["n_params"], size_mb=meta["size_mb"])
    print(f"[{tag}] done. test f1_macro={compute_all(yt, res['test_proba'], K)['f1_macro']:.3f} (locked test -- "
          "for the benchmark only, never for choosing models)")


def _plot_history(hist, title, path):
    if not hist:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot([h["train_loss"] for h in hist], label="train")
    ax[0].plot([h["val_loss"] for h in hist], label="validation")
    ax[0].set(title=f"{title}: loss", xlabel="epoch (all stages)")
    ax[0].legend(frameon=False)
    ax[1].plot([h["val_f1"] for h in hist], color="#C44E52")
    ax[1].set(title="validation macro-F1", xlabel="epoch (all stages)")
    stage_change = [i for i in range(1, len(hist)) if hist[i]["stage"] != hist[i - 1]["stage"]]
    for a in ax:
        for i in stage_change:
            a.axvline(i, ls="--", lw=0.8, color="#888")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_embeddings(E, y, cfg, path):
    from sklearn.manifold import TSNE
    Z = StandardScaler().fit_transform(E)
    P = PCA(2, random_state=cfg.seed).fit_transform(Z)
    T = TSNE(2, perplexity=min(30, max(5, len(E) // 10)), random_state=cfg.seed, init="pca").fit_transform(
        PCA(min(50, Z.shape[1], len(Z) - 1), random_state=cfg.seed).fit_transform(Z))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, D, t in ((ax[0], P, "PCA"), (ax[1], T, "t-SNE")):
        sc = a.scatter(D[:, 0], D[:, 1], c=y, cmap="viridis", s=6, vmin=0, vmax=cfg.n_classes - 1)
        a.set(title=f"CNN embeddings (test set): {t}")
    fig.colorbar(sc, ax=ax, label="KL grade")
    fig.savefig(path, dpi=160)
    plt.close(fig)

