import numpy as np
import torch

from knee_ccp.neural.cnn import CustomCNN, embeddings, predict_proba, train_model
from knee_ccp.neural.torch_utils import CoralHead, coral_loss, coral_to_proba


def test_custom_cnn_shapes():
    m = CustomCNN(5)
    x = torch.randn(2, 1, 224, 224)
    assert m(x).shape == (2, 5) and m.features(x).shape == (2, 256)


def test_coral_head():
    h = CoralHead(16, 5)
    logits = h(torch.randn(8, 16))
    p = coral_to_proba(logits)
    assert logits.shape == (8, 4) and torch.allclose(p.sum(1), torch.ones(8))
    assert coral_loss(logits, torch.randint(0, 5, (8,)), 5).item() > 0


def test_cnn_trains_one_epoch(cfg):
    cfg.neural["cnn_custom"]["max_epochs"] = 1
    cfg.neural["cnn_custom"]["batch_size"] = 8
    cfg.project["compute"]["num_workers"] = 0
    rng = np.random.default_rng(0)
    X = (rng.random((24, 64, 64)) * 255).astype(np.uint8)
    y = np.tile(np.arange(5), 5)[:24]
    model, hist = train_model("custom", X[:16], y[:16], X[16:], y[16:], cfg)
    p = predict_proba(model, X[16:], torch.device("cpu"))
    assert p.shape == (8, 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert embeddings(model, X[:3], torch.device("cpu")).shape == (3, 256)
    assert len(hist) == 1
