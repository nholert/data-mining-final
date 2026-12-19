"""CSCI145 models: logistic regression, PCA, autoencoders, and a small CNN."""

import copy
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def logistic(x, y):
    # Standardize using training data only, then fit a regularized linear classifier.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                max_iter=500, random_state=42))
    return model.fit(x, y)


def probability(model, x):
    return model.predict_proba(x)[:, 1]


def balanced_score(y, p):
    return balanced_accuracy_score(y, p >= 0.5)


class Autoencoder(nn.Module):
    def __init__(self, pixels, dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(pixels, 128), nn.ReLU(), nn.Linear(128, dim))
        self.decoder = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, pixels), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(x_train, x_val, dim, epochs, device, seed):
    """Learn a nonlinear bottleneck by reconstructing pixels, without danger labels."""
    torch.manual_seed(seed)
    model = Autoencoder(x_train.shape[1], dim).to(device)
    train = torch.from_numpy(x_train)
    val = torch.from_numpy(x_val)
    loader = DataLoader(TensorDataset(train), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        for (x,) in loader:
            x = x.to(device)
            loss = loss_fn(model(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses = [loss_fn(model(batch.to(device)), batch.to(device)).item() * len(batch)
                      for batch in val.split(128)]
            val_loss = sum(losses) / len(val)
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch == epochs:
            print(f"  AE {dim}D epoch {epoch:2d}/{epochs}: validation MSE {val_loss:.5f}", flush=True)
    model.load_state_dict(best_state)
    return model, best_loss


@torch.no_grad()
def encode(model, x, device):
    model.eval()
    batches = torch.from_numpy(x).split(128)
    return torch.cat([model.encoder(b.to(device)).cpu() for b in batches]).numpy()


class HazardCNN(nn.Module):
    """Final convolution -> global average pooling -> one danger logit (exact CAM)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        maps = self.features(x)
        pooled = maps.mean(dim=(2, 3))
        return self.classifier(pooled).squeeze(1)

    def cam(self, x):
        # sum_k w_k A_k(i,j): the spatial average equals the logit minus the bias.
        return (self.features(x) * self.classifier.weight.view(1, -1, 1, 1)).sum(dim=1)


def image_tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def cnn_probability(model, x, device):
    model.eval()
    batches = image_tensor(x).split(128)
    return torch.cat([torch.sigmoid(model(b.to(device))).cpu() for b in batches]).numpy()


def train_cnn(x_train, y_train, x_val, y_val, epochs, device, seed):
    torch.manual_seed(seed)
    model = HazardCNN().to(device)
    loader = DataLoader(TensorDataset(image_tensor(x_train), torch.from_numpy(y_train.astype(np.float32))),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32, device=device))
    best_score, best_state, best_epoch = -1, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        val_p = cnn_probability(model, x_val, device)
        score = balanced_score(y_val, val_p)
        print(f"  CNN epoch {epoch:2d}/{epochs}: loss={loss_sum / len(y_train):.4f}, val balanced accuracy={score:.3f}", flush=True)
        if score > best_score:
            best_score, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_state)
    return model, best_epoch


def compare_embeddings(x_train, y_train, x_val, y_val, x_test, dims, epochs, device, seed):
    """Fit PCA and one AE per dimension; select each family on validation only."""
    dims = [d for d in dims if d < min(x_train.shape)]
    if not dims:
        raise ValueError("Training set too small for the requested dimensions")
    pca = PCA(n_components=max(dims), svd_solver="randomized", random_state=seed)
    pca_train = pca.fit_transform(x_train)
    pca_val = pca.transform(x_val)
    pca_test = pca.transform(x_test)
    rows, candidates = [], {"PCA + LR": [], "AE + LR": []}
    for d in dims:
        print(f"Training representations at {d} dimensions", flush=True)
        model = logistic(pca_train[:, :d], y_train)
        val_p = probability(model, pca_val[:, :d])
        score = balanced_score(y_val, val_p)
        rows.append({"method": "PCA + LR", "dimension": d, "validation_balanced_accuracy": score,
                     "validation_accuracy": float(((val_p >= 0.5) == y_val).mean()),
                     "variance_explained": float(pca.explained_variance_ratio_[:d].sum()), "reconstruction_mse": np.nan})
        candidates["PCA + LR"].append((score, d, model, pca_test[:, :d]))

        ae, mse = train_autoencoder(x_train, x_val, d, epochs, device, seed + d)
        z_train, z_val, z_test = [encode(ae, x, device) for x in (x_train, x_val, x_test)]
        model = logistic(z_train, y_train)
        val_p = probability(model, z_val)
        score = balanced_score(y_val, val_p)
        rows.append({"method": "AE + LR", "dimension": d, "validation_balanced_accuracy": score,
                     "validation_accuracy": float(((val_p >= 0.5) == y_val).mean()),
                     "variance_explained": np.nan, "reconstruction_mse": mse})
        candidates["AE + LR"].append((score, d, model, z_test))

    # Ties favor the smaller representation. Test labels were never used above.
    selected = {}
    for method, options in candidates.items():
        score, dim, model, test_repr = max(options, key=lambda p: (p[0], -p[1]))
        selected[method] = {"dim": dim, "validation_balanced_accuracy": score,
                            "test_probability": probability(model, test_repr)}
    return rows, selected
