import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CKPT = Path(__file__).resolve().parent / "checkpoints"
SETTINGS = {
    "ActR":    (1e-4, 300, 256, 256),
    "MeR":     (1e-4, 300, 256, 256),
    "FacT":    (1e-4, 300, 256, 256),
    "NTU-Fi":  (5e-4, 100, 256, 64),
    "PAMAP2":  (5e-4, 250, 4, 256),
    "UCI-HAR": (1e-3, 500, 256, 256),
}


def load_train(path, device):
    w = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(w, dict):
        c, basis, sigma, v = (w[k].to(device) for k in ("coeffs", "basis", "sigma", "v"))
        u = (c @ basis).flatten(2) * sigma.unsqueeze(-1)
        x, y = (u.transpose(1, 2) @ v.transpose(1, 2)).cpu(), w["labels"]
    else:
        x, y = w
    return TensorDataset(x.float().reshape(len(y), 1, *x.shape[-2:]), y.long().flatten())


def evaluate(ds, train, test, seed, device):
    torch.manual_seed(seed)
    lr, epochs, batch, test_batch = SETTINGS[ds]
    tr = DataLoader(train, batch, shuffle=True)
    te = DataLoader(test, test_batch, shuffle=True)
    pool = 4 if ds == "NTU-Fi" else 2
    x, y = train.tensors
    h, w = x.shape[-2:]
    layers = []
    for a, b in [(1, 32), (32, 64), (64, 128)]:
        layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b),
                       nn.ReLU(inplace=True), nn.MaxPool2d(pool)])
        h, w = h // pool, w // pool
    model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(128*h*w, int(y.max())+1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in tr:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                hits = 0
                for x, y in te:
                    pred = model(x.to(device)).topk(2, dim=1).indices[:, 0]
                    hits += (pred == y.to(device)).sum()
                best = max(best, hits.item())
    return 100 * best / len(test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SETTINGS)
    parser.add_argument("--spc", type=int, choices=[1, 5, 10])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    scores = []
    with np.load(CKPT / "data/test.npz") as data:
        for ds in [args.dataset] if args.dataset else SETTINGS:
            x = torch.from_numpy(data[ds + "_x"]).float().unsqueeze(1)
            y = torch.from_numpy(data[ds + "_y"]).long().flatten()
            test = TensorDataset(x, y)
            for spc in (1, 5, 10):
                if args.spc and spc != args.spc:
                    continue
                if spc == 10 and ds in ("NTU-Fi", "UCI-HAR"):
                    continue
                for slot, start in (("A", 0), ("B", 5)):
                    train = load_train(CKPT / f"{ds}_spc{spc}_{slot}.pt", args.device)
                    scores.extend(evaluate(ds, train, test, i, args.device) for i in range(start, start + 5))
    if not scores:
        parser.error("No matching dataset and SPC")
    print(f"acc = {np.mean(scores):.3f}%")


if __name__ == "__main__":
    main()
