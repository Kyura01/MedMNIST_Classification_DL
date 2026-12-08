"""
Rekap results.csv: rerata dan simpangan baku AUC/ACC test per eksperimen,
plus capaian terhadap angka paper (Tabel 3 MedMNIST v2) untuk baris baseline.

  python aggregate.py --results ./output/results.csv
"""

import argparse

import pandas as pd

# Tabel 3 paper MedMNIST v2: (AUC, ACC) test
PAPER = {
    ("resnet18", 28): {
        "pathmnist": (0.983, 0.907), "chestmnist": (0.768, 0.947), "dermamnist": (0.917, 0.735),
        "octmnist": (0.943, 0.743), "pneumoniamnist": (0.944, 0.854), "retinamnist": (0.717, 0.524),
        "breastmnist": (0.901, 0.863), "bloodmnist": (0.998, 0.958), "tissuemnist": (0.930, 0.676),
        "organamnist": (0.997, 0.935), "organcmnist": (0.992, 0.900), "organsmnist": (0.972, 0.782)},
    ("resnet18", 224): {
        "pathmnist": (0.989, 0.909), "chestmnist": (0.773, 0.947), "dermamnist": (0.920, 0.754),
        "octmnist": (0.958, 0.763), "pneumoniamnist": (0.956, 0.864), "retinamnist": (0.710, 0.493),
        "breastmnist": (0.891, 0.833), "bloodmnist": (0.998, 0.963), "tissuemnist": (0.933, 0.681),
        "organamnist": (0.998, 0.951), "organcmnist": (0.994, 0.920), "organsmnist": (0.974, 0.778)},
    ("resnet50", 28): {
        "pathmnist": (0.990, 0.911), "chestmnist": (0.769, 0.947), "dermamnist": (0.913, 0.735),
        "octmnist": (0.952, 0.762), "pneumoniamnist": (0.948, 0.854), "retinamnist": (0.726, 0.528),
        "breastmnist": (0.857, 0.812), "bloodmnist": (0.997, 0.956), "tissuemnist": (0.931, 0.680),
        "organamnist": (0.997, 0.935), "organcmnist": (0.992, 0.905), "organsmnist": (0.972, 0.770)},
    ("resnet50", 224): {
        "pathmnist": (0.989, 0.892), "chestmnist": (0.773, 0.948), "dermamnist": (0.912, 0.731),
        "octmnist": (0.958, 0.776), "pneumoniamnist": (0.962, 0.884), "retinamnist": (0.716, 0.511),
        "breastmnist": (0.866, 0.842), "bloodmnist": (0.997, 0.950), "tissuemnist": (0.932, 0.680),
        "organamnist": (0.998, 0.947), "organcmnist": (0.993, 0.911), "organsmnist": (0.975, 0.785)},
}


def status(c):
    if c >= 0.95:
        return "Tercapai"
    if c >= 0.90:
        return "Mendekati"
    return "Belum"


def summarize(path):
    df = pd.read_csv(path)
    keys = ["data_flag", "model_flag", "img_size", "exp"]
    g = df.groupby(keys).agg(n=("seed", "count"),
                             auc_mean=("test_auc", "mean"), auc_std=("test_auc", "std"),
                             acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std")).reset_index()
    rows = []
    for _, r in g.iterrows():
        tgt = PAPER.get((r.model_flag, int(r.img_size)), {}).get(r.data_flag)
        d = r.to_dict()
        if tgt:
            d["paper_auc"], d["paper_acc"] = tgt
            d["capaian_auc"] = r.auc_mean / tgt[0]
            d["capaian_acc"] = r.acc_mean / tgt[1]
            d["status_acc"] = status(d["capaian_acc"])
        rows.append(d)
    out = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./output/results.csv")
    ap.add_argument("--save", default=None, help="simpan rekap ke CSV")
    a = ap.parse_args()
    s = summarize(a.results)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    if a.save:
        s.to_csv(a.save, index=False)
