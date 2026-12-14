"""Rysunki do pracy: czulosc klasowa i sparowane roznice predykcji CNN-ViT.

Czyta pliki *_metrics.json i *_test_predictions.npz z katalogu wynikow
i zapisuje dwa rysunki PNG z polskimi opisami.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import DATASETS, MODELS
from utils import safe_name

DATASET_TITLES = {
    "bloodmnist": "BloodMNIST",
    "dermamnist": "DermaMNIST",
    "pneumoniamnist": "PneumoniaMNIST",
    "pathmnist": "PathMNIST",
}

MODEL_LABELS = {
    "tf_efficientnetv2_s.in21k": "EffNetV2-S",
    "convnextv2_base.fcmae": "ConvNeXtV2",
    "deit3_small_patch16_224.fb_in22k_ft_in1k": "DeiT III-S",
    "eva02_base_patch14_224.mim_in22k": "EVA02-Base",
}

CLASS_NAMES_PL = {
    "basophil": "bazofil",
    "eosinophil": "eozynofil",
    "erythroblast": "erytroblast",
    "immature granulocytes(myelocytes, metamyelocytes and promyelocytes)": (
        "niedojrzałe granulocyty"
    ),
    "lymphocyte": "limfocyt",
    "monocyte": "monocyt",
    "neutrophil": "neutrofil",
    "platelet": "płytka krwi",
    "actinic keratoses and intraepithelial carcinoma": (
        "rogowacenie słoneczne i rak śródnaskórkowy"
    ),
    "basal cell carcinoma": "rak podstawnokomórkowy",
    "benign keratosis-like lesions": "łagodne zmiany rogowaciejące",
    "dermatofibroma": "włókniak skóry",
    "melanoma": "czerniak",
    "melanocytic nevi": "znamiona melanocytowe",
    "vascular lesions": "zmiany naczyniowe",
    "normal": "obraz prawidłowy",
    "pneumonia": "zapalenie płuc",
    "adipose": "tkanka tłuszczowa",
    "background": "tło",
    "debris": "resztki tkankowe",
    "lymphocytes": "limfocyty",
    "mucus": "śluz",
    "smooth muscle": "mięśnie gładkie",
    "normal colon mucosa": "prawidłowa błona śluzowa okrężnicy",
    "cancer-associated stroma": "zrąb związany z nowotworem",
    "colorectal adenocarcinoma epithelium": "nabłonek gruczolakoraka jelita grubego",
}


def _models_of(model_type: str) -> list[str]:
    return [name for name, cfg in MODELS.items() if cfg["type"] == model_type]


def _load(results_dir: Path, dataset: str, model: str):
    prefix = f"{safe_name(dataset)}_{safe_name(model)}"
    with (results_dir / f"{prefix}_metrics.json").open() as f:
        metrics = json.load(f)
    with np.load(results_dir / f"{prefix}_test_predictions.npz", allow_pickle=False) as z:
        labels = np.asarray(z["labels"], dtype=int).reshape(-1)
        preds = np.asarray(z["preds"], dtype=int).reshape(-1)
        names = z["class_names"].astype(str).tolist()
    return metrics, labels, preds, names


def _row_labels(names: list[str], labels: np.ndarray) -> list[str]:
    counts = np.bincount(labels, minlength=len(names))
    out = []
    for name, count in zip(names, counts):
        polish = CLASS_NAMES_PL[name]
        out.append(textwrap.fill(f"{polish} (n={count})", width=26))
    return out


def _annotate(ax, values: np.ndarray, texts: list[list[str]], threshold: float) -> None:
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if abs(values[i, j]) >= threshold else "black"
            ax.text(j, i, texts[i][j], ha="center", va="center", fontsize=7, color=color)


def plot_per_class_recall(results_dir: Path, output: Path) -> None:
    model_order = _models_of("cnn") + _models_of("vit")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    image = None
    for ax, dataset in zip(axes.ravel(), DATASETS):
        columns = []
        for model in model_order:
            metrics, labels, _, names = _load(results_dir, dataset, model)
            columns.append(metrics["per_class"]["recall"])
        recall = np.asarray(columns, dtype=float).T
        image = ax.imshow(recall, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        texts = [[f"{v:.2f}".replace(".", ",") for v in row] for row in recall]
        _annotate(ax, recall, texts, threshold=0.6)
        ax.set_title(DATASET_TITLES[dataset])
        ax.set_xticks(
            range(len(model_order)),
            [f"{MODEL_LABELS[m]}\n{MODELS[m]['type'].replace('cnn', 'CNN').replace('vit', 'ViT')}" for m in model_order],
        )
        ax.set_yticks(range(len(names)), _row_labels(names, labels), fontsize=8)
        ax.set_xlabel("Model")
        ax.set_ylabel("Klasa rzeczywista (liczebność w zbiorze testowym)")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.75)
    colorbar.set_label("Czułość klasowa")
    fig.suptitle("Czułość klasowa według zbioru i modelu", fontsize=15)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Zapisano {output}")


def plot_paired_disagreements(results_dir: Path, output: Path) -> None:
    pairs = [(cnn, vit) for cnn in _models_of("cnn") for vit in _models_of("vit")]
    per_dataset = {}
    limit = 0.0
    for dataset in DATASETS:
        correct = {}
        labels = names = None
        for model in MODELS:
            _, labels, preds, names = _load(results_dir, dataset, model)
            correct[model] = preds == labels
        net = np.zeros((len(names), len(pairs)))
        texts = [["" for _ in pairs] for _ in names]
        for j, (cnn, vit) in enumerate(pairs):
            for i in range(len(names)):
                in_class = labels == i
                vit_only = int((correct[vit] & ~correct[cnn] & in_class).sum())
                cnn_only = int((correct[cnn] & ~correct[vit] & in_class).sum())
                net[i, j] = 100.0 * (vit_only - cnn_only) / in_class.sum()
                value = f"{net[i, j]:+.1f}".replace(".", ",")
                texts[i][j] = f"{value} p.p.\n{vit_only}/{cnn_only}"
        per_dataset[dataset] = (net, texts, labels, names)
        limit = max(limit, float(np.abs(net).max()))

    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    image = None
    for ax, dataset in zip(axes.ravel(), DATASETS):
        net, texts, labels, names = per_dataset[dataset]
        image = ax.imshow(net, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        _annotate(ax, net, texts, threshold=0.6 * limit)
        ax.set_title(DATASET_TITLES[dataset])
        ax.set_xticks(
            range(len(pairs)),
            [f"{MODEL_LABELS[c]}\nvs\n{MODEL_LABELS[v]}" for c, v in pairs],
        )
        ax.set_yticks(range(len(names)), _row_labels(names, labels), fontsize=8)
        ax.set_xlabel("Para modeli CNN–ViT")
        ax.set_ylabel("Klasa rzeczywista (liczebność w zbiorze testowym)")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.75)
    colorbar.set_label("Różnica netto poprawnych predykcji w klasie (tylko ViT − tylko CNN), p.p.")
    fig.suptitle(
        "Sparowane różnice predykcji CNN i ViT według klas\n"
        "W komórce: różnica netto w punktach procentowych; "
        "liczba przykładów poprawnych tylko dla ViT / tylko dla CNN",
        fontsize=13,
    )
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Zapisano {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results") / "plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_per_class_recall(args.results_dir, args.output_dir / "analysis_per_class_recall.png")
    plot_paired_disagreements(
        args.results_dir, args.output_dir / "analysis_paired_disagreements.png"
    )


if __name__ == "__main__":
    main()
