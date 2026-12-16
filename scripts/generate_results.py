"""Gera a figura do README a partir dos experimentos determinísticos."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pln_pt.experiments import gradient_trace, train_cbow, train_mlp


def main():
    x, y, prediction, mlp_loss = train_mlp()
    _, _, cbow_loss = train_cbow()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("Laboratório de PLN neural | resultados didáticos", fontsize=18, weight="bold")
    axes[0, 0].plot(x.ravel(), y.ravel(), label="Função-alvo", color="#164E63", linewidth=2)
    axes[0, 0].plot(x.ravel(), prediction.ravel(), label="MLP", color="#C2410C", linestyle="--")
    axes[0, 0].set(title="Aproximação não linear", xlabel="Entrada", ylabel="Saída")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(mlp_loss, color="#164E63")
    axes[0, 1].set(title="MLP — perda de treinamento", xlabel="Época", ylabel="MSE")
    axes[1, 0].plot(cbow_loss, color="#6D28D9")
    axes[1, 0].set(title="CBOW — perda de treinamento", xlabel="Época", ylabel="Entropia cruzada")
    for factor, color in [(0.8, "#164E63"), (1.0, "#64748B"), (1.2, "#C2410C")]:
        axes[1, 1].semilogy(range(1, 21), gradient_trace(factor), label=f"Fator {factor}", color=color)
    axes[1, 1].set(title="Produto escalar de derivadas", xlabel="Etapa", ylabel="Magnitude relativa")
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    target = Path(__file__).resolve().parents[1] / "docs" / "resultados.png"
    fig.savefig(target, dpi=150, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
