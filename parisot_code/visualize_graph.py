import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

DOSSIER = "results/graphs"
SORTIE = "visualisations"

experiences = [
    "SEX", "SITE", "AGE",
    "SEX_SITE", "SEX_AGE",
    "SITE_AGE", "SEX_SITE_AGE"
]


for exp in experiences:
    for fold in range(1, 11):

        prefix = f"{exp}_fold_{fold}"

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for i, methode in enumerate(["proposed", "random"]):

            chemin = os.path.join(
                DOSSIER, f"{prefix}_{methode}.npy"
            )

            A = np.load(chemin)

            G = nx.from_numpy_array(A)

            nx.draw(G, ax=axes[i])

            axes[i].set_title(f"{methode}")

        plt.suptitle(f"{exp} - Fold {fold}")
        plt.savefig(
            os.path.join(SORTIE, f"{prefix}.png"),
        )

        plt.close()
