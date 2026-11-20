"""Trace tous les spectres d'une molécule du test, un panneau par spectre.

Usage : python src/plot_spectra.py [molecule_id]
Sortie : figures/<molecule_id>.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

test = pd.read_parquet("data/test.parquet")
mol_id = sys.argv[1] if len(sys.argv) > 1 else test.molecule_id.iloc[0]
spectra = test[test.molecule_id == mol_id].sort_values("collision_energy_orig")

fig, axes = plt.subplots(len(spectra), 1, figsize=(10, 2.6 * len(spectra)), sharex=True)
if len(spectra) == 1:
    axes = [axes]

for ax, (_, s) in zip(axes, spectra.iterrows()):
    # Chaque pic = un trait vertical : position = masse du morceau, hauteur = abondance
    ax.vlines(s.ms2_mzs, 0, s.ms2_normalized_intensities, color="#534AB7", lw=0.8)
    # Ligne pointillée = masse de la molécule entière (le précurseur)
    ax.axvline(s.precursor_mz, color="#D85A30", ls="--", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("intensité")
    ax.set_title(
        f"{s.adduct}  |  précurseur {s.precursor_mz:.4f}  |  énergie {s.collision_energy_orig} eV  |  {len(s.ms2_mzs)} pics",
        fontsize=10, loc="left",
    )

axes[-1].set_xlabel("m/z (masse du morceau)")
fig.suptitle(f"Molécule {mol_id} — pointillés orange = précurseur (molécule entière)")
fig.tight_layout()

Path("figures").mkdir(exist_ok=True)
out = Path("figures") / f"{mol_id}.png"
fig.savefig(out, dpi=110)
print(out)
