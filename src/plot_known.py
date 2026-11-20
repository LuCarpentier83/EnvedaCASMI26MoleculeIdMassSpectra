"""Trace une molécule connue d'enveda-np-examples : sa structure + ses spectres [M+H]+.

Usage : python src/plot_known.py [inchikey14]
Sortie : figures/known_<inchikey14>.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

key = sys.argv[1] if len(sys.argv) > 1 else "AIONOLUJZLIMTK"  # hespérétine par défaut
df = pd.read_parquet(
    "data/train.parquet",
    filters=[("ingest_lib", "==", "enveda-np-examples"), ("inchikey14", "==", key)],
)
df = df[df.adduct == "[M+H]+"].sort_values("collision_energy_orig")
mol = Chem.MolFromSmiles(df.normalized_smiles.iloc[0])

fig = plt.figure(figsize=(12, 2.4 * len(df) + 1))
gs = fig.add_gridspec(len(df), 2, width_ratios=[1, 2.6])

# Colonne de gauche : la réponse (structure 2D)
ax_mol = fig.add_subplot(gs[:, 0])
ax_mol.imshow(Draw.MolToImage(mol, size=(400, 400)))
ax_mol.axis("off")
ax_mol.set_title(f"{CalcMolFormula(mol)}\nmasse exacte {ExactMolWt(mol):.4f}", fontsize=10)

# Colonne de droite : un spectre par énergie
for i, (_, s) in enumerate(df.iterrows()):
    ax = fig.add_subplot(gs[i, 1])
    ax.vlines(s.ms2_mzs, 0, s.ms2_normalized_intensities, color="#534AB7", lw=0.8)
    ax.axvline(s.precursor_mz, color="#D85A30", ls="--", lw=1)
    # Annoter les 4 pics les plus intenses avec leur masse
    top = pd.Series(s.ms2_normalized_intensities, index=s.ms2_mzs).nlargest(4)
    for mz, inten in top.items():
        ax.annotate(f"{mz:.3f}", (mz, inten), fontsize=8, ha="center", va="bottom")
    ax.set_ylim(0, 1.2)
    ax.set_title(f"{s.adduct}  |  énergie {s.collision_energy_orig} eV  |  {len(s.ms2_mzs)} pics",
                 fontsize=9, loc="left")
ax.set_xlabel("m/z (masse du morceau)")

fig.suptitle(f"Molécule connue {key} — {df.normalized_smiles.iloc[0]}", fontsize=10)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
out = Path("figures") / f"known_{key}.png"
fig.savefig(out, dpi=110)
print(out)
