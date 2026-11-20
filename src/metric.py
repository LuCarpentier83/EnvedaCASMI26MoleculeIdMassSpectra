"""Local re-implementation of the competition metric: MRR@25 on InChIKey14.

A prediction is correct when, after RDKit tautomer canonicalization, its InChIKey14
(first block of the InChIKey) equals the answer's. Only the first correct guess counts.
"""
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_TAUTOMER = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=1_000_000)
def inchikey14(smiles: str) -> str | None:
    """SMILES -> InChIKey14 after tautomer canonicalization (None if unparsable)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _TAUTOMER.Canonicalize(mol)
    except Exception:
        pass
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def reciprocal_rank(pred_smiles: list[str], true_key14: str, k: int = 25) -> float:
    """1/rank of the first prediction matching the answer, 0 if none in the top k."""
    for rank, smi in enumerate(pred_smiles[:k], start=1):
        if inchikey14(smi) == true_key14:
            return 1.0 / rank
    return 0.0


def mrr_at_k(predictions: dict[str, list[str]], truth: dict[str, str], k: int = 25) -> float:
    """predictions: molecule_id -> ranked SMILES; truth: molecule_id -> InChIKey14."""
    scores = [reciprocal_rank(predictions.get(m, []), key, k) for m, key in truth.items()]
    return sum(scores) / len(scores)
