"""Stream pcqm4m-v2-train.sdf once: sdf_index -> canonical smiles.

The SDF carries no property fields, so only idx + smiles are written;
gap labels are joined later from pcq_train_labels.csv via canonical SMILES.

Output csv columns: idx,smiles   (idx = SDF record ordinal, 0-based)
"""
import csv
import sys

SDF = "data/pcq/pcqm4m-v2-train.sdf"
OUT = "data/pcq/pcq_train_sdf_smiles.csv"


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    n = 0
    with open(OUT, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["idx", "smiles"])
        suppl = Chem.ForwardSDMolSupplier(SDF, removeHs=False, sanitize=False)
        for mol in suppl:
            if mol is None:
                n += 1
                continue
            try:
                Chem.SanitizeMol(mol)
                smi = Chem.MolToSmiles(mol)
            except Exception:
                smi = ""
            w.writerow([n, smi])
            n += 1
            if n % 200000 == 0:
                print(n, flush=True)
    print("total:", n)


if __name__ == "__main__":
    sys.exit(main())
