"""Valida o formato e, opcionalmente, executa os notebooks sem alterar arquivos."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute-all", action="store_true")
    mode.add_argument("--execute-core", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for path in sorted(root.glob("modulo_*/*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        if args.execute_all or (args.execute_core and "modulo_01_spacy" not in path.parts):
            NotebookClient(
                notebook, timeout=600, kernel_name="python3",
                resources={"metadata": {"path": str(root)}},
            ).execute()
        print(f"OK: {path.relative_to(root)}")


if __name__ == "__main__":
    main()
