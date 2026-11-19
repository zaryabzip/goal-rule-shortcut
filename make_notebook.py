"""Write a self-contained Colab notebook for one run config (code, datasets and settings embedded).

  python make_notebook.py --config configs/X.yaml [--model M] [--dataset D] --out X.ipynb

Upload the notebook to Colab and press Run all. The output folder defaults to MyDrive/grs_<model>_<dataset>/ when the
config leaves out_dir unset or --model / --dataset changes the model or dataset.
"""

import argparse

from grs.notebook_cells import build_notebook, make_notebook, write_notebook

__all__ = ["make_notebook", "main"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write a self-contained Colab notebook for one run config.")
    parser.add_argument("--config", required=True, help="run config YAML, e.g. configs/qwen3_8b_realenv_v6.yaml")
    parser.add_argument("--model", help="Hugging Face model id; replaces the config's model")
    parser.add_argument("--dataset", help="dataset name; replaces the config's dataset")
    parser.add_argument("--out", required=True, help="notebook file to write, e.g. run.ipynb")
    args = parser.parse_args(argv)
    overrides = {k: v for k, v in (("model", args.model), ("dataset", args.dataset)) if v is not None}
    try:
        nb, code = build_notebook(args.config, **overrides)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    size = write_notebook(nb, args.out)
    print(f"wrote {args.out}: {size / 1e6:.2f} MB | code_hash {code}")


if __name__ == "__main__":
    main()
