"""Turn train_reward_models.py (cells marked with '# %%') into a Colab notebook.

Run after editing the script:  python build_notebook.py
The .py file is the source of truth; the .ipynb is generated from it.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "train_reward_models.py")
DST = os.path.join(HERE, "train_reward_models.ipynb")


def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def main():
    with open(SRC, encoding="utf-8") as f:
        src = f.read()
    cells = []
    for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        if header.strip() == "[markdown]":
            md = "\n".join(re.sub(r"^# ?", "", l) for l in body.strip("\n").split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines(md)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": lines(body.strip("\n"))})
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {DST} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
