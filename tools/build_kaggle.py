"""Convertit notebooks/*.py (cellules '# %%') en .ipynb + kernel-metadata.json prêts pour `kaggle kernels push`."""
import json, os, re, sys
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = "merouaabdi"
KERNELS = {
    "01_lstm_admissions": dict(slug="epi-agent-lstm-admissions", title="EPI Agent LSTM Admissions", gpu=True, internet=False,
        datasets=["kalilurrahman/covid19-coronavirus-dataset-by-owid", "gpreda/covid-world-vaccination-progress"], kernels=[]),
    "02_transformer_symptoms": dict(slug="epi-agent-transformer-symptoms", title="EPI Agent Transformer Symptoms", gpu=True, internet=True,
        datasets=["arunavakrchakraborty/covid19-twitter-dataset", "tariqsays/covid-19-tweets-dataset"], kernels=[]),
    "03_decision_tree_measures": dict(slug="epi-agent-decision-tree", title="EPI Agent Decision Tree", gpu=False, internet=False,
        datasets=["kalilurrahman/covid19-coronavirus-dataset-by-owid", "gpreda/covid-world-vaccination-progress"],
        kernels=[f"{USER}/epi-agent-lstm-admissions", f"{USER}/epi-agent-transformer-symptoms"]),
}

def py_to_nb(path):
    src = open(path, encoding="utf-8").read()
    cells, cur, kind = [], [], None
    def flush():
        if not cur: return
        body = "\n".join(cur).strip("\n")
        if not body: return
        if kind == "md":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(body))
        else:
            cells.append(nbf.v4.new_code_cell(body))
    for line in src.split("\n"):
        if line.startswith("# %%"):
            flush(); cur = []; kind = "md" if "[markdown]" in line else "code"
        else:
            cur.append(line)
    flush()
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb

for name, k in KERNELS.items():
    d = os.path.join(ROOT, "kaggle", k["slug"]); os.makedirs(d, exist_ok=True)
    nbf.write(py_to_nb(os.path.join(ROOT, "notebooks", name + ".py")), os.path.join(d, name + ".ipynb"))
    meta = {"id": f"{USER}/{k['slug']}", "title": k["title"], "code_file": name + ".ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": k["gpu"], "enable_tpu": False,
            "enable_internet": k["internet"], "dataset_sources": k["datasets"], "competition_sources": [],
            "kernel_sources": k["kernels"], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print("built", d)
