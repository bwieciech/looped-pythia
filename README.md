# So what is the drill with looped transformers?

Does repeating layers 3 and 4 of Pythia-70M improve next-token prediction on
WikiText-2? We train a gate to choose which tokens get a second pass, first
with a 50% repeat budget and then without one.

## Run the notebook

For both full experiments, use a Python 3.12 Jupyter environment with CUDA-enabled
PyTorch 2.8–2.10. Run `python -m pip install -e .` from the project root.

For a two-update CPU smoke check, create a separate kernel from the project root.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name looped-pythia \
    --display-name "Python (looped-pythia)"
```

Open [looped_transformers.ipynb](notebooks/looped_transformers.ipynb) in Jupyter,
select your CUDA kernel or **Python (looped-pythia)** for CPU, and choose **Run All**.
