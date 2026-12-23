# Environments

The main environment runs Chronos-Bolt/2/3 (chronos-forecasting 3.0), TimesFM-2.5/3 (timesfm 3.0.2) and TiRex
(tirex-ts 1.4.2). The others have conflicting pins and get their own Python 3.11 virtual environments (uv):

    uv venv -p 3.11 toto    && uv pip install -p toto/bin/python torch toto-ts "setuptools<70"
    uv venv -p 3.11 moirai  && uv pip install -p moirai/bin/python uni2ts
    uv venv -p 3.11 granite && uv pip install -p granite/bin/python torch granite-tsfm
    uv venv -p 3.11 sundial && uv pip install -p sundial/bin/python torch "transformers==4.40.1" pandas
    python3 -m venv stats   && stats/bin/pip install statsforecast pandas numpy
    uv venv -p 3.11 deep    && uv pip install -p deep/bin/python torch neuralforecast   # N-HiTS, PatchTST

(PyTorch CPU wheels via --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match.)
