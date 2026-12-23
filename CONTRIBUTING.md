# Contributing to HemoDyn-AI v2

Contributions are welcome to the benchmark code, examples, tests, and
reproduction instructions.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest tests/
```

The test suite reads the benchmark data, pretrained models, and geometry files
from the checkout. The Python package can be used outside the checkout by
passing an explicit path to the benchmark data.

If you hit a problem reproducing a result, report the command you ran, your
Python and dependency versions, and the first error or unexpected result. For
a change to benchmark calculations, include the affected geometry or split and
the before-and-after metrics so the change can be reviewed against the same
data.

Useful contributions include testing the notebooks on a new environment,
improving install instructions when a dependency fails, and adding minimal
examples using the public Python API.
