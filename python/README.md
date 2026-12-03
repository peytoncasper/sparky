# sparky (Python)

Trains a Hugging Face model and writes `.spky` for the worker. Setup, the request path, and the worker are in the repository README.

```bash
pip install -e ".[dev]"          # calibrator, exporter, tests
pip install -e ".[torch,dev]"    # model, trainer, HTTP server
```
