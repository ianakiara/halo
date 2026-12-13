# Classifier Studio

Bring 30 or more support decisions in CSV or JSONL. Studio groups related examples, reserves a separate check set and lets you review the labels before you compare models. You can start with the built-in fictional requests. Model predictions are provisional targets. Agreement with them measures imitation. Use independent reference labels to measure accuracy.

## Run locally

From this directory, use Node 20 or later.

```sh
cd web
npm ci
npm test
npm run build
npm run preview -- --host 127.0.0.1 --strictPort
```

Open [Studio](http://127.0.0.1:4173/) and choose **Try example** or import a file. The browser can fit and score the small word-based classifier without a GPU, API key or service. [Study results](http://127.0.0.1:4173/?study=case) shows the recorded Qwen comparison.

## Optional local service

In a separate terminal, from this directory with Python 3.11 or later, run the following.

```sh
python -m pip install -r requirements.txt
python -B typed/v5/sidecar.py
```

Use the preview port above. Only provide an OpenRouter key through the service process environment if you want to generate fictional drafts. Generation can incur charges. Review examples before training. Keep work directories and imported data private.

For a supported local GPU setup, start the service with `--local-halo /path/to/halo` and the pinned model available locally. The Python requirements above cover the service and its checks. Training additionally requires the compatible Halo environment. To reproduce the competition experiment independently, follow the [training guide](../public20/CLI.md) and [competition writeup](../competition/WRITEUP.md).

To bring a completed training kit back to Studio, run `python -B typed/v5/restore_run.py /path/to/completed/run` on a trusted run directory. Reopen your saved project with the same training rows in the same order. Studio lists the matching adapter. Local inference also needs the pinned base model and training dependencies.

To run the offline service tests from this directory, use `python -B -m pytest -q typed/v5`. The optional tokenizer check uses the pinned Qwen cache and Transformers.

## Optional recorded examples

The checkout keeps the study data separate. If you have the matching local example pack, run `python load_examples.py /path/to/Classifier-Studio-examples.zip` before building. Then rerun the web tests and build. The pack adds a support dataset, a 59-row import and three review examples. Its rows are bundled into the local web build. Keep that build private. Without the pack, only tests requiring these rows are skipped.
