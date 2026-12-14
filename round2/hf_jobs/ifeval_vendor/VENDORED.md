Vendored verbatim from lm-evaluation-harness 0.4.13 (PyPI wheel), lm_eval/tasks/ifeval/{instructions,instructions_registry,instructions_util,utils}.py (Apache-2.0, Google Research IFEval).
Only change: the four "from lm_eval.tasks.ifeval import X" lines became "from . import X" so the package imports without lm_eval's heavy dependencies.
sha256 of the originals: ORIGINAL_SHA256.txt. Runtime deps: langdetect, immutabledict, nltk (+ nltk punkt_tab data).
