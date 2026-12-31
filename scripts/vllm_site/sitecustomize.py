"""Run by Python at start-up when this folder is on PYTHONPATH (scripts/serve_vllm.sh puts it
there), so every vLLM process accepts Kanana's config: mrl.compat.allow_explicit_head_dim."""

try:
    from mrl.compat import allow_explicit_head_dim

    allow_explicit_head_dim()
except ImportError as e:  # transformers or mrl missing: leave the interpreter as it is
    import sys

    print(f"sitecustomize: {e}", file=sys.stderr)
