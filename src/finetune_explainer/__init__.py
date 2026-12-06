"""finetune-explainer: explain a fine-tune by looking only at its parameters."""
__version__ = "0.1.0"


def compare_models(*args, **kwargs):
    """Compare a base and a fine-tuned model; returns the path to report.html.

    compare_models(base, finetuned, out=None, weightwatcher=True, topk=16)
    """
    from .compare import compare_models as _impl   # lazy: keeps `import finetune_explainer` fast
    return _impl(*args, **kwargs)


__all__ = ["compare_models", "__version__"]
