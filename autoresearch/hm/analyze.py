"""Entry point for analyze_impl.py (see there). The body lives in a module so the spawned SASRec worker, which
re-imports the main module, does not re-run the analysis."""
if __name__ == "__main__":
    import analyze_impl  # noqa: F401
