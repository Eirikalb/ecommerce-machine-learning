"""Entry point for ceiling_dump_impl.py: the body lives in a module so the spawned SASRec worker, which
re-imports the main module, does not re-run it."""
if __name__ == "__main__":
    import ceiling_dump_impl  # noqa: F401
