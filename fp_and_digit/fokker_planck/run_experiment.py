"""Run ordinary FP or pass --kill for killed FP. Use --noft to skip fine-tuning."""
if __name__ == "__main__":
    # Required for deterministic CUDA matrix multiplication; set before torch import.
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from fp2d.cli import main
    raise SystemExit(main())
