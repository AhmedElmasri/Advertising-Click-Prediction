"""Command-line entry point for the full ML training pipeline."""

from src.pipeline import run_training_pipeline


if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("\nTraining pipeline completed successfully.\n")
    print(metrics.to_string(index=False))
