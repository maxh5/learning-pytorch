import importlib.util
import itertools
from pathlib import Path

import torch


LEARNING_RATES = [0.1, 0.05, 0.01]
BATCH_SIZES = [128, 512, 1024]
WEIGHT_DECAYS = [1e-4]
MAX_EPOCHS = 100
PATIENCE = 10


def load_fashion_mnist_module():
    module_path = Path(__file__).with_name("fashion-mnist.py")
    spec = importlib.util.spec_from_file_location("fashion_mnist", module_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    fashion_mnist = load_fashion_mnist_module()
    results = []

    hyperparameter_grid = itertools.product(
        LEARNING_RATES,
        BATCH_SIZES,
        WEIGHT_DECAYS,
    )

    for experiment_number, (learning_rate, batch_size, weight_decay) in enumerate(
        hyperparameter_grid,
        start=1,
    ):
        print(f"\n======= EXPERIMENT {experiment_number} =======")
        print(
            f"learning_rate={learning_rate}, "
            f"batch_size={batch_size}, "
            f"weight_decay={weight_decay}"
        )

        result = fashion_mnist.run_experiment(
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
            weight_decay=weight_decay,
        )
        results.append(result)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print_summary(results)


def print_summary(results):
    print("\n======= SWEEP SUMMARY =======")
    print(
        "LR\tBatch\tWeight Decay\tBest Val Loss\tTest Loss\tTest Accuracy"
    )

    for result in sorted(results, key=lambda item: item["test_accuracy"], reverse=True):
        print(
            f"{result['learning_rate']}\t"
            f"{result['batch_size']}\t"
            f"{result['weight_decay']}\t"
            f"{result['best_val_loss']:.4f}\t\t"
            f"{result['test_loss']:.4f}\t\t"
            f"{100 * result['test_accuracy']:.2f}%"
        )


if __name__ == "__main__":
    main()
