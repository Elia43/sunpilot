"""Rebuild every figure and table in results/ from scratch.

Each module adds one step to STEPS when it is finished, for example
("planner comparison", planner_comparison.main). Every number in the
report and the slides must come from running this file.
"""
from src.agent import results as agent_results
from src.data import dataset
from src.game import results as game_results
from src.learning import gradient_descent, model_comparison, nn_numpy, perceptron, regularization
from src.planner import comparison
from src.vision import cnn_report

STEPS = [
    ("planner comparison", comparison.main),
    ("alpha-beta node counts", game_results.main),
    ("data check and label samples", dataset.main),
    ("perceptron", perceptron.main),
    ("gradient descent", gradient_descent.main),
    ("neural network", nn_numpy.main),
    ("regularization", regularization.main),
    ("CNN on the test days", cnn_report.main),
    ("model comparison", model_comparison.main),
    ("agent on the test days", agent_results.main),
]


def main():
    for name, step in STEPS:
        print(f"== {name}")
        step()
    print("All results rebuilt." if STEPS else "No steps yet.")


if __name__ == "__main__":
    main()
