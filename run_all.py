"""Rebuild every figure and table in results/ from scratch.

Each module adds one step to STEPS when it is finished, for example
("planner comparison", planner_comparison.main). Every number in the
report and the slides must come from running this file.
"""
from src.agent import results as agent_results  # agent_results: the cost of the test days for each strategy
from src.data import dataset  # dataset: the data check and the label samples
from src.game import results as game_results  # game_results: the alpha-beta node counts
from src.learning import gradient_descent, model_comparison, nn_numpy, perceptron, regularization  # the learning sections E, F, G and I, and the model comparison
from src.planner import comparison  # comparison: the planner comparison
from src.vision import cnn_report  # cnn_report: the CNN measured on the test days

STEPS = [  # list of (name, function) steps, run in this order
    ("planner comparison", comparison.main),  # section C: BFS, DFS, UCS and A* compared
    ("alpha-beta node counts", game_results.main),  # section D: minimax against alpha-beta
    ("data check and label samples", dataset.main),  # check the data and save the sample images
    ("perceptron", perceptron.main),  # section E: perceptron
    ("gradient descent", gradient_descent.main),  # section F: gradient descent
    ("neural network", nn_numpy.main),  # section G: neural network
    ("regularization", regularization.main),  # section I: regularization
    ("CNN on the test days", cnn_report.main),  # section H: the CNN measured on the test days
    ("model comparison", model_comparison.main),  # compare all the models on the test days
    ("agent on the test days", agent_results.main),  # the agent's cost on the test days
]


def main():  # run every step in order
    for name, step in STEPS:  # go through the steps in order
        print(f"== {name}")  # print the name of the step
        step()  # run the step
    print("All results rebuilt." if STEPS else "No steps yet.")  # final message; say so if there are no steps


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
