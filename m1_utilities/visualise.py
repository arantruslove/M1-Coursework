import numpy as np
import matplotlib.pyplot as plt

LABEL_SIZE = 12
TICK_SIZE = 10


def plot_barchart(accuracies, xticks, xlabel, ylabel, ylims):
    """
    Plots a simple barchart.
    """

    # Create the bar chart
    plt.bar(xticks, accuracies)
    plt.xlabel(xlabel, fontsize=LABEL_SIZE)
    plt.ylabel(ylabel, fontsize=LABEL_SIZE)
    plt.xticks(xticks, fontsize=TICK_SIZE)
    plt.ylim(ylims[0], ylims[1])
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.show()
