from fitting_models import SigmaMLE, SigmaNoZeros
import matplotlib.pyplot as plt
import numpy as np

x_values = np.linspace(0, 500, 201)

for estimator in [SigmaMLE(), SigmaNoZeros()]:
    plt.figure(estimator.name)

    for curve in estimator.plottable_objective(x_values, 2):
        plt.plot(x_values, curve)

    plt.title(estimator.name)

plt.show()