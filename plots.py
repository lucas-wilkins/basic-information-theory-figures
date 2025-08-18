import numpy as np
import matplotlib.pyplot as plt
import pickle

from fitting_models import MeanFit, SigmaFit

from run_means import mean_non_zeros_file, mean_mighell_file
from run_sigmas import sigma_mighell_file, sigma_non_zeros_file, sigma_mle_file

plt.figure("Mu MSE")
for filename in [mean_non_zeros_file, mean_mighell_file]:
    with open(filename, 'rb') as file:
        sizes, mean, mse, var = pickle.load(file)

    plt.loglog(sizes, mse)

# fi = MeanFit().fisher_information()
# plt.loglog(sizes, 0*np.array(sizes) + fi)

blue1 = [0.2, 0.8, 0.2]
blue2 = [0.2, 0.6, 0.6]
black = 'k'

for filename, color, linestyle in [
    (sigma_non_zeros_file, blue1, "-"),
    (sigma_mighell_file, blue2, "-"),
    (sigma_mle_file, black, "--")]:

    with open(filename, 'rb') as file:
        sizes, means, mse, vars = pickle.load(file)

    plt.figure("Sigma MSE")
    plt.loglog(sizes, mse, color=color, linestyle=linestyle)


    plt.figure("Sigma Means")
    plt.semilogx(sizes, means, color=color)

    plt.figure("Sigma Bias")
    plt.semilogx(sizes, np.abs(np.array(means) - 100))

    plt.figure("Sigma Variance")
    plt.loglog(sizes, vars)


# fi = SigmaFit().fisher_information()
# plt.loglog(sizes, 0*np.array(sizes) + fi)
plt.figure("Sigma MSE")

mle = SigmaFit().unbinned_mle()
plt.loglog(sizes, np.zeros_like(sizes) + mle, "k:")

plt.legend(["'Ingore Zeros' Least Squares",
            "Mighell Least Squares",
            "Poisson Deviance MLE",
            "Event Based MLE"])



plt.ylabel("Standard Error")
plt.xlabel("Bin Size Relative to Resolution")



plt.show()



