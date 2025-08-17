import numpy as np
import matplotlib.pyplot as plt
import pickle

from fitting_models import MeanFit, SigmaFit

from run_means import mean_non_zeros_file, mean_mighell_file
from run_sigmas import sigma_mighell_file, sigma_non_zeros_file

plt.figure("Mu MSE")
for filename in [mean_non_zeros_file, mean_mighell_file]:
    with open(filename, 'rb') as file:
        sizes, mean, mse, var = pickle.load(file)

    plt.loglog(sizes, mse)

# fi = MeanFit().fisher_information()
# plt.loglog(sizes, 0*np.array(sizes) + fi)

for filename in [sigma_non_zeros_file, sigma_mighell_file]:
    with open(filename, 'rb') as file:
        sizes, means, mse, vars = pickle.load(file)

    plt.figure("Sigma MSE")
    plt.loglog(sizes, mse)

    plt.figure("Sigma Means")
    plt.semilogx(sizes, means)

    plt.figure("Sigma Bias")
    plt.semilogx(sizes, np.abs(np.array(means) - 100))

    plt.figure("Sigma Variance")
    plt.loglog(sizes, vars)


# fi = SigmaFit().fisher_information()
# plt.loglog(sizes, 0*np.array(sizes) + fi)


plt.show()



