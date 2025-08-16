import pickle
import matplotlib.pyplot as plt

from fitting_models import MeanNoZeros, MeanMighell

recalc = True
mean_non_zeros_file = "mean_non_zeros.pickle"
mean_mighell_file = "mean_mighell.pickle"

class_and_filenames = [
    (MeanNoZeros, mean_non_zeros_file),
    (MeanMighell, mean_mighell_file)
]

if recalc:
    for cls, filename in class_and_filenames:
        f = cls()
        f.save_plot_data(0.0, filename)


for _, filename in class_and_filenames:

    with open(filename, 'rb') as file:
        bin_sizes, means, mse, var = pickle.load(file)

    plt.figure("Means")
    plt.semilogx(bin_sizes, means)

    plt.figure("MSE")
    plt.loglog(bin_sizes, mse)

    plt.figure("Var")
    plt.loglog(bin_sizes, var)

plt.show()