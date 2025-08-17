import pickle
import matplotlib.pyplot as plt

from fitting_models import SigmaNoZeros, SigmaMighell, FittingModel, SigmaBayes, SigmaMLE


sigma_non_zeros_file = "sigma_non_zeros.pickle"
sigma_mighell_file = "sigma_mighell.pickle"
sigma_bayes_file = "sigma_bayes.pickle"
sigma_mle_file = "sigma_mle.pickle"

class_filename_recalc = [
    (SigmaNoZeros, sigma_non_zeros_file, False),
    (SigmaMighell, sigma_mighell_file, False),
    (SigmaBayes, sigma_bayes_file, False),
    (SigmaMLE, sigma_mle_file, False)
]

if __name__ == "__main__":
    # raise RuntimeError("Disable me to run")

    for cls, filename, recalc in class_filename_recalc:
        if recalc:
            f = cls(n_runs=1000)
            f.save_plot_data(f.standard_deviation, filename)


    for _, filename, _ in class_filename_recalc:

        with open(filename, 'rb') as file:
            bin_sizes, means, mse, var = pickle.load(file)

        plt.figure("Means")
        plt.semilogx(bin_sizes, means)

        plt.figure("MSE")
        plt.loglog(bin_sizes, mse)

        plt.figure("Var")
        plt.loglog(bin_sizes, var)

    plt.show()