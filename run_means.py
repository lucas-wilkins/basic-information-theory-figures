import pickle
import matplotlib.pyplot as plt

from fitting_models import MeanNoZeros, MeanMighell, MeanBayes, MeanMLE



mean_non_zeros_file = "mean_non_zeros.pickle"
mean_mighell_file = "mean_mighell.pickle"
mean_bayes_file = "mean_bayes.pickle"
mean_mle_file = "mean_mle.pickle"

class_filename_recalc = [
    (MeanNoZeros, mean_non_zeros_file, False),
    (MeanMighell, mean_mighell_file, False),
    (MeanBayes, mean_bayes_file, False),
    (MeanMLE, mean_mle_file, False)
]

if __name__ == "__main__":

    # raise RuntimeError("Disable me to run")

    for cls, filename, recalc in class_filename_recalc:
        if recalc:
            f = cls(n_runs=1000)
            f.save_plot_data(0.0, filename)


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