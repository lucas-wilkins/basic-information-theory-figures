import numpy as np
from numpy.random import Generator
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import pickle

class FittingModel:

    objective_name = "Unknown"
    parameter_name = "Unknown"

    def __init__(self,
                 rng: Generator | None = None,
                 n_points: int=1000,
                 n_runs: int=1000,
                 standard_deviation: float = 100.0,
                 resolution: float = 100.0,
                 low: float = -10_000.0,
                 high: float = 10_000.0):

        if rng is None:
            rng = np.random.default_rng(153)

        self.rng = rng
        self.n_points = n_points

        self.standard_deviation = standard_deviation
        self.resolution = resolution

        self.low = low
        self.high = high

        self.n_runs = n_runs

        self.points = [
            rng.normal(loc=0, scale=1, size=n_points) * (standard_deviation + resolution)
            for _ in range(n_runs)]

    @property
    def name(self) -> str:
        return self.objective_name + " " + self.parameter_name + " Estimator"

    def bin_edges_sizes_and_centers(self, n_bins_per_resolution_standard_deviation):

        bin_size = self.resolution / n_bins_per_resolution_standard_deviation

        low_n_bins = int(self.low / bin_size)
        high_n_bins = int(np.round(self.high / bin_size))

        n_bins = high_n_bins - low_n_bins + 1

        low = low_n_bins * bin_size
        high = high_n_bins * bin_size

        bin_edges = np.linspace(low, high, n_bins) + self.rng.random() * bin_size
        bin_centres = 0.5*(bin_edges[:-1] + bin_edges[1:])
        bin_sizes = bin_edges[1:] - bin_edges[:-1]

        return bin_edges, bin_sizes, bin_centres
    def binned(self, n_bins_per_resolution_standard_deviation):


        bin_data = []

        for point_set in self.points:
            bin_edges, bin_sizes, bin_centres = self.bin_edges_sizes_and_centers(n_bins_per_resolution_standard_deviation)

            bin_datum, _ = np.histogram(point_set, bins=bin_edges)
            bin_datum = np.array(bin_datum, dtype=float)
            bin_datum /= np.sum(bin_datum)

            bin_data.append((bin_centres, bin_sizes, bin_datum))

        return bin_data

    def plot_raw_data(self, rel_bin_size):
        binned_data = self.binned(1 / rel_bin_size)
        for centres, sizes, hist in binned_data:
            plt.plot(centres, hist, alpha=0.1)

        plt.show()
    def objective_function(self, bin_centres, bin_sizes, bin_data, parameter) -> np.ndarray:
        raise NotImplementedError()

    def d_objective_function(self, bin_centres, bin_sizes, bin_data, parameter) -> np.ndarray:
        raise NotImplementedError()

    def likelihood(self, bin_centres, parameter) -> np.ndarray:
        raise NotImplementedError()

    def d_likelihood(self, bin_centres, parameter) -> np.ndarray:
        raise NotImplementedError()

    def fisher_information(self):
        raise NotImplementedError()

    def unbinned_mle(self):
        raise NotImplementedError()

    def check_likelihood_derivative(self,
                                    bin_centre: float = 0,
                                    parameter_low: float=-1000,
                                    parameter_high: float=1000,
                                    n_bins: int=1000,
                                    offset=0.0):


        est_edges = np.linspace(parameter_low, parameter_high, n_bins+1)
        est_centres = 0.5*(est_edges[1:] + est_edges[:-1])

        d_parameter = est_edges[1:] - est_edges[:-1]

        l = np.array([self.likelihood(np.array([bin_centre], dtype=float), x) for x in est_edges]).reshape(-1)
        dl = (l[1:] - l[:-1])/d_parameter

        dl_calc = np.array([self.d_likelihood(np.array([bin_centre], dtype=float), x) for x in est_centres]).reshape(-1)

        plt.plot(est_centres, dl - offset/2)
        plt.plot(est_centres, dl_calc + offset/2)

        plt.show()

    def plottable_objective(self, parameter_values, bin_size_relative_to_resolution):
        curves = []
        binned_data = self.binned(1 / bin_size_relative_to_resolution)
        for bin_centres, bin_sizes, hist in binned_data:
            data = np.array([self.objective_function(bin_centres, bin_sizes, hist, parameter)
                                for parameter in parameter_values])

            curves.append(data)

        return curves

    def bin_sweep(self, bin_sizes_relative_to_resolution: np.ndarray, ground_truth: float):
        sizes = []
        means = []
        variances = []
        mse = []

        for i, rel_bin_size in enumerate(bin_sizes_relative_to_resolution):
            print("Value",i+1,"of",len(bin_sizes_relative_to_resolution),"- rel size:", rel_bin_size)

            estimations = []
            binned_data = self.binned(1/rel_bin_size)
            for bin_centres, bin_sizes, hist in binned_data:
                def f(parameter):
                    return self.objective_function(bin_centres, bin_sizes, hist, parameter)

                def jac(parameter):
                    return self.d_objective_function(bin_centres, bin_sizes, hist, parameter)

                #options = {"maxiter": 150, "gtol": -1, "eps": 1e-12}
                options = {}
                est = minimize(f, jac=jac, x0=np.array([ground_truth]), options=options)

                if est.success and est.x[0] != ground_truth:
                    estimations.append(est.x[0])

            if len(estimations) > 1:
                sizes.append(rel_bin_size)
                means.append(np.mean(estimations))
                mse.append(np.mean((np.array(estimations) - ground_truth)**2))
                variances.append(np.var(estimations))

        return sizes, means, mse, variances

    def save_plot_data(self, ground_truth, filename):
        relative_bin_size = 10**np.linspace(-2.0, 0.5, 101)

        with open(filename, 'wb') as file:
            pickle.dump(self.bin_sweep(relative_bin_size, ground_truth), file)

    def check_objective_derivative(self,
                                    parameter_low: float = -1000,
                                    parameter_high: float = 1000,
                                    n_bins: int = 1000,
                                    data_binning = 0.1,
                                    offset=0.0):

        bin_data = self.binned(data_binning)
        bin_centres, bin_sizes, bin_data = bin_data[0]

        est_edges = np.linspace(parameter_low, parameter_high, n_bins + 1)
        est_centres = 0.5 * (est_edges[1:] + est_edges[:-1])

        d_parameter = est_edges[1:] - est_edges[:-1]

        l = np.array([self.objective_function(bin_centres, bin_sizes, bin_data, x)
                      for x in est_edges]).reshape(-1)
        dl = (l[1:] - l[:-1]) / d_parameter

        dl_calc = np.array(
            [self.d_objective_function(bin_centres, bin_sizes, bin_data, x)
             for x in est_centres]).reshape(-1)

        plt.plot(est_centres, dl - offset / 2)
        plt.plot(est_centres, dl_calc + offset / 2)

        plt.show()

class LeastSquaresNoZeros(FittingModel):
    objective_name = "'No Zeros' Least Squares"
    def objective_function(self, bin_centres, bin_sizes, bin_data, parameter):
        non_zero = bin_data != 0
        non_zero_bin_data = bin_data[non_zero]

        return np.sum((self.likelihood(bin_centres[non_zero], parameter)*bin_sizes[non_zero] - non_zero_bin_data)**2 / non_zero_bin_data)

    def d_objective_function(self, bin_centres, bin_sizes, bin_data, parameter):
        non_zero = bin_data != 0
        non_zero_bin_data = bin_data[non_zero]

        return np.sum(
            (2.0/non_zero_bin_data) *
            (self.likelihood(bin_centres[non_zero], parameter)*bin_sizes[non_zero] - non_zero_bin_data) *
            self.d_likelihood(bin_centres[non_zero], parameter)*bin_sizes[non_zero])

class LeastSquaresMighell(FittingModel):
    objective_name = "Mighell Least Squares"
    def objective_function(self, bin_centres, bin_sizes, bin_data, parameter):
        min_y_1 = 1.0 - np.array(bin_data == 0, dtype=float) # zero if y=0, one_otherwise
        counts = bin_data * self.n_points

        return np.sum((self.likelihood(bin_centres, parameter)*self.n_points*bin_sizes - counts - min_y_1)**2 / \
                      (counts + 1))

    def d_objective_function(self, bin_centres, bin_sizes, bin_data, parameter):

        min_y_1 = 1.0 - np.array(bin_data == 0, dtype=float) # zero if y=0, one_otherwise
        counts = bin_data * self.n_points

        return 2*np.sum(
            (self.n_points/(counts+1)) *
            (self.likelihood(bin_centres, parameter)*self.n_points*bin_sizes - counts - min_y_1) *
            self.d_likelihood(bin_centres, parameter)*bin_sizes)

class LeastSquaresBayes(FittingModel):
    """ Use the Jeffreys' prior based Bayes estimate for the rate parameter (add 1/2 to counts)"""
    objective_name = "Jeffreys' Prior Bayes Least Squares"

    def objective_function(self, bin_centres, bin_sizes, bin_data, parameter):

        return np.sum((self.likelihood(bin_centres, parameter)*bin_sizes - (bin_data + 0.5/self.n_points))**2 / (bin_data + 0.5/self.n_points))

    def d_objective_function(self, bin_centres, bin_sizes, bin_data, parameter):

        return np.sum(
            (2.0/(bin_data + 0.5/self.n_points)) *
            (self.likelihood(bin_centres, parameter)*bin_sizes - (bin_data + 0.5/self.n_points)) *
            self.d_likelihood(bin_centres, parameter)*bin_sizes)

class MLE(FittingModel):
    objective_name = "Poisson Likelihood MLE"
    def objective_function(self, bin_centres, bin_sizes, bin_data, parameter) -> np.ndarray:
        lam = self.likelihood(bin_centres, parameter) * bin_sizes * self.n_points

        big_enough = lam > 1e-100
        lam = lam[big_enough]

        return -np.sum(bin_data[big_enough]*self.n_points*np.log(lam) - lam)
        # return -np.sum(bin_data*self.n_points*np.log(lam) - lam)

    def d_objective_function(self, bin_centres, bin_sizes, bin_data, parameter) -> np.ndarray:
        scale = bin_sizes * self.n_points
        lam = self.likelihood(bin_centres, parameter) * scale
        dlam = self.d_likelihood(bin_centres, parameter) * scale

        big_enough = lam > 1e-100
        lam = lam[big_enough]
        dlam = dlam[big_enough]

        return -np.sum(dlam * ((bin_data[big_enough]*self.n_points - lam)/lam))
        # return -np.sum(dlam * ((bin_data*self.n_points - lam)/lam))

class MeanFit(FittingModel):
    parameter_name = "Mean"
    def likelihood(self, bin_centres, parameter):
        sigma = self.resolution + self.standard_deviation
        return np.exp(-0.5*((bin_centres - parameter)/sigma)**2) / (sigma*np.sqrt(2*np.pi))

    def d_likelihood(self, bin_centres, parameter):
        sigma = self.resolution + self.standard_deviation
        return self.likelihood(bin_centres, parameter) * ((bin_centres - parameter)/(sigma**2))

    def fisher_information(self):
        return self.n_points/(self.resolution + self.standard_deviation)**2

    def unbinned_mle(self):
        return np.var([np.mean(points) for points in self.points])

class SigmaFit(FittingModel):
    parameter_name = "Standard Deviation"
    def likelihood(self, bin_centres, parameter):
        sigma = self.resolution + parameter
        return np.exp(-0.5*(bin_centres/sigma)**2) / (sigma*np.sqrt(2*np.pi))

    def d_likelihood(self, bin_centres, parameter):
        sigma = self.resolution + parameter
        return self.likelihood(bin_centres, parameter) * ((bin_centres**2 - sigma**2)/(sigma**3))

    def fisher_information(self):
        return 2*self.n_points/(self.resolution + self.standard_deviation)**2

    def unbinned_mle(self):
        return np.var([np.std(points) - (self.resolution + self.standard_deviation) for points in self.points])


class MeanNoZeros(MeanFit, LeastSquaresNoZeros):
    pass

class MeanMighell(MeanFit, LeastSquaresMighell):
    pass
class MeanBayes(MeanFit, LeastSquaresBayes):
    pass

class MeanMLE(MeanFit, MLE):
    pass

class SigmaNoZeros(SigmaFit, LeastSquaresNoZeros):
    pass

class SigmaMighell(SigmaFit, LeastSquaresMighell):
    pass

class SigmaBayes(SigmaFit, LeastSquaresBayes):
    pass

class SigmaMLE(SigmaFit, MLE):
    pass

if __name__ == "__main__":
    # MeanNoZeros().check_likelihood_derivative(offset=1e-7)
    # SigmaNoZeros().check_likelihood_derivative(parameter_low=0, parameter_high=500, offset=1e-7)

    # SigmaNoZeros().check_objective_derivative(parameter_low=0, parameter_high=500, offset=1e-7)

    # SigmaMighell().check_objective_derivative(offset=1)
    # SigmaBayes().check_objective_derivative(offset=1)
    # SigmaMLE().check_objective_derivative(parameter_low=0, parameter_high=500, offset=1e1)

    MeanNoZeros().plot_raw_data(0.5)
