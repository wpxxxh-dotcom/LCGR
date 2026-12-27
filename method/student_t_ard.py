# Student-t ARD, Tipping & Lawrence (2003)
# https://inverseprobability.com/publications/files/robustBayesian.pdf
import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.optimize import brentq
from scipy.special import digamma, gammaln

_MODEL_ID = "variational_student_t_ard_scale_guarded"

CONFIG = dict(
    max_iter=500,
    tol=0.0001,
    coefficient_shape=1e-06,
    coefficient_rate=1e-06,
    initial_noise_shape=0.04,
    initial_noise_rate=0.01,
    noise_update_interval=5,
    noise_shape_min=0.001,
    noise_shape_max=10000.0,
    intercept_precision=1e-06,
    minimum_noise_scale=0.0001,
)


def gamma_entropy(shape, rate):
    return shape - np.log(rate) + gammaln(shape) + (1 - shape) * digamma(shape)


def posterior(phi, y, precision, noise_precision):
    # The extra rows encode the coefficient priors in the weighted least squares fit.
    weighted = np.sqrt(noise_precision)
    design = np.vstack((weighted[:, None] * phi, np.diag(np.sqrt(precision))))
    response = np.r_[weighted * y, np.zeros(len(precision))]

    orthogonal, triangular = qr(design, mode="economic", check_finite=False)
    mean = solve_triangular(triangular, orthogonal.T @ response, check_finite=False)
    inverse = solve_triangular(triangular, np.eye(len(precision)), check_finite=False)
    cov = inverse @ inverse.T

    # Each observation's expected squared error includes posterior uncertainty.
    projected = solve_triangular(triangular.T, phi.T, lower=True, check_finite=False)
    variance = np.sum(projected * projected, axis=0)
    residual2 = (y - phi @ mean) ** 2 + variance
    logdet_precision = 2 * np.log(np.abs(np.diag(triangular))).sum()
    return (mean, cov, residual2, float(logdet_precision))


def noise_hyperparameters(beta, log_beta):
    mean_beta = float(np.mean(beta))
    scale2 = max(1 / mean_beta, CONFIG["minimum_noise_scale"] ** 2)
    constant = 1 + np.log(scale2) + float(np.mean(log_beta)) - scale2 * mean_beta
    low, high = (CONFIG["noise_shape_min"], CONFIG["noise_shape_max"])
    f = lambda c: np.log(c) - digamma(c) + constant
    if f(low) <= 0:
        c = low
    elif f(high) >= 0:
        c = high
    else:
        c = float(brentq(f, low, high, xtol=1e-12, rtol=1e-12))
    return (c, c * scale2)


def lower_bound(
    mean, cov, residual2, logdet, alpha_shape, alpha_rate, beta_shape, beta_rate, c, d
):
    p = len(alpha_rate)
    n = len(residual2)
    dim = p + 1

    alpha = alpha_shape / alpha_rate
    log_alpha = digamma(alpha_shape) - np.log(alpha_rate)
    beta = beta_shape / beta_rate
    log_beta = digamma(beta_shape) - np.log(beta_rate)
    theta2 = mean**2 + np.diag(cov)
    fixed = CONFIG["intercept_precision"]
    log2pi = np.log(2 * np.pi)

    likelihood = 0.5 * np.sum(log_beta - log2pi - beta * residual2)
    coefficient_prior = 0.5 * (
        np.sum(log_alpha)
        + np.log(fixed)
        - dim * log2pi
        - alpha @ theta2[:p]
        - fixed * theta2[p]
    )
    a, b = (CONFIG["coefficient_shape"], CONFIG["coefficient_rate"])
    alpha_prior = (
        p * (a * np.log(b) - gammaln(a)) + (a - 1) * log_alpha.sum() - b * alpha.sum()
    )
    beta_prior = (
        n * (c * np.log(d) - gammaln(c)) + (c - 1) * log_beta.sum() - d * beta.sum()
    )

    entropy_theta = 0.5 * (dim * (1 + log2pi) - logdet)
    entropy_alpha = gamma_entropy(alpha_shape, alpha_rate).sum()
    entropy_beta = gamma_entropy(beta_shape, beta_rate).sum()
    return float(
        likelihood
        + coefficient_prior
        + alpha_prior
        + beta_prior
        + entropy_theta
        + entropy_alpha
        + entropy_beta
    )


def predict(x, y, query):
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    query = np.array(query, dtype=np.float64, copy=True)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or query.ndim != 2
        or query.shape[1] != x.shape[1]
        or len(x) < 2
        or not len(query)
    ):
        raise ValueError("Invalid conditional regression dimensions.")
    if not all(np.isfinite(v).all() for v in (x, y, query)):
        raise ValueError("Nonfinite support or query features.")

    n, p = x.shape
    if np.ptp(y) == 0:
        if float(y[0]) != 0:
            raise ValueError("Constant support must be centered by caller.")
        return (
            np.zeros(len(query)),
            dict(
                n_iter=0,
                hit_max_iter=False,
                analytic_constant_target=True,
                candidate=_MODEL_ID,
                parameters=dict(CONFIG),
                warnings=[],
            ),
        )

    # The last column is the intercept. Its precision stays fixed.
    phi = np.column_stack((x, np.ones(n)))
    qphi = np.column_stack((query, np.ones(len(query))))

    # One precision per channel (alpha) and per observation (beta).
    alpha_shape = CONFIG["coefficient_shape"] + 0.5
    alpha_rate = np.full(p, alpha_shape)
    alpha = alpha_shape / alpha_rate
    c, d = (CONFIG["initial_noise_shape"], CONFIG["initial_noise_rate"])
    beta_shape = c + 0.5
    beta_rate = np.full(n, beta_shape / (c / d))
    beta = beta_shape / beta_rate

    previous_mean = np.zeros(p + 1)
    previous_alpha = alpha.copy()
    previous_beta = beta.copy()
    previous_c, previous_d = (c, d)
    bounds = []
    converged = False
    max_drop = 0.0
    shape_boundary_updates = 0

    for iteration in range(1, CONFIG["max_iter"] + 1):
        precision = np.r_[alpha, CONFIG["intercept_precision"]]
        mean, cov, residual2, logdet = posterior(phi, y, precision, beta)
        alpha_rate = CONFIG["coefficient_rate"] + 0.5 * (
            mean[:p] ** 2 + np.diag(cov)[:p]
        )
        alpha = alpha_shape / alpha_rate
        beta_shape = c + 0.5
        beta_rate = d + 0.5 * residual2
        beta = beta_shape / beta_rate

        if iteration % CONFIG["noise_update_interval"] == 0:
            c, d = noise_hyperparameters(beta, digamma(beta_shape) - np.log(beta_rate))
            shape_boundary_updates += int(
                c in (CONFIG["noise_shape_min"], CONFIG["noise_shape_max"])
            )

        bound = lower_bound(
            mean,
            cov,
            residual2,
            logdet,
            alpha_shape,
            alpha_rate,
            beta_shape,
            beta_rate,
            c,
            d,
        )
        if (
            not np.isfinite(bound)
            or not all(np.isfinite(v).all() for v in (mean, cov, alpha, beta))
            or min(c, d) <= 0
        ):
            raise FloatingPointError("Invalid variational state.")
        if bounds:
            drop = bounds[-1] - bound
            max_drop = max(max_drop, drop)
            if drop > 1e-07 * (1 + abs(bounds[-1])):
                raise FloatingPointError(
                    f"Variational lower bound decreased by {drop}."
                )
        bounds.append(bound)

        # Compare parameters at successive noise updates.
        if iteration % CONFIG["noise_update_interval"] == 0:
            change = max(
                float(np.max(np.abs(mean - previous_mean))),
                float(np.max(np.abs(np.log(alpha / previous_alpha)))),
                float(np.max(np.abs(np.log(beta / previous_beta)))),
                abs(np.log(c / previous_c)),
                abs(np.log(d / previous_d)),
            )
            if change <= CONFIG["tol"]:
                converged = True
                break
            previous_mean = mean.copy()
            previous_alpha = alpha.copy()
            previous_beta = beta.copy()
            previous_c, previous_d = (c, d)

    result = qphi @ mean
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite query predictions.")
    return (
        result,
        dict(
            candidate=_MODEL_ID,
            parameters=dict(CONFIG),
            n_iter=iteration,
            hit_max_iter=bool(not converged and iteration == CONFIG["max_iter"]),
            parameter_stop_met=converged,
            analytic_constant_target=False,
            noise_shape=c,
            noise_rate=d,
            degrees_of_freedom=2 * c,
            noise_scale=float(np.sqrt(d / c)),
            shape_boundary_updates=shape_boundary_updates,
            coefficient_precision=alpha.tolist(),
            noise_precision_min=float(beta.min()),
            noise_precision_median=float(np.median(beta)),
            noise_precision_max=float(beta.max()),
            coefficients=mean[:p].tolist(),
            intercept=float(mean[p]),
            lower_bound_first=bounds[0],
            lower_bound_last=bounds[-1],
            lower_bound_max_drop=max_drop,
            lower_bound_trace=bounds,
            warnings=[],
        ),
    )
