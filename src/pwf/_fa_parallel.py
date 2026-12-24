"""
The random eigenvalues of psych::fa.parallel, drawn with R's random numbers.

rwf's compute_parallel_analysis calls psych::fa.parallel(model$r, n.obs, fm, fa = "both", n.iter).
With a correlation matrix and n.obs, psych only simulates (sim = TRUE, resample = FALSE): each of
the n.iter data sets is cor(matrix(rnorm(nsub * nvariables), nrow = nsub)), and psych keeps its
eigenvalues (C1, C2, ...) and the eigenvalues of fa(sim.cor, fm, nfactors = 1, rotate = "none",
SMC = FALSE) (F1, F2, ...).

psych runs the data sets through parallel::mclapply (Linux), with mc.cores =
getOption("mc.cores", 2L), mc.preschedule = TRUE and mc.set.seed = TRUE:

- one core (mc.cores = 1, or fewer than 2 data sets): plain lapply in the R process, so the data
  sets draw one after the other from .Random.seed, which moves on;
- several cores and L'Ecuyer-CMRG: worker c (1, 2, ...) starts from nextRNGStream applied c times
  to the .Random.seed of the call and takes data sets c, c + cores, ...; the caller's .Random.seed
  does not move;
- several cores and Mersenne-Twister (R's default): each forked worker drops .Random.seed and seeds
  itself from the clock and its process id, so R's numbers cannot be repeated, not even by R.

This module does the same with pwf's session generator (pwf.set_seed(s) is set.seed(s)). MC_CORES
plays R's option mc.cores; it is 1, as options(mc.cores = 1), which repeats rwf's numbers under
either generator kind.

Private module: compute_parallel_analysis of glm_efa.py calls it.
"""
import numpy as np

try:
    from ._efa import fa_values
    from ._r_random import RRandom, get_rng, next_rng_stream
except ImportError:
    from _efa import fa_values
    from _r_random import RRandom, get_rng, next_rng_stream

MC_CORES = 1  # R's getOption("mc.cores") for psych's mclapply: serial, as options(mc.cores = 1)
_LECUYER = "L'Ecuyer-CMRG"


def simulated_values(n_obs, n_variables, fm, rng):
    """
    One simulated data set of psych::fa.parallel: the eigenvalues of the correlations of standard
    normal data of n_obs rows and n_variables columns, then those of the one-factor solution.

    Parameters:
    n_obs (int or float): Number of cases (R: nsub).
    n_variables (int): Number of variables.
    fm (str): Extraction method of the factor eigenvalues.
    rng (RRandom): The generator the normal numbers come from.

    Returns:
    numpy.ndarray: 2 * n_variables values, the components' eigenvalues then the factors'.

    Examples:
    >>> simulated_values(n_obs=100, n_variables=4, fm="minres", rng=RRandom(1))
    """
    # R: matrix(rnorm(nsub * nvariables), nrow = nsub, ncol = nvariables), filled by column
    rows = int(n_obs)
    draws = rng.rnorm(int(n_obs * n_variables))
    data = draws[:rows * n_variables].reshape(n_variables, rows).T
    simulated = np.corrcoef(data, rowvar=False)
    pc = np.linalg.eigvalsh(simulated)[::-1]
    return np.concatenate([pc, fa_values(r=simulated, fm=fm, nfactors=1, smc=False)])


def parallel_values(n_obs, n_variables, fm="minres", n_iter=20, mc_cores=None, rng=None):
    """
    The simulated eigenvalues of psych::fa.parallel (its "values" matrix without a resampled
    part), with the data sets spread over workers as parallel::mclapply spreads them.

    Parameters:
    n_obs (int or float): Number of cases.
    n_variables (int): Number of variables.
    fm (str, optional): Extraction method of the factor eigenvalues. Defaults to "minres".
    n_iter (int, optional): Number of data sets. Defaults to 20.
    mc_cores (int, optional): R's mc.cores. Defaults to MC_CORES (1).
    rng (RRandom, optional): The generator, R's .Random.seed. Defaults to the session's
        (pwf.get_rng()).

    Returns:
    numpy.ndarray: n_iter rows; columns C1..Cn (components) then F1..Fn (factors).

    Examples:
    >>> pwf.set_seed(1)
    >>> parallel_values(n_obs=500, n_variables=10, n_iter=5)
    """
    rng = get_rng() if rng is None else rng
    cores = MC_CORES if mc_cores is None else mc_cores
    cores = int(cores)
    if cores < 1:
        raise ValueError("'mc.cores' must be >= 1")
    n_iter_whole = int(n_iter)  # R: 1:n.iter and matrix(ncol = n.iter) drop the decimals
    if n_iter_whole < 0:  # R: vector("list", n.iter), which also drops them (-0.5 is 0)
        raise ValueError("invalid 'length' argument")
    # R: 1:n.iter is c(1, 0) for -1 < n.iter <= 0 and 1 for 0 < n.iter < 1; psych draws those
    # data sets, and then matrix(ncol = 0) cannot hold them
    too_long = n_iter_whole == 0
    n_iter = n_iter_whole if not too_long else 2 if n_iter <= 0 else 1
    if too_long:
        parallel_values(n_obs, n_variables, fm, n_iter, cores, rng)
        raise ValueError("data is too long")
    values = np.empty((n_iter, 2 * n_variables))
    # mc.reset.stream(): the streams of the workers start from the caller's state
    seed = rng.random_seed if rng.kind == _LECUYER else None
    cores = min(cores, n_iter)
    if n_iter < 2 or cores < 2:
        for i in range(n_iter):
            values[i] = simulated_values(n_obs, n_variables, fm, rng)
        return values
    for core in range(cores):
        if seed is not None:  # mc.advance.stream() and mc.set.stream()
            seed = next_rng_stream(seed)
            worker = RRandom(kind=_LECUYER)
            worker.random_seed = seed
        else:  # Mersenne-Twister: the forked worker seeds itself from the clock and its pid
            worker = RRandom(kind=rng.kind)
        for i in range(core, n_iter, cores):
            values[i] = simulated_values(n_obs, n_variables, fm, worker)
    return values
