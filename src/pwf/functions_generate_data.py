# -*- coding: utf-8 -*-
"""
Python port of R rwf::FUNCTIONS_GENERATE_DATA.R. Random draws come from
pwf's R-compatible generator (pwf.get_rng(), seeded by pwf.set_seed()), called
in the same order as rwf's R code, so after pwf.set_seed(s) the values, and the
generator state afterwards, equal those of set.seed(s) and the rwf function
(checked in tests/test_rng_gendata.py; the shapes, names and types in
tests/test_functions_generate_data.py). The one exception is the eigenvectors
of simulate_correlation_from_sample: they equal R's only with the same LAPACK
(see that function).

Note: `functions_generic.py` already has differently-shaped versions of
several of these ideas (generate_normal/generate_uniform instead of a
single generate_data(type=...) dispatcher, generate_factor_exact/
generate_factor_randomized instead of generate_factor(type=...), etc.).
This file instead mirrors the R names/signatures exactly, matching the
"new self-contained file with full R parity" pattern used for the other
recent ports (functions.py, functions_environment.py,
functions_train_test_full.py) — these names will shadow the
functions_generic.py versions if both are wildcard-imported together.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import string
import numpy as np
import pandas as pd
import scipy.linalg

try:
    from ._rcompat import r_colon as _r_colon  # R's start:end
    from ._r_random import get_rng, set_seed
except ImportError:
    from _rcompat import r_colon as _r_colon
    from _r_random import get_rng, set_seed
##########################################################################################
# GENERATE RANDOM NUMBERS
##########################################################################################
def _r_sample_pool(x):
    """The pool R's sample(x) draws from: 1..x when x is a single number >= 1, else x itself."""
    x = list(np.atleast_1d(x))
    if len(x) == 1 and isinstance(x[0], (int, float, np.integer, np.floating)) and x[0] >= 1:
        return list(range(1, int(x[0]) + 1))
    return x


def _r_sample(x, size, replace=False):
    """R's sample(x, size, replace) on the session's generator, as an array: sample.int on the
    pool of _r_sample_pool (so a single number n >= 1 means 1..n) and the pool indexed."""
    pool = np.asarray(_r_sample_pool(x))
    return pool[get_rng().sample_int(len(pool), size, replace) - 1]


# rwf starts from data.frame(matrix(NA, ncol = ncols, nrow = nrows)): a data.frame of a one-column matrix is
# named after the call that made it, so with ncols = 1 the column is not "X1" but this (an rwf artefact)
_R_ONE_COLUMN_NAME = "matrix.NA..ncol...ncols..nrow...nrows."


def generate_data(nrows=10, ncols=5, mean=0, sd=1, min=1, max=5, type="normal"):
    """
    Generate a data frame of random numbers, normally or uniformly
    distributed.

    Parameters:
    nrows (int, optional): Number of rows. Defaults to 10.
    ncols (int, optional): Number of columns. Defaults to 5.
    mean (float, optional): Mean of the normal distribution. Only used
        with type="normal". Defaults to 0.
    sd (float, optional): Standard deviation of the normal distribution.
        Only used with type="normal". Defaults to 1.
    min (int, optional): Minimum of the uniform distribution (inclusive).
        Only used with type="uniform". Defaults to 1.
    max (int, optional): Maximum of the uniform distribution (inclusive).
        Only used with type="uniform". Defaults to 5. As in rwf the values
        are drawn from R's min:max (min, min + 1, ... up to max), so
        min=1.5, max=4 draws from 1.5, 2.5, 3.5, and, as R's sample(), a
        single value n >= 1 (min == max) draws from 1..n.
    type (str, optional): "normal" or "uniform". Defaults to "normal".

    Returns:
    pandas.DataFrame: nrows x ncols of random values, columns named
    "X1".."Xncols". Any other type gives all-missing columns, as in rwf.
    With ncols = 1 the column is named "matrix.NA..ncol...ncols..nrow...nrows.",
    as in rwf (R's data.frame() names a one-column matrix after the call that
    made it; an rwf artefact, copied on purpose).

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)  # as set.seed(1) in R: the draws equal rwf's
    >>> generate_data(nrows=10, ncols=5, mean=0, sd=1, type="normal")
    >>> generate_data(nrows=10, ncols=5, min=1, max=5, type="uniform")
    """
    columns = [_R_ONE_COLUMN_NAME] if ncols == 1 else [f"X{i+1}" for i in range(ncols)]
    if type == "normal":
        # one rnorm(nrows) per column, in column order, as rwf's sapply
        data = np.empty((nrows, ncols))
        for j in range(ncols):
            data[:, j] = get_rng().rnorm(nrows, mean, sd)
    elif type == "uniform":
        pool = np.asarray(_r_sample_pool(_r_colon(min, max)))
        data = np.empty((nrows, ncols), dtype=pool.dtype)
        for j in range(ncols):
            data[:, j] = pool[get_rng().sample_int(len(pool), nrows, True) - 1]
    else:
        data = np.full((nrows, ncols), np.nan)
    return pd.DataFrame(data, columns=columns)
##########################################################################################
# GENERATE FACTOR
##########################################################################################
def generate_factor(vector=None, nrows=2, ncols=10, type="random"):
    """
    Generate a data frame (or single factor) of categorical values
    sampled from a pool, either randomly or balanced across levels.

    Parameters:
    vector (list, optional): Pool of factor levels. Defaults to ["A".."E"].
    nrows (int, optional): Number of rows. For type="balanced", nrows
        should be divisible by len(vector). Defaults to 2.
    ncols (int, optional): Number of columns. When ncols=1, a single
        categorical Series (no name) is returned instead of a DataFrame, as
        R returns a single factor.
        Defaults to 10.
    type (str, optional): "random" (sample independently with
        replacement) or "balanced" (each level appears exactly
        nrows/len(vector) times per column). Defaults to "random". Any
        other type gives columns of 0 rows and draws nothing, as in rwf.

    Returns:
    pandas.DataFrame or pandas.Series: Categorical columns "X1".."Xncols",
    nrows x ncols, with categories in the order of `vector` (or a single
    Series when ncols=1).

    Examples:
    >>> import pwf
    >>> pwf.set_seed(3)
    >>> generate_factor(vector=list("ABCDE"), ncols=5, nrows=10, type="random")
    >>> generate_factor(vector=list("ABCDE"), ncols=5, nrows=10, type="balanced")
    >>> generate_factor(vector=list("ABCDE"), ncols=1, nrows=10, type="balanced")
    """
    if vector is None:
        vector = list(string.ascii_uppercase[:5])

    data = {}
    for j in range(ncols):
        if type == "balanced":
            col = np.repeat(vector, nrows // len(vector))
        elif type == "random":
            col = _r_sample(vector, nrows, True)
        else:  # rwf only fills `df <- factor()` for these two: any other type leaves every column empty
            col = np.array([], dtype=object)
        data[f"X{j+1}"] = pd.Categorical(col, categories=vector)

    result = pd.DataFrame(data)
    if ncols == 1:
        return result.iloc[:, 0].rename(None)
    return result
##########################################################################################
# GENERATE RANDOM STRING
##########################################################################################
def generate_string(vector=None, vector_length=1, nchar=5):
    """
    Generate random strings by sampling characters from a pool.

    Parameters:
    vector (list, optional): Character pool. Defaults to uppercase +
        lowercase letters + digits.
    vector_length (int, optional): Number of strings to generate. Defaults to 1.
        As rwf's 1:vector_length, 0 still draws two strings and returns one
        (an rwf quirk, copied).
    nchar (int, optional): Length of each string. Defaults to 5.

    Returns:
    list of str: `vector_length` random strings, each `nchar` characters long.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(4)
    >>> generate_string(nchar=10)
    >>> generate_string(nchar=10, vector_length=10)
    """
    if vector is None:
        vector = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    # rwf loops `for (i in 1:vector_length)`: 0 is 1, 0 (two draws, one string) and a negative length counts
    # down, and result[0] <- or result[-k] <- is a no-op or writes every string but the k-th
    result = []
    for i in _r_colon(1, vector_length):
        text = "".join(_r_as_character(v) for v in _r_sample(vector, nchar, True))
        if i > 0:
            result.append(text)
        elif i < 0:
            result = [text if j != -i - 1 else old for j, old in enumerate(result)]
    return result
##########################################################################################
# GENERATE MULTIPLE RESPONSE VECTOR
##########################################################################################
def _r_as_character(value):
    """R's as.character for a scalar, for whole numbers: 2.0 -> "2"."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def generate_multiple_response_vector(responses=range(1, 5), responded=range(1, 5), length=10):
    """
    Simulate a multiple-response survey item (port of
    rwf::generate_multiple_response_vector): each element is a comma-separated
    string of distinct responses, drawn without replacement, with how many
    responses drawn from `responded`. Draws come from pwf.get_rng(): after
    pwf.set_seed(s) they equal R's after set.seed(s) (per element first the
    inner sample(responded, 1), then sample(responses, n)).

    Parameters:
    responses (sequence, optional): Possible responses. Defaults to 1..4. As
        in R's sample(), a single number n means 1..n.
    responded (sequence, optional): Possible numbers of responses per
        element. Defaults to 1..4. A single number n means 1..n.
    length (int, optional): Number of elements. Defaults to 10. As rwf's
        1:length, 0 gives two elements (an rwf quirk, copied).

    Returns:
    list of str: length strings such as "3, 1".

    Examples:
    >>> import pwf
    >>> pwf.set_seed(5)
    >>> generate_multiple_response_vector(responses=range(1, 5), responded=range(1, 5), length=10)
    >>> generate_multiple_response_vector(responses=["a", "b", "c"], responded=[1, 2], length=5)
    """
    responses = _r_sample_pool(responses)
    responded = _r_sample_pool(responded)
    result = []
    for _ in _r_colon(1, length):  # rwf's 1:length, so length = 0 gives two elements (1, 0), as in R
        # R forces the inner sample(responded, 1) first, then sample(responses, n)
        n = int(responded[get_rng().sample_int(len(responded), 1)[0] - 1])
        drawn = get_rng().sample_int(len(responses), n) - 1
        result.append(", ".join(_r_as_character(responses[i]) for i in drawn))
    return result


def generate_multiple_responce_vector(responces=None, responded=None, length=10):
    """Earlier pwf name of generate_multiple_response_vector, kept so existing code keeps working."""
    return generate_multiple_response_vector(responses=range(1, 5) if responces is None else responces,
                                             responded=range(1, 5) if responded is None else responded,
                                             length=length)
##########################################################################################
# SIMULATE CORRELATION MATRIX
##########################################################################################
def _default_correlation_matrix(n):
    """
    rwf's default target: symmetric_matrix(as.matrix(generate_data(ncols = n,
    nrows = n, min = 0.1, max = 1, type = "uniform"))) with a unit diagonal.
    R's 0.1:1 is the single value 0.1, so every off-diagonal cell is 0.1.
    """
    # R draws n*n values from the one-element pool, one unif_rand each, so the draws are made
    # even though every value is 0.1 (they keep the stream in step with R's)
    m = generate_data(ncols=n, nrows=n, min=0.1, max=1, type="uniform").to_numpy(dtype=float)
    m = np.tril(m) + np.tril(m, -1).T  # symmetric_matrix(): lower triangle copied up
    np.fill_diagonal(m, 1)
    return m


def generate_correlation_matrix(correlation_matrix=None, nrows=10):
    """
    Generate a data frame whose columns reproduce a target correlation
    structure, via Cholesky decomposition (data = t(chol(R)) %*% Z).

    Parameters:
    correlation_matrix (array-like or pandas.DataFrame, optional): Symmetric
        positive-definite matrix of the desired correlations. If None, rwf's default is used: an nrows x nrows
        matrix with 0.1 off the diagonal and 1 on it (rwf builds it from
        generate_data(min = 0.1, max = 1, type = "uniform"), and R's 0.1:1
        is the single value 0.1).
    nrows (int, optional): Number of observations to generate. Defaults to 10.

    Returns:
    pandas.DataFrame: nrows x ncol(correlation_matrix), columns named after
    the matrix's columns when it is a DataFrame (R keeps its colnames),
    "X1".."Xn" otherwise. With one variable and no column names R names the
    column "t.r." (data.frame() of a one-column matrix, an rwf artefact copied
    on purpose), and with the default matrix and nrows = 1 the name of
    generate_data()'s one column. Reproduced correlations approximate the target matrix,
    with accuracy improving as nrows increases.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(6)
    >>> df = pd.DataFrame([[1, .999], [.999, 1]])
    >>> data = generate_correlation_matrix(df.to_numpy(), nrows=100)
    >>> data.corr()
    """
    columns = None
    if correlation_matrix is None:
        correlation_matrix = _default_correlation_matrix(nrows)
        # the default matrix carries the column names of generate_data(), so nrows = 1 gets its artefact name
        columns = [_R_ONE_COLUMN_NAME] if nrows == 1 else None
    if isinstance(correlation_matrix, pd.DataFrame):
        # a frame numbered 0, 1, ... has no names of its own, as an R matrix without colnames
        columns = None if correlation_matrix.columns.equals(pd.RangeIndex(correlation_matrix.shape[1])) \
            else list(correlation_matrix.columns)
    correlation_matrix = np.atleast_2d(np.asarray(correlation_matrix, dtype=float))  # chol(4) is a 1 x 1 matrix
    if correlation_matrix.size == 0:
        raise ValueError("'a' must have dims > 0")  # R's chol() of an empty matrix
    if columns is None and correlation_matrix.shape[0] == 1:
        columns = ["t.r."]  # R's data.frame(t(r)) of a one-column matrix without column names

    # numpy's cholesky returns lower-triangular L (L @ L.T = Sigma), the
    # transpose of R's chol() upper-triangular convention (t(U) %*% U = Sigma)
    # — using the wrong one would silently reproduce the wrong correlations.
    L = np.linalg.cholesky(correlation_matrix)
    nvars = L.shape[0]
    # rnorm(nvars * nrows) fills matrix(nrow = nvars, ncol = nrows) column by column
    z = get_rng().rnorm(nvars * nrows).reshape((nvars, nrows), order="F")
    r = L @ z
    return pd.DataFrame(r.T, columns=columns or [f"X{i+1}" for i in range(nvars)])
##########################################################################################
# SIMULATE DATA FROM SAMPLE
##########################################################################################
def _r_cov_pairwise(x):
    """
    R's cov(x, use = "pairwise.complete.obs"): for each pair the means over the rows where both
    are present, then sum((x - mx) * (y - my)) / (n - 1), accumulated in extended precision as
    cov.c does. The last bits matter: the signs of LAPACK's eigenvectors (and so every simulated
    number) depend on them, and numpy's/pandas' covariance differs from R's in the last bit.
    """
    x = np.asarray(x, dtype=float)
    p = x.shape[1]
    ok = ~np.isnan(x)
    out = np.full((p, p), np.nan)
    for i in range(p):
        for j in range(i + 1):
            both = ok[:, i] & ok[:, j]
            nobs = int(both.sum())
            if nobs < 2:
                continue
            xi = x[both, i].astype(np.longdouble)
            xj = x[both, j].astype(np.longdouble)
            xm = np.longdouble(0)
            ym = np.longdouble(0)
            for v in xi:  # sequential sums, as R's loop
                xm += v
            for v in xj:
                ym += v
            xm /= nobs
            ym /= nobs
            total = np.longdouble(0)
            for a, b in zip(xi - xm, xj - ym):
                total += a * b
            out[i, j] = out[j, i] = float(total / (nobs - 1))
    return out


_REFERENCE_LAPACK = []  # cache: [] = not looked for yet, [None] = not found, [dsyevr] = loaded


def _reference_lapack():
    """The dsyevr of the system's reference LAPACK, calling the reference BLAS, or None.

    The signs of the eigenvectors that dsyevr returns depend on the BLAS under it: R built on the
    reference BLAS/LAPACK (the Debian/Ubuntu `libblas3` + `liblapack3` packages) gives different signs
    from the OpenBLAS that numpy/scipy carry. Both libraries are loaded with glibc's dlmopen() into a
    link-map namespace of their own. There the reference LAPACK calls the reference BLAS even when another
    libblas.so.3 is already in the process (R's, loaded by rpy2; on Ubuntu it is OpenBLAS's), and an R loaded
    later keeps its own BLAS (a library loaded with RTLD_GLOBAL would be taken in its place). None where
    there is no dlmopen() (macOS, Windows) or no reference LAPACK.
    """
    if not _REFERENCE_LAPACK:
        found = None
        try:
            import ctypes
            import glob
            blas = sorted(glob.glob("/usr/lib/*/blas/libblas.so.3"))
            lapack = sorted(glob.glob("/usr/lib/*/lapack/liblapack.so.3"))
            if blas and lapack:
                libc = ctypes.CDLL(None)
                dlmopen, dlinfo, dlsym = libc.dlmopen, libc.dlinfo, libc.dlsym
                dlmopen.restype, dlmopen.argtypes = ctypes.c_void_p, [ctypes.c_long, ctypes.c_char_p, ctypes.c_int]
                dlinfo.restype, dlinfo.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
                dlsym.restype, dlsym.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]
                lm_id_newlm, rtld_now, rtld_di_lmid = -1, 2, 1
                blas_handle = dlmopen(lm_id_newlm, blas[0].encode(), rtld_now)
                namespace = ctypes.c_long()
                if blas_handle and dlinfo(blas_handle, rtld_di_lmid, ctypes.byref(namespace)) == 0:
                    # the LAPACK's libblas.so.3 is then the reference BLAS already in that namespace
                    lapack_handle = dlmopen(namespace.value, lapack[0].encode(), rtld_now)
                    address = dlsym(lapack_handle, b"dsyevr_") if lapack_handle else None
                    if address:
                        # 21 pointer arguments, then the hidden lengths of the 3 character arguments (gfortran)
                        prototype = ctypes.CFUNCTYPE(None, *([ctypes.c_void_p] * 21), *([ctypes.c_size_t] * 3))
                        found = prototype(address)
        except (AttributeError, OSError):  # no dlmopen() in this C library
            found = None
        _REFERENCE_LAPACK.append(found)
    return _REFERENCE_LAPACK[0]


def _r_eigen_symmetric(a):
    """
    R's eigen(a, symmetric = TRUE): LAPACK dsyevr (jobz "V", range "A", uplo "L", abstol 0) and the
    values in decreasing order. Calls the system's reference LAPACK when there is one (the same
    numbers as R on the reference BLAS/LAPACK) and scipy's dsyevr otherwise; the eigenvectors are
    only determined up to sign, and the sign is what the LAPACK build decides, so they equal R's
    only with the same LAPACK (R's own change with OpenBLAS or MKL).
    """
    import ctypes
    a = np.asfortranarray(a, dtype=float).copy()
    n = a.shape[0]
    dsyevr = _reference_lapack()
    if dsyevr is not None:
        c_int, c_double = ctypes.c_int, ctypes.c_double
        jobz, rng, uplo = ctypes.c_char(b"V"), ctypes.c_char(b"A"), ctypes.c_char(b"L")
        order, lower, upper, low_index, high_index, abstol = c_int(n), c_double(0), c_double(0), c_int(0), c_int(0), \
            c_double(0)
        values = np.zeros(n)
        vectors = np.zeros((n, n), order="F")
        isuppz = np.zeros(2 * n, dtype=np.int32)
        m, info = c_int(0), c_int(0)
        args = [ctypes.byref(jobz), ctypes.byref(rng), ctypes.byref(uplo), ctypes.byref(order), a.ctypes.data,
                ctypes.byref(order), ctypes.byref(lower), ctypes.byref(upper), ctypes.byref(low_index),
                ctypes.byref(high_index), ctypes.byref(abstol), ctypes.byref(m), values.ctypes.data,
                vectors.ctypes.data, ctypes.byref(order), isuppz.ctypes.data]

        def call(work, lwork, iwork, liwork):
            dsyevr(*args, work, ctypes.byref(c_int(lwork)), iwork, ctypes.byref(c_int(liwork)), ctypes.byref(info),
                   1, 1, 1)

        query_work, query_iwork = c_double(0), c_int(0)
        call(ctypes.addressof(query_work), -1, ctypes.addressof(query_iwork), -1)
        work = np.zeros(int(query_work.value))
        iwork = np.zeros(query_iwork.value, dtype=np.int32)
        call(work.ctypes.data, len(work), iwork.ctypes.data, len(iwork))
        if info.value == 0:
            return values[::-1], vectors[:, ::-1]
    values, vectors = scipy.linalg.eigh(a, lower=True, driver="evr")
    return values[::-1], vectors[:, ::-1]


def simulate_correlation_from_sample(cordata, nrows=10):
    """
    Simulate data that preserves the correlation structure of an input
    data frame, by drawing from a multivariate normal distribution
    parameterized by its sample covariance and column means.

    Parameters:
    cordata (pandas.DataFrame or array-like): Source numeric data.
        Missing values handled pairwise (pandas' default .cov() behavior).
    nrows (int, optional): Number of observations to simulate. Defaults to 10.

    Returns:
    pandas.DataFrame: nrows x ncol(cordata), with simulated values whose
    correlation structure approximates that of cordata.

    Notes:
    Follows MASS::mvrnorm on pwf's R generator, so after pwf.set_seed(s) the values equal R's after
    set.seed(s). The covariance is R's cov(use = "pairwise.complete.obs") to the last bit and the
    eigendecomposition is LAPACK's dsyevr; the sign of each eigenvector (and so the numbers) equals
    R's only with the same LAPACK: pwf uses the system's reference LAPACK when it is installed
    (the one R uses with the Debian/Ubuntu libblas3 + liblapack3 packages) and scipy's otherwise.
    R itself gives other signs on OpenBLAS or MKL. The shapes and the distribution are the same
    either way.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(7)
    >>> correlation_matrix = generate_correlation_matrix(nrows=100)
    >>> correlation_matrix.corr()
    >>> simulate_correlation_from_sample(correlation_matrix, nrows=1000).corr()
    """
    cordata = pd.DataFrame(cordata)
    values_in = cordata.to_numpy(dtype=float)
    cov = pd.DataFrame(_r_cov_pairwise(values_in), index=cordata.columns, columns=cordata.columns)
    means = cordata.mean()
    # MASS::mvrnorm: eigen(Sigma, symmetric = TRUE), X <- matrix(rnorm(p * n), n),
    # t(mu + V %*% diag(sqrt(pmax(ev, 0))) %*% t(X))
    p = cov.shape[0]
    values, vectors = _r_eigen_symmetric(cov.to_numpy())
    x = get_rng().rnorm(nrows * p).reshape((nrows, p), order="F")
    sim = means.to_numpy() + x @ np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T
    if nrows == 1:
        # R: mvrnorm(1, ...) drops to a vector, so data.frame() gives p rows x 1 column
        # (row names = variable names, R's deparsed column name).
        return pd.DataFrame(
            {"MASS..mvrnorm.nrows..Sigma...cordata_cov..mu...cordata_means.": sim[0]},
            index=cordata.columns)
    return pd.DataFrame(sim, columns=cordata.columns)
##########################################################################################
# SIMULATE MISSING DATA
##########################################################################################
def generate_missing(df, missing=5):
    """
    Introduce missing values into a numeric vector or data frame: a
    fixed number of positions are replaced with NaN, independently per
    column for a data frame.

    Parameters:
    df (array-like, pandas.Series or pandas.DataFrame): Vector or data
        frame; text columns are allowed, as in R.
    missing (int, optional): Number of values to replace with NaN, per
        vector or per column. Must not exceed the vector length /
        nrow(df). Defaults to 5.

    Returns:
    Same type as `df` (a numpy array for a list), with `missing` values per
    vector or column replaced by NaN; integer columns become floats, text
    and factors keep their type, logical columns stay TRUE/FALSE (as
    objects). A column name that occurs twice always writes to its first
    column, as rwf's loop over names(df). A copy: the input is not modified.

    Examples:
    >>> import numpy as np
    >>> import pwf
    >>> pwf.set_seed(8)
    >>> generate_missing(pwf.get_rng().rnorm(10), missing=5)
    >>> generate_missing(generate_data(nrows=10, ncols=2), missing=5)
    """
    def with_missing_type(column):
        """The column's type able to hold NA: factors stay factors, logicals stay TRUE/FALSE (object here,
        pandas' bool cannot hold NaN), whole numbers become floats."""
        if isinstance(column.dtype, pd.CategoricalDtype):
            return column
        return column.astype(float) if column.dtype.kind in "iu" else column.astype(object)

    if isinstance(df, pd.DataFrame):
        result = df.copy()
        n = len(result)
        names = list(result.columns)
        for name in names:
            idx = get_rng().sample_int(n, missing) - 1
            # rwf loops over names(df) and writes df[rows, name]: a repeated name always reaches its first column
            j = names.index(name)
            column = with_missing_type(result.iloc[:, j].copy())
            column.iloc[idx] = np.nan
            result.isetitem(j, column if isinstance(column.dtype, pd.CategoricalDtype) else column.infer_objects())
        return result
    if isinstance(df, pd.Series):
        result = with_missing_type(df)
        result.iloc[get_rng().sample_int(len(result), missing) - 1] = np.nan
        return result if isinstance(result.dtype, pd.CategoricalDtype) else result.infer_objects()
    arr = np.array(df)
    if arr.ndim > 1:
        # R: a matrix has dim, so the data-frame branch runs on names(df) = NULL:
        # nothing is sampled and the matrix comes back unchanged.
        return arr.copy()
    arr = arr.astype(float) if arr.dtype.kind in "iufb" else arr.astype(object)
    idx = get_rng().sample_int(len(arr), missing) - 1
    arr[idx] = np.nan
    return arr
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    np.random.seed(42)  # only for numpy demo data; the generate_* functions draw from pwf's generator
    import pwf
    pwf.set_seed(42)

    print("=" * 80, "\ngenerate_data\n", "=" * 80, sep="")
    print(generate_data(nrows=5, ncols=3, mean=0, sd=1, type="normal"))
    print()
    print(generate_data(nrows=5, ncols=3, min=1, max=5, type="uniform"))

    print("\n" + "=" * 80, "\ngenerate_factor\n", "=" * 80, sep="")
    print(generate_factor(vector=list("ABCDE"), ncols=3, nrows=10, type="random"))
    print()
    print(generate_factor(vector=list("ABCDE"), ncols=3, nrows=10, type="balanced"))
    print()
    print(generate_factor(vector=list("ABCDE"), ncols=1, nrows=10, type="balanced"))

    print("\n" + "=" * 80, "\ngenerate_string\n", "=" * 80, sep="")
    print(generate_string(nchar=10, vector_length=5))

    print("\n" + "=" * 80, "\ngenerate_multiple_response_vector\n", "=" * 80, sep="")
    print(generate_multiple_response_vector(responses=[1, 2, 3, 4], responded=[1, 2, 3, 4], length=10))

    print("\n" + "=" * 80, "\ngenerate_correlation_matrix\n", "=" * 80, sep="")
    target = np.array([[1, .9], [.9, 1]])
    simulated = generate_correlation_matrix(target, nrows=2000)
    print("target:\n", target)
    print("reproduced (should be close to target):\n", simulated.corr().to_numpy())

    print("\n" + "=" * 80, "\nsimulate_correlation_from_sample\n", "=" * 80, sep="")
    sampled = simulate_correlation_from_sample(simulated, nrows=2000)
    print("reproduced from sample (should also be close to target):\n", sampled.corr().to_numpy())

    print("\n" + "=" * 80, "\ngenerate_missing\n", "=" * 80, sep="")
    print(generate_missing(generate_data(nrows=10, ncols=2), missing=3))
