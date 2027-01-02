# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_IRT_T.R: Thurstonian IRT (forced-choice and
ranking) utilities: comparison-matrix construction, rank-to-binary
recoding, the Thurstonian item characteristic curve, ML/MAP ability
scoring, and the MAP scorer of lavaan-fitted Thurstonian models.

extract_tirt_params and check_heywood work on a fitted model of pwf's
native lavaan port (_ordinal.py: thresholds, polychoric correlations,
ULSMV / WLSMV estimation with labels and linear constraints), which
reproduces thurstonianIRT::fit_TIRT_lavaan's lavaan fit
(tests/test_glm_irt_t.py); fit_tirt fits such a model from its lavaan
syntax. check_heywood also screens a cfa or sem of continuous data
(_sem.py), as rwf's example screens lavaan's cfa. No R is needed.

Renamed parameters: any R parameter named `lambda` is `lambda_` here,
since `lambda` is a reserved word in Python.

R's two commented-out functions in this source file (get_mplus_thu_3t,
tirt_diagnose) are dead code in the R original itself and are not ported.

Preserved R quirks, by design:
  - generate_unique_comparisons_index(1) has no rows: a single item has no
    comparisons to make. generate_comparisons_matrix(1) and
    rank_to_binary(..., 1) then fail with R's "subscript out of bounds",
    since rwf loops over 1:nrow(...), which is c(1, 0) for no rows.
  - rwf's loops `for (i in 2:n)` run twice when n is 1 (R's 2:1 is c(2, 1)):
    increase_index(1, items) returns three rows and cfa_icc_index(nitems, 1)
    twice nitems indices, as rwf's (_rcompat.r_colon).
  - compute_icc_thurstonian(..., plot=False) returns {"icc": ..., "plot":
    False} — i.e. the "plot" key holds the literal boolean False (not
    None) when no plot was requested, exactly mirroring R's `plot` local
    variable being returned unmodified when the `if(plot)` branch never
    executes.
  - compute_ability's ability_ml/ability_map can be arrays of length > 1
    if the likelihood/posterior has tied maxima across theta grid points
    (matching R's which(x==max(x)), which returns every tied index, not
    just the first).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
from itertools import combinations, product
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from plotnine import ggplot, aes, geom_point, geom_line, labs

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, gg_point, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, gg_point, theme_bw

try:
    from ._rcompat import (_r_dnorm, r_colon, r_label, r_make_names, r_optim_bfgs, r_number,
                           r_recycle_arrays, r_round)
except ImportError:
    from _rcompat import (_r_dnorm, r_colon, r_label, r_make_names, r_optim_bfgs, r_number,
                          r_recycle_arrays, r_round)
try:
    from ._ordinal import OrdinalSEM
    from .functions_plot import _show_plot
except ImportError:
    from _ordinal import OrdinalSEM
    from functions_plot import _show_plot
##########################################################################################
# GENERATE INDEX FOR ITEM COMPARISONS
##########################################################################################
def compute_dummy_comparisons(items):
    """
    Number of unique pairwise comparisons among `items` items.

    Parameters:
    items (int or array-like): Number of items, or several numbers, as R's
        arithmetic takes a vector.

    Returns:
    float or numpy.ndarray: items * (items - 1) / 2.

    Examples:
    >>> compute_dummy_comparisons(3)
    >>> compute_dummy_comparisons(range(1, 7))
    """
    if not np.isscalar(items):
        items = np.asarray(items, dtype=float)
    return items * (items - 1) / 2


def generate_unique_comparisons_index(items):
    """
    All (i1, i2) index pairs with i1 < i2, 1-based, for `items` items.

    Parameters:
    items (int): Number of items.

    Returns:
    pandas.DataFrame: Columns i1 and i2, one row per pair (none for one
    item). As rwf's matrix, the row names (index) are the pairs' places in
    the items x items grid rwf builds them from: 2, 3, 6 for 3 items.

    Examples:
    >>> generate_unique_comparisons_index(3)
    """
    values = r_colon(1, items)  # R's 1:items, also for 0 or fractional items
    pairs, places = [], []
    for place, (i1, i2) in enumerate(product(values, values), start=1):
        if i1 < i2:
            pairs.append((i1, i2))
            places.append(place)
    return pd.DataFrame(np.array(pairs, dtype=int).reshape(-1, 2), columns=["i1", "i2"], index=places)
##########################################################################################
# INCREASE INDEX
##########################################################################################
def increase_index(blocks, items):
    """
    Build a (blocks, items) matrix of consecutive 1-based indices, one
    contiguous run of `items` values per row.

    Parameters:
    blocks (int): Number of rows/blocks.
    items (int): Number of consecutive indices per block.

    Returns:
    numpy.ndarray: Shape (blocks, items); three rows for one block, as
    rwf's loop over 2:blocks runs twice when blocks is 1.

    Examples:
    >>> increase_index(3, 3)
    """
    def seq(start, stop):  # R's seq(start, stop, 1)
        if stop < start:
            raise ValueError("wrong sign in 'by' argument")
        return start + np.arange(int(np.floor(stop - start + 1e-10)) + 1)

    start, stop = 1, items
    rows = [seq(start, stop)]
    for _ in r_colon(2, blocks):
        start, stop = start + items, stop + items
        rows.append(seq(start, stop))
    return np.array(rows)
##########################################################################################
# GENERATE COMPARISONS MATRIX
##########################################################################################
def generate_comparisons_matrix(items):
    """
    Contrast matrix for all pairwise comparisons among `items` items: one
    row per comparison, +1 in the "winner" column, -1 in the "loser"
    column, 0 elsewhere.

    Parameters:
    items (int): Number of items.

    Returns:
    numpy.ndarray: Shape (n_pairs, items). Fewer than 2 items fail with
    R's "subscript out of bounds", as rwf's.

    Examples:
    >>> generate_comparisons_matrix(3)
    """
    if items < 2:  # rwf loops over 1:nrow(comparisons), which is c(1, 0) without comparisons
        raise IndexError("subscript out of bounds")
    comparisons = generate_unique_comparisons_index(items).to_numpy()
    result = np.zeros((comparisons.shape[0], int(items)))
    for row, (i1, i2) in enumerate(comparisons):
        result[row, i1 - 1] = 1
        result[row, i2 - 1] = -1
    return result
##########################################################################################
# GENERATE MATRIX A
##########################################################################################
def generate_matrix_A(blocks=3, items=3):
    """
    Block-diagonal comparison (design) matrix for a Thurstonian model
    with `blocks` ranking blocks of `items` items each.

    Parameters:
    blocks (int, optional): Number of blocks. Defaults to 3.
    items (int, optional): Number of items per block. Defaults to 3.

    Returns:
    numpy.ndarray: Shape (n_pairs_per_block * blocks, items * blocks).

    Examples:
    >>> generate_matrix_A(blocks=3, items=3)
    """
    comparison = generate_comparisons_matrix(items)
    row_length = comparison.shape[0]
    alpha = np.zeros((row_length * blocks, items * blocks))
    col_index = increase_index(blocks=blocks, items=items)
    row_index = increase_index(blocks=blocks, items=row_length)
    for i in range(blocks):
        alpha[np.ix_(row_index[i] - 1, col_index[i] - 1)] = comparison
    return alpha
##########################################################################################
# GENERATE MATRIX LAMBDA HAT
##########################################################################################
def generate_matrix_lambda_hat(blocks=3, items=3):
    """
    Stack of `blocks` copies of the single-block comparison matrix
    (block-diagonal-without-the-diagonal-part; i.e. the same
    comparison contrast repeated once per block, row-stacked rather
    than block-diagonal — see generate_matrix_A for the block-diagonal
    version).

    Parameters:
    blocks (int, optional): Number of blocks. Defaults to 3.
    items (int, optional): Number of items per block. Defaults to 3.

    Returns:
    numpy.ndarray: Shape (n_pairs_per_block * blocks, items).

    Examples:
    >>> generate_matrix_lambda_hat(blocks=3, items=4)
    """
    comparison = generate_comparisons_matrix(items)
    return np.vstack([comparison] * blocks)
##########################################################################################
# RANK BLOCK TO BINARY
##########################################################################################
def rank_to_binary(mydata, items=None, reverse=True):
    """
    Convert a single ranking block (one row per respondent, one column
    per item, values are e.g. ranks or ratings) into Thurstonian binary
    pairwise-comparison outcomes.

    Parameters:
    mydata (pandas.DataFrame or array-like): One column per item.
    items (int, optional): Number of items (columns) in the block. If
        None (default), inferred from mydata's column count.
    reverse (bool, optional): If True (default), assumes higher values
        rank first (1 = "column i1 beat column i2"). If False, the
        binary outcomes are flipped.

    Returns:
    pandas.DataFrame: One column per comparison, named "i<i1><i2>".

    Examples:
    >>> import pandas as pd, numpy as np
    >>> np.random.seed(12345)
    >>> mydata = pd.DataFrame({"i1": np.round(np.random.normal(2, 1, 10), 2),
    ...                        "i2": np.round(np.random.normal(2, 1, 10), 2),
    ...                        "i3": np.round(np.random.normal(2, 1, 10), 2)})
    >>> rank_to_binary(mydata, items=3)
    >>> rank_to_binary(mydata, items=3, reverse=False)
    """
    mydata = pd.DataFrame(mydata).reset_index(drop=True)
    if items is None:
        items = mydata.shape[1]
    index = generate_unique_comparisons_index(items).to_numpy()
    if len(index) == 0:  # rwf loops over 1:nrow(index), which is c(1, 0) for one item
        raise IndexError("subscript out of bounds")
    binary = {}
    for i1, i2 in index:
        name = f"i{i1}{i2}"
        binary[name] = (mydata.iloc[:, i1 - 1].to_numpy() > mydata.iloc[:, i2 - 1].to_numpy()).astype(int)
    result = pd.DataFrame(binary)
    if not reverse:
        result = 1 - result
    return result
##########################################################################################
# RANK DATAFRAME TO BINARY
##########################################################################################
def rank_df_to_binary(mydata, items, reverse=True):
    """
    Convert a full data frame of `blocks` ranking blocks (each with
    `items` columns) into Thurstonian binary pairwise-comparison
    outcomes for every block, column-concatenated.

    Parameters:
    mydata (pandas.DataFrame): blocks * items columns total.
    items (int): Number of items per block.
    reverse (bool, optional): Forwarded to rank_to_binary. Defaults to True.

    Returns:
    pandas.DataFrame: One column per comparison across all blocks.

    Examples:
    >>> import pandas as pd, numpy as np
    >>> np.random.seed(12345)
    >>> mydata = pd.DataFrame({f"i{i+1}": np.random.normal(2, .5, 10) for i in range(6)})
    >>> rank_df_to_binary(mydata[["i1", "i2", "i3", "i4"]], 4)
    >>> rank_df_to_binary(mydata, 3)
    """
    mydata = pd.DataFrame(mydata).reset_index(drop=True)
    blocks = mydata.shape[1] // items
    index = increase_index(blocks=blocks, items=items)
    parts = [rank_to_binary(mydata.iloc[:, index[i] - 1], items, reverse) for i in range(blocks)]
    result = pd.concat([pd.DataFrame(part) for part in parts], axis=1)
    result.columns = r_make_names([str(c) for c in result.columns])  # R's data.frame(): i12, ..., i12.1, ...
    return result
##########################################################################################
# TRIPLET PAIRS
##########################################################################################
def name_triplet_pairs(n, prefix="i", sep="", strict=True):
    """
    Pair labels ("i1i2", "i1i3", "i2i3", ...) from items grouped into
    consecutive triplets.

    Parameters:
    n (int or sequence of int): Total item count, or a vector of item
        indices (e.g. range(4, 19)).
    prefix (str, optional): Prefix before each item index. Defaults to "i".
    sep (str, optional): Separator between the two item labels in a pair.
        Defaults to "".
    strict (bool, optional): If True (default), raise when the item
        count isn't a multiple of 3. If False, silently drop leftover items.

    Returns:
    list of str: Length 3 * (number of complete triplets).

    Examples:
    >>> name_triplet_pairs(15)
    >>> name_triplet_pairs(6, prefix="i", sep="_")
    >>> name_triplet_pairs(range(4, 10))
    >>> name_triplet_pairs(10, strict=False)
    """
    # R's length(n) == 1: a number, or a vector of one, is the item count
    items = [n] if np.ndim(n) == 0 else list(n)
    if len(items) == 1:
        n = items[0]
        if n % 3 != 0:
            if strict:
                raise ValueError("n must be a multiple of 3")
            n = n - (n % 3)
        items = list(range(1, int(n) + 1))
    elif len(items) % 3 != 0:
        if strict:
            raise ValueError("length(items) must be a multiple of 3")
        items = items[:len(items) - (len(items) % 3)]

    triplets = [items[i:i + 3] for i in range(0, len(items), 3)]
    out = []
    for g in triplets:
        if len(g) < 3:
            continue
        for x, y in combinations(g, 2):
            out.append(f"{prefix}{r_label(x)}{sep}{prefix}{r_label(y)}")  # paste0(): 4.0 is "4"
    return out
##########################################################################################
# RANK BINARY TO TRIPLETS
##########################################################################################
def rank3_to_triplets(mydata):
    """
    Decode 3 binary Thurstonian pairwise comparisons (i1 vs i2, i1 vs
    i3, i2 vs i3) back into per-item rank positions (1=lowest, 3=highest).

    Parameters:
    mydata (array-like): 3 columns of binary comparisons, in the order
        produced by rank_to_binary for a 3-item block.

    Returns:
    pandas.DataFrame: Columns item1, item2, item3 — each item's rank
    (1-3) per respondent, as floats; NaN where a comparison is missing or
    not 0/1 (rwf leaves those NA, or stops when a column holds NA or when
    one of the 12 patterns matches no row; the port does not stop).

    Examples:
    >>> import pandas as pd, numpy as np
    >>> np.random.seed(12345)
    >>> mydata = pd.DataFrame({f"i{i+1}": np.random.normal(2, .5, 10) for i in range(6)})
    >>> result = rank_to_binary(mydata.iloc[:, :3])
    >>> rank3_to_triplets(result)
    """
    mydata = np.asarray(mydata)
    c1, c2, c3 = mydata[:, 0], mydata[:, 1], mydata[:, 2]
    item1 = np.select([(c1 == 1) & (c2 == 1), (c1 == 1) & (c2 == 0),
                        (c1 == 0) & (c2 == 1), (c1 == 0) & (c2 == 0)], [3, 2, 2, 1], np.nan)
    item2 = np.select([(c1 == 0) & (c3 == 1), (c1 == 0) & (c3 == 0),
                        (c1 == 1) & (c3 == 1), (c1 == 1) & (c3 == 0)], [3, 2, 2, 1], np.nan)
    item3 = np.select([(c2 == 0) & (c3 == 0), (c2 == 1) & (c3 == 0),
                        (c2 == 0) & (c3 == 1), (c2 == 1) & (c3 == 1)], [3, 2, 2, 1], np.nan)
    return pd.DataFrame({"item1": item1, "item2": item2, "item3": item3})
##########################################################################################
# RESPONSE DIMENSION
##########################################################################################
def response_dimension(response, dimensions, items):
    """
    From successive non-overlapping blocks of `dimensions` consecutive
    elements of `response`, pick out the elements at the (1-based)
    within-block positions given by `items`.

    As rwf, which shifts the vector by `dimensions` after each pick, it
    makes 1:(length / dimensions) picks (so one for a vector shorter than a
    block), a position past `dimensions` takes from the next block, and
    one past the end gives a missing value.

    Parameters:
    response (array-like): Values to select from, e.g. range(1, 19).
    dimensions (int): Block size.
    items (int or sequence of int): 1-based positions within each block.

    Returns:
    numpy.ndarray

    Examples:
    >>> response_dimension(range(1, 19), 3, [1, 2])
    >>> response_dimension(range(1, 19), 3, [1, 3])
    >>> response_dimension(range(1, 19), 3, [2, 3])
    """
    response = np.asarray(list(response))
    n = len(response)
    places = [k * dimensions + item - 1 for k in range(len(r_colon(1, n / dimensions)))
              for item in np.atleast_1d(items)]
    if all(0 <= place < n for place in places):
        return response[np.asarray(places, dtype=int)]
    numeric = response.dtype.kind in "biuf"
    return np.array([response[place] if 0 <= place < n else np.nan for place in places],
                    dtype=float if numeric else object)
##########################################################################################
# INDEX FROM LAVAAN TO THURSTONIAN
##########################################################################################
def cfa_icc_index(nitems, nfactors=3):
    """
    Index to reorder items from a lavaan-style block layout (all items
    of factor 1, then all of factor 2, ...) into Thurstonian block order
    (factor 1/2/3 item, factor 1/2/3 item, ...).

    Parameters:
    nitems (int): Total number of items.
    nfactors (int, optional): Number of factors/traits. Defaults to 3.

    Returns:
    dict: {"index_vector": 1D numpy.ndarray, "index_matrix": 2D
    numpy.ndarray of shape (nitems/nfactors, nfactors)}. As rwf's, one
    factor gives twice nitems indices (its loop over 2:nfactors runs
    twice), and nitems not a multiple of nfactors fractional ones.

    Examples:
    >>> cfa_icc_index(nitems=18, nfactors=3)
    """
    index = nitems / nfactors
    starts = [1]
    for i in r_colon(2, nfactors):  # R's start_index[[i]] <- ...: i = 2, 1 for one factor
        value = index * (i - 1) + 1
        if i - 1 < len(starts):
            starts[i - 1] = value
        else:
            starts.append(value)
    data = np.concatenate([r_colon(start, start + index - 1) for start in starts])
    ncol = int(nfactors)
    nrow = int(np.ceil(len(data) / ncol))
    index_matrix = np.resize(data, nrow * ncol).reshape(ncol, nrow).T  # matrix(..., ncol = nfactors), by column
    return {"index_vector": index_matrix.flatten(order="C"), "index_matrix": index_matrix}
##########################################################################################
# ITEM CHARACTERISTIC CURVE FOR CFA INPUT
##########################################################################################
def icc_cfa(eta, gamma, lambda_, psi):
    """
    Thurstonian/CFA-parameterized item characteristic curve:
    P = Phi((-gamma + lambda_ * eta) / sqrt(psi)).

    Parameters:
    eta (float or array-like): Latent trait value(s).
    gamma (float or array-like): Threshold parameter(s).
    lambda_ (float or array-like): Loading parameter(s).
    psi (float or array-like): Residual (error) variance(s).

    The arguments are recycled to the longest, as R's arithmetic.

    Returns:
    float (all arguments single numbers) or numpy.ndarray

    Examples:
    >>> import numpy as np
    >>> icc_cfa(np.arange(-6, 6.1, .1), 1, 1, 1)
    """
    (eta, gamma, lambda_, psi), scalars = r_recycle_arrays(eta, gamma, lambda_, psi)
    result = norm.cdf((-gamma + lambda_ * eta) / np.sqrt(psi))
    return float(result[0]) if scalars else result
##########################################################################################
# COMPUTE ICC THURSTONIAN
##########################################################################################
def compute_icc_thurstonian(eta, gamma, lambda_, psi, plot=False):
    """
    Item characteristic curves for a set of binary Thurstonian-coded
    items along a single dimension.

    Parameters:
    eta (array-like): Latent trait grid.
    gamma (array-like): Threshold parameters, one per item.
    lambda_ (array-like): Loading parameters, one per item.
    psi (array-like): Residual variances, one per item.
    plot (bool, optional): If True, also build the ICC plot via
        plot_icc_thurstonian. Defaults to False.

    Returns:
    dict: {"icc": pandas.DataFrame (columns item1..itemN, eta), "plot":
    plotnine.ggplot if plot=True, else the literal value False — see
    module docstring}.

    Examples:
    >>> gamma = [0.556,-1.253,-1.729,0.618,0.937,0.295,-0.672,-1.127]
    >>> psi = [2.172,1.883,2.055,1.869,2.231,2.100,1.762,1.803]
    >>> lambda_ = [1.082,1.082,-1.297,-1.297,0.802,0.802,1.083,1.083]
    >>> import numpy as np
    >>> compute_icc_thurstonian(eta=np.arange(-6, 6.01, .01), gamma=gamma, lambda_=lambda_, psi=psi, plot=False)
    """
    # R's gamma[i] on plain numbers or past the end of a shorter vector: NA, not an error; a number
    # is a vector of length 1, so eta = 0 gives one row
    eta, gamma, lambda_, psi = (np.atleast_1d(np.asarray(v, dtype=float))
                                for v in (eta, gamma, lambda_, psi))
    items = {}
    for i in range(len(lambda_)):
        gamma_i = gamma[i] if i < len(gamma) else np.nan
        psi_i = psi[i] if i < len(psi) else np.nan
        items[f"item{i + 1}"] = icc_cfa(eta, gamma_i, lambda_[i], psi_i)
    icc = pd.DataFrame(items)
    icc["eta"] = eta
    plot_obj = plot_icc_thurstonian(icc, title="Item Characteristic Curve") if plot else False
    return {"icc": icc, "plot": plot_obj}
##########################################################################################
# PLOT ICC THURSTONIAN
##########################################################################################
def plot_icc_thurstonian(mydata, title="Item Characteristic Curve"):
    """
    Plot item characteristic curves produced by compute_icc_thurstonian.

    Parameters:
    mydata (pandas.DataFrame): Must contain an "eta" column plus one or
        more value columns to plot against it.
    title (str, optional): Plot title. Defaults to "Item Characteristic Curve".

    Returns:
    plotnine.ggplot

    Examples:
    >>> result = compute_icc_thurstonian(eta=range(-6, 7), gamma=[.5], lambda_=[1], psi=[1])
    >>> plot_icc_thurstonian(result["icc"])
    """
    melted = mydata.melt(id_vars="eta", var_name="variable", value_name="value")
    # reshape2::melt's variable is a factor in column order (item1, item2, ..., item10), not sorted as text
    melted["variable"] = pd.Categorical(melted["variable"], categories=[c for c in mydata.columns if c != "eta"])
    return (ggplot(melted, aes(x="eta", y="value", group="variable", color="variable"))
            + geom_point(alpha=.1, **gg_point())  # ggplot2's sizes under theme_bw()
            + geom_line(size=gg_linewidth(0.5))
            + theme_bw()
            + labs(y=r"$P(\eta)$", x=r"$\eta$", title=title))
##########################################################################################
# COMPUTE MAP
##########################################################################################
def compute_map(eta, mean=0, sd=1):
    """
    Normalized prior density (sums to 1) over a theta grid — the
    "MAP prior weight" used by compute_ability.

    Parameters:
    eta (array-like): Theta grid.
    mean (float, optional): Prior mean. Defaults to 0.
    sd (float, optional): Prior SD. Defaults to 1.

    Returns:
    numpy.ndarray

    Examples:
    >>> import numpy as np
    >>> compute_map(eta=np.arange(-6, 6.1, .1), mean=0, sd=1)
    """
    # R's dnorm(): with sd = 0 it gives Inf at the mean and 0 elsewhere, so the mean gets NaN
    prior_density = _r_dnorm(eta, sd=sd, mean=mean)
    with np.errstate(invalid="ignore"):
        return prior_density / np.sum(prior_density)
##########################################################################################
# COMPUTE ABILITY
##########################################################################################
def compute_ability(response, eta, gamma, lambda_, psi, plot=False, map=None):
    """
    ML and MAP ability estimates for one respondent's binary Thurstonian
    item responses, via brute-force grid search over `eta`.

    Parameters:
    response (array-like): Binary responses, one per item.
    eta (array-like): Theta grid to search over.
    gamma, lambda_, psi (array-like): Item parameters (see icc_cfa).
    plot (bool, optional): If True, draw the curves with the ML and MAP
        estimates in the title, as rwf prints them (the plot is not
        returned), with the likelihood and the posterior multiplied by 10
        until their maximum reaches 0.1; as in rwf, "product" and "icc"
        then hold these scaled values. Defaults to False.
    map (array-like, optional): Prior weights over `eta`. If None
        (default), computed via compute_map(eta, mean=0, sd=1).

    Returns:
    dict: {"product": likelihood at each theta, "icc": DataFrame with
    product/map columns prepended, "ability_ml": theta(s) maximizing the
    likelihood, "ability_map": theta(s) maximizing likelihood*prior}.

    Examples:
    >>> gamma = [0.556,-1.253,-1.729,0.618,0.937,0.295,-0.672,-1.127]
    >>> psi = [2.172,1.883,2.055,1.869,2.231,2.100,1.762,1.803]
    >>> lambda_ = [1.082,1.082,-1.297,-1.297,0.802,0.802,1.083,1.083]
    >>> import numpy as np
    >>> eta = np.arange(-6, 6.1, .1)
    >>> map_prior = compute_map(eta=eta, mean=0, sd=1)
    >>> compute_ability([0,0,0,0,0,0,0,0], eta, gamma, lambda_, psi, map=map_prior, plot=False)
    """
    if map is None:
        map = compute_map(eta=eta, mean=0, sd=1)
    response = np.atleast_1d(np.asarray(response, dtype=float))  # R: a number is a vector
    result = compute_icc_thurstonian(eta, gamma, lambda_, psi, plot=False)
    icc = result["icc"]

    product = np.ones(len(icc))
    for i in range(len(response)):
        col = icc.iloc[:, i].to_numpy()
        product = product * (col ** response[i]) * ((1 - col) ** (1 - response[i]))
    product_map = product * np.asarray(map)

    eta_vals = icc["eta"].to_numpy()
    ability_ml = eta_vals[product == product.max()]
    ability_map = eta_vals[product_map == product_map.max()]

    if plot:  # rwf scales both up for the plot, and returns them scaled
        while product.max() < .1:
            product = product * 10
        while product_map.max() < .1:
            product_map = product_map * 10
    icc_df = icc.copy()
    icc_df.insert(0, "map", product_map)
    icc_df.insert(0, "product", product)
    if plot:
        def r_text(values):  # R's paste() of round(values, 2)
            return " ".join(r_number(r_round(v, 2)) for v in np.atleast_1d(values))

        title = (f"Item Characteristic Curve ML: {r_text(ability_ml)} "
                 f"MAP: {r_text(ability_map)} \nResponse: {r_number(response.sum())} "
                 f"Response Length: {len(response)}")
        _show_plot(plot_icc_thurstonian(icc_df, title=title))  # rwf print()s it
    return {"product": product, "icc": icc_df, "ability_ml": ability_ml, "ability_map": ability_map}
##########################################################################################
# COMPUTE SCORES
##########################################################################################
def compute_scores(mydata, *args, **kwargs):
    """
    compute_ability's MAP estimate for every row (respondent) in `mydata`.

    Parameters:
    mydata (pandas.DataFrame): One row per respondent, one column per
        binary item response.
    *args, **kwargs: R's `...`: passed on to compute_ability by position
        or by name (eta, gamma, lambda_, psi, plot, map).

    Returns:
    numpy.ndarray: One MAP ability estimate per row (rwf also prints a
    progress bar).

    Examples:
    >>> gamma = [0.556,-1.253,-1.729,0.618,0.937,0.295,-0.672,-1.127]
    >>> psi = [2.172,1.883,2.055,1.869,2.231,2.100,1.762,1.803]
    >>> lambda_ = [1.082,1.082,-1.297,-1.297,0.802,0.802,1.083,1.083]
    >>> import numpy as np, pandas as pd
    >>> eta = np.arange(-6, 6.1, .1)
    >>> map_prior = compute_map(eta=eta, mean=0, sd=1)
    >>> response_df = pd.DataFrame([[0]*8, [1]*8, [1,0]*4, [0,1]*4])
    >>> compute_scores(response_df, eta, gamma, lambda_, psi, map=map_prior, plot=False)
    """
    mydata = pd.DataFrame(mydata)
    ability = []
    for i in range(len(mydata)):
        response = mydata.iloc[i].to_numpy(dtype=float)
        result = compute_ability(response, *args, **kwargs)
        ability.extend(np.atleast_1d(result["ability_map"]).tolist())
    return np.array(ability)
##########################################################################################
# SOLVE
##########################################################################################
def compute_solve(a, b=None):
    """
    Solve A X = B via Gauss-Jordan elimination with partial pivoting, or
    invert A when B is omitted.

    Parameters:
    a (array-like): Square matrix A.
    b (array-like, optional): Vector or matrix B. If None (default), the
        identity matrix is used (so the result is the inverse of A).

    Returns:
    numpy.ndarray: X solving A X = B, a 1D vector when B has one column or
    A is 1x1 (as R's compute_solve, also for the inverse of a 1x1 matrix).

    Examples:
    >>> import numpy as np
    >>> A = np.array([[2., 1.], [1., 3.]])
    >>> b = np.array([1., 2.])
    >>> x = compute_solve(A, b)
    >>> A @ x  # should equal b
    >>> B = np.column_stack([[1., 2.], [0., 1.]])
    >>> X = compute_solve(A, B)
    >>> A @ X  # should equal B
    >>> A_inv = compute_solve(A)
    >>> A @ A_inv  # should be the identity
    """
    # R's as.matrix(): a number is a 1x1 matrix and a vector one column
    a = np.array(a, dtype=float)
    a = a.reshape(-1, 1) if a.ndim < 2 else a
    n = a.shape[0]
    if a.shape[1] != n:
        raise ValueError("'a' must be square")

    if b is None:
        b = np.eye(n)
    else:
        b = np.array(b, dtype=float)
        b = b.reshape(-1, 1) if b.ndim < 2 else b
    if b.shape[0] != n:
        raise ValueError("'a' and 'b' have incompatible dimensions")

    m = np.hstack([a, b])
    for i in range(n):
        pivot = i + int(np.argmax(np.abs(m[i:n, i])))
        if m[pivot, i] == 0:
            raise ValueError("matrix is singular")
        if pivot != i:
            m[[i, pivot], :] = m[[pivot, i], :]
        m[i, :] = m[i, :] / m[i, i]
        for j in range(n):
            if j != i:
                m[j, :] = m[j, :] - m[j, i] * m[i, :]

    x = m[:, n:]
    # R's M[, (n + 1):ncol(M)] drops a 1x1 A's one row; as.vector() when B has one column
    return x.ravel() if n == 1 or b.shape[1] == 1 else x
##########################################################################################
# SCORE RESPONSE PATTERN
##########################################################################################
def score_tirt_pattern(pattern, lambda_, theta_diag, tau, Psi, nu=None, init=None, control=None):
    """
    MAP (empirical Bayes modal) latent trait estimate for one Thurstonian
    IRT response pattern, given lavaan-fitted measurement parameters.

    Note: this is an independent, hand-rolled BFGS-based MAP scorer, not
    a port of thurstonianIRT's own predict() method — R's own docstring
    for this function invites exactly this comparison ("Check same
    scores from thurstonianIRT package"), and running both confirms they
    are meaningfully different (different estimators, e.g. differing in
    how the prior/latent covariance is used), not that one is a bug.
    This Python port matches rwf's score_tirt_pattern (the function being
    ported) to 1e-7 or better, not thurstonianIRT::predict().

    Parameters:
    pattern (array-like): Observed responses (0/1), NaN allowed for
        missing (ignored in the likelihood). Must be aligned to the row
        order of `lambda_`.
    lambda_ (array-like): Loading matrix (indicators x traits).
    theta_diag (array-like): Residual variances, aligned to lambda_ rows.
    tau (array-like): Thresholds, aligned to lambda_ rows.
    Psi (array-like): Latent trait covariance matrix.
    nu (array-like, optional): Indicator intercepts. If None (default),
        zeros are used.
    init (array-like, optional): Optimizer starting values. If None
        (default), zeros.
    control (dict, optional): R's optim() controls, merged over rwf's
        {"reltol": 1e-10, "maxit": 500}: "reltol", "abstol", "maxit",
        "fnscale" and "parscale" are used; optim's others don't change a
        BFGS estimate ("trace" and "REPORT" only print in R) and are
        ignored; other names give R's warning "unknown names in control".

    Returns:
    numpy.ndarray (pandas.Series named by trait when lambda_ is a
    DataFrame, as R's named vector): MAP trait estimates, from a port of
    R's optim(method = "BFGS"), so they stop where rwf's do.

    Examples:
    >>> import numpy as np
    >>> lambda_ = np.array([[1.,0.],[0.,1.],[1.,-1.]])
    >>> theta_diag = np.array([1.,1.,1.])
    >>> tau = np.array([0.,0.,0.])
    >>> Psi = np.eye(2)
    >>> score_tirt_pattern([1,0,1], lambda_, theta_diag, tau, Psi)
    """
    trait_names = list(lambda_.columns) if isinstance(lambda_, pd.DataFrame) else None
    lambda_ = np.array(lambda_, dtype=float)
    n_traits = lambda_.shape[1]
    if nu is None:
        nu = np.zeros(lambda_.shape[0])
    pattern = np.asarray(pattern, dtype=float)
    theta_diag = np.asarray(theta_diag, dtype=float)
    tau = np.asarray(tau, dtype=float)
    nu = np.asarray(nu, dtype=float)

    obs = ~np.isnan(pattern)
    L = lambda_[obs, :]
    y = pattern[obs]
    s = np.sqrt(theta_diag[obs])
    th = tau[obs] - nu[obs]
    iPsi = compute_solve(Psi)

    def nll(eta):
        z = (L @ eta - th) / s
        p = np.clip(norm.cdf(z), 1e-15, 1 - 1e-15)
        ll = np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))
        lp = -0.5 * np.sum(eta * (iPsi @ eta))
        return -(ll + lp)

    def gnll(eta):
        z = (L @ eta - th) / s
        p = np.clip(norm.cdf(z), 1e-15, 1 - 1e-15)
        phi = norm.pdf(z)
        w = (y - p) * phi / (p * (1 - p)) / s
        return -(L.T @ w - iPsi @ eta)

    if init is None:
        init = np.zeros(n_traits)
    control = dict(control or {})
    unknown = [name for name in control if name not in _OPTIM_CONTROLS]
    if unknown:
        warnings.warn("unknown names in control: " + ", ".join(unknown))
    ctrl = {"reltol": 1e-10, "maxit": 500, "abstol": -np.inf, "fnscale": 1.0, "parscale": np.ones(n_traits)}
    ctrl.update(control)
    fnscale = float(ctrl["fnscale"])
    parscale = np.atleast_1d(np.asarray(ctrl["parscale"], dtype=float))
    if len(parscale) != n_traits:
        raise ValueError("'parscale' is of the wrong length")
    # R's optim(method = "BFGS") itself, so the estimates stop where rwf's do; optim minimizes
    # fn(par * parscale) / fnscale over par / parscale
    fit = r_optim_bfgs(lambda p: nll(p * parscale) / fnscale, lambda p: gnll(p * parscale) * parscale / fnscale,
                       np.asarray(init, dtype=float) / parscale, reltol=ctrl["reltol"], abstol=ctrl["abstol"],
                       maxit=ctrl["maxit"])
    par = fit["par"] * parscale
    return pd.Series(par, index=trait_names) if trait_names is not None else par


# the names R's optim() knows in control
_OPTIM_CONTROLS = {"trace", "fnscale", "parscale", "ndeps", "maxit", "abstol", "reltol", "alpha", "beta", "gamma",
                   "REPORT", "warn.1d.NelderMead", "type", "lmm", "factr", "pgtol", "temp", "tmax"}
##########################################################################################
# SCORE MULTIPLE RESPONSE PATTERNS
##########################################################################################
def score_tirt(patterns, lambda_, theta_diag, tau, Psi, nu=None):
    """
    score_tirt_pattern applied to every row of `patterns`, with columns
    aligned to lambda_'s row order by name when both are available.

    Parameters:
    patterns (pandas.DataFrame or array-like): One row per respondent.
    lambda_ (pandas.DataFrame or array-like): Loading matrix.
    theta_diag, tau, Psi, nu: See score_tirt_pattern.

    Returns:
    numpy.ndarray: Shape (n_respondents, n_traits).

    Examples:
    >>> import numpy as np, pandas as pd
    >>> lambda_ = pd.DataFrame([[1.,0.],[0.,1.],[1.,-1.]], index=["a","b","c"])
    >>> patterns = pd.DataFrame({"a":[1,0],"b":[0,1],"c":[1,0]})
    >>> score_tirt(patterns, lambda_, theta_diag=[1.,1.,1.], tau=[0.,0.,0.], Psi=np.eye(2))
    """
    lambda_names = list(lambda_.index) if isinstance(lambda_, pd.DataFrame) else None
    pattern_cols = list(patterns.columns) if isinstance(patterns, pd.DataFrame) else None
    lambda_arr = lambda_.to_numpy() if isinstance(lambda_, pd.DataFrame) else np.asarray(lambda_, dtype=float)
    trait_names = list(lambda_.columns) if isinstance(lambda_, pd.DataFrame) else None

    if lambda_names is None or pattern_cols is None:
        import warnings
        warnings.warn("lambda rows or pattern columns are unnamed; assuming positional alignment.")
        patterns_arr = np.asarray(patterns, dtype=float)
    else:
        missing = [name for name in lambda_names if name not in pattern_cols]
        if missing:
            raise ValueError(f"Pair names in lambda not found in patterns:\n  {', '.join(missing)}")
        patterns_arr = patterns[lambda_names].to_numpy(dtype=float)

    scores = np.array([score_tirt_pattern(row, lambda_arr, theta_diag, tau, Psi, nu) for row in patterns_arr])
    if trait_names is not None:
        return pd.DataFrame(scores, columns=trait_names)
    return scores
##########################################################################################
# FIT A THURSTONIAN IRT MODEL (native lavaan WLSMV/ULSMV, see _ordinal.py)
##########################################################################################
def fit_tirt(model, data, estimator="ULSMV"):
    """
    Fit a Thurstonian IRT model given in lavaan syntax to binary pairwise
    comparisons, as thurstonianIRT::fit_TIRT_lavaan does with lavaan:
    lavaan::lavaan(model, data, ordered = all, auto.fix.first = FALSE,
    auto.th = TRUE, parameterization = "theta", estimator = estimator).
    Python-only helper (rwf takes the fit from thurstonianIRT); the
    estimation is pwf's native port of lavaan's WLSMV/ULSMV.

    Parameters:
    model (str): lavaan syntax, e.g. from thurstonianIRT's make_lavaan_code.
    data (pandas.DataFrame): The binary comparison columns (e.g. i1i2, i1i3, ...).
    estimator (str, optional): "ULSMV" (thurstonianIRT's default) or "WLSMV".

    Returns:
    OrdinalSEM: The fitted model (parameter_estimates(), fit_measures(), inspect()).

    Examples:
    thurstonianIRT's triplets and the lavaan syntax that make_lavaan_code writes for rwf's blocks
    (the example of rwf::extract_tirt_params), as pwf ships them:

    >>> from pwf.datasets import data_path, load_dataset
    >>> triplets = load_dataset("tirt_triplets")
    >>> model = data_path("tirt_lavaan_model.txt").read_text(encoding="utf-8")
    >>> fit = fit_tirt(model, triplets)
    >>> extract_tirt_params(fit)
    """
    return OrdinalSEM(model, data, estimator=estimator, parameterization="theta", auto=False)


def _fit_of(fit_object):
    """The model fit of a thurstonianIRT-like object (fit_object$fit in rwf) or the fit itself."""
    if isinstance(fit_object, dict) and "fit" in fit_object:
        return fit_object["fit"]
    return getattr(fit_object, "fit", fit_object)
##########################################################################################
# EXTRACT TIRT PARAMETERS
##########################################################################################
def extract_tirt_params(fit_lavaan_obj):
    """
    Measurement parameters of a fitted Thurstonian IRT model, as
    rwf::extract_tirt_params: from lavInspect(fit, "est"), the loadings,
    the residual variances, the thresholds and the intercepts of every
    indicator (aligned to the loadings' rows) and the trait covariances.

    Parameters:
    fit_lavaan_obj: A model fitted with fit_tirt (pwf's native lavaan), or
        an object holding it as .fit / ["fit"] (rwf's fit_lavaan_obj$fit).

    Returns:
    dict: lambda (DataFrame indicators x traits), theta_diag, tau and nu
    (Series by indicator) and Psi (DataFrame traits x traits).

    Examples:
    rwf's example: thurstonianIRT's triplets with its four blocks, fitted with fit_TIRT_lavaan. pwf
    ships the data and the lavaan syntax of those blocks:

    >>> from pwf.datasets import data_path, load_dataset
    >>> triplets = load_dataset("tirt_triplets")
    >>> model = data_path("tirt_lavaan_model.txt").read_text(encoding="utf-8")
    >>> fit = fit_tirt(model, triplets)
    >>> pars = extract_tirt_params(fit)
    """
    est = _fit_of(fit_lavaan_obj).inspect("est")
    lambda_ = est["lambda"]
    ind = list(lambda_.index)
    theta_diag = pd.Series(np.diag(est["theta"].to_numpy()), index=est["theta"].index).reindex(ind)
    tau = est["tau"]["threshold"]
    tau = pd.Series(tau.to_numpy(), index=[name.split("|")[0] for name in tau.index]).reindex(ind)
    nu = est["nu"]["intercept"].reindex(ind)
    return {"lambda": lambda_, "theta_diag": theta_diag, "tau": tau, "nu": nu, "Psi": est["psi"]}
##########################################################################################
# CHECK HEYWOOD CASES AND MODEL ISSUES
##########################################################################################
def check_heywood(fit_model, verbose=True):
    """
    Screen a fitted model for Heywood cases and related estimation
    problems, as rwf::check_heywood: negative variances (~~), negative
    scaling factors (~*~), standardized loadings or correlations beyond
    +-1, standard errors above 10, and non-convergence.

    For a model of continuous data (pwf's cfa and sem, as lavaan's), the
    estimates are lavaan's parameterEstimates and the standardized values
    its standardizedSolution, whose standard errors, z and p values test
    the standardized values (delta method). For a model of ordinal data
    (fit_tirt, _ordinal.OrdinalSEM) the standardized values (est.std) are
    the std.all column of parameter_estimates(), and their pvalue column is
    the unstandardized test.

    Parameters:
    fit_model: A model fitted with pwf's native lavaan: cfa or sem of continuous data, or
        fit_tirt (_ordinal.OrdinalSEM).
    verbose (bool, optional): Print each problem found and a summary. Defaults to True.

    Returns:
    dict: has_issues (bool), issues (dict of DataFrames or a message) and converged (bool).

    Examples:
    rwf's example screens lavaan's cfa of HolzingerSwineford1939, which pwf does not ship;
    this one screens the same model on data simulated from it.

    >>> from pwf._sem import cfa, simulate_data
    >>> population = '''
    ...   visual  =~ 1*x1 + 0.6*x2 + 0.7*x3
    ...   textual =~ 1*x4 + 1.1*x5 + 0.9*x6
    ...   speed   =~ 1*x7 + 1.2*x8 + 1.0*x9
    ... '''
    >>> data = simulate_data(model=population, sample_nobs=301, seed=1)
    >>> # Example model
    >>> HS_model = '''
    ...   visual  =~ x1 + x2 + x3
    ...   textual =~ x4 + x5 + x6
    ...   speed   =~ x7 + x8 + x9
    ... '''
    >>> fit = cfa(HS_model, data=data)
    >>> # Verbose diagnostic output
    >>> chk = check_heywood(fit, verbose=True)
    >>> # Programmatic use
    >>> check_heywood(fit, verbose=True)
    """
    fit = _fit_of(fit_model)
    if hasattr(fit, "standardized_solution"):  # continuous data: as lavaan's two functions
        with warnings.catch_warnings():
            # lavaan's parameterEstimates() standardizes nothing, so it does not warn about the
            # standardized definitions (standardizedSolution() below does)
            warnings.filterwarnings("ignore", message="the standardized value of the defined")
            params = fit.parameter_estimates()  # lavaan's has no R2 or std columns
        params = params[params["op"] != "r2"].drop(columns=["std.lv", "std.all", "std.nox"],
                                                   errors="ignore")
        std = fit.standardized_solution()
    else:
        params = fit.parameter_estimates(standardized=True)
        std = params.rename(columns={"std.all": "est.std"})
    issues = {}

    def report(name, rows, title, columns):
        if len(rows):
            issues[name] = rows
            if verbose:
                print(f"\n=== {title} ===")
                print(rows[columns])

    report("negative_variances", params[(params["op"] == "~~") & (params["lhs"] == params["rhs"]) &
                                        (params["est"] < 0)],
           "NEGATIVE VARIANCES (~~)", ["lhs", "op", "rhs", "est", "se", "pvalue"])
    report("negative_residuals", params[(params["op"] == "~*~") & (params["est"] < 0)],
           "NEGATIVE RESIDUAL VARIANCES (~*~)", ["lhs", "op", "rhs", "est", "se", "pvalue"])
    report("extreme_loadings", std[(std["op"] == "=~") & (std["est.std"].abs() > 1)],
           "STANDARDIZED LOADINGS > 1", ["lhs", "op", "rhs", "est.std", "pvalue"])
    report("extreme_correlations", std[(std["op"] == "~~") & (std["lhs"] != std["rhs"]) & (std["est.std"].abs() > 1)],
           "CORRELATIONS OUTSIDE [-1,1]", ["lhs", "op", "rhs", "est.std", "pvalue"])
    report("extreme_se", params[params["se"].notna() & (params["se"] > 10)],
           "EXTREME STANDARD ERRORS (> 10)", ["lhs", "op", "rhs", "est", "se", "pvalue"])
    converged = bool(fit.converged)
    if not converged:
        issues["convergence"] = "Model did not converge"
        if verbose:
            print("\n=== CONVERGENCE ISSUE ===\nModel did not converge properly!")
    has_issues = bool(issues)
    if verbose:
        print("\n=== SUMMARY ===")
        if has_issues:
            print("\u26a0\ufe0f  Issues found:")
            labels = {"negative_variances": "negative variance(s) (~~)",
                      "negative_residuals": "negative residual variance(s) (~*~)",
                      "extreme_loadings": "extreme standardized loading(s)",
                      "extreme_correlations": "extreme correlation(s)", "extreme_se": "extreme standard error(s)"}
            for key, label in labels.items():
                if key in issues:
                    print(f" -{len(issues[key])} {label}")
            if "convergence" in issues:
                print(" -Convergence issue")
        else:
            print("\u2713 No Heywood cases or major issues detected!")
    return {"has_issues": has_issues, "issues": issues, "converged": converged}
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    print("=" * 80, "\ngenerate_matrix_A / generate_matrix_lambda_hat\n", "=" * 80, sep="")
    print(generate_matrix_A(blocks=3, items=3))
    print(generate_matrix_lambda_hat(blocks=3, items=4))

    print("\n" + "=" * 80, "\ncompute_dummy_comparisons\n", "=" * 80, sep="")
    for n in range(1, 7):
        print(n, "->", compute_dummy_comparisons(n))

    print("\n" + "=" * 80, "\ngenerate_unique_comparisons_index / generate_comparisons_matrix\n", "=" * 80, sep="")
    for n in range(1, 5):
        print(f"items={n}:\n", generate_unique_comparisons_index(n))
    print(generate_comparisons_matrix(3))

    print("\n" + "=" * 80, "\nincrease_index\n", "=" * 80, sep="")
    print(increase_index(3, 3))

    print("\n" + "=" * 80, "\nrank_to_binary / rank_df_to_binary\n", "=" * 80, sep="")
    np.random.seed(12345)
    mydata6 = pd.DataFrame({f"i{i + 1}": np.random.normal(2, .5, 10) for i in range(6)})
    print(rank_to_binary(mydata6[["i1", "i2", "i3"]], items=3))
    print(rank_to_binary(mydata6[["i1", "i2", "i3"]], items=3, reverse=False))
    print(rank_df_to_binary(mydata6, 3))

    print("\n" + "=" * 80, "\nname_triplet_pairs\n", "=" * 80, sep="")
    print(name_triplet_pairs(15))
    print(name_triplet_pairs(6, prefix="i", sep="_"))
    print(name_triplet_pairs(range(4, 10)))
    print(name_triplet_pairs(10, strict=False))

    print("\n" + "=" * 80, "\nrank3_to_triplets\n", "=" * 80, sep="")
    result3 = rank_to_binary(mydata6[["i1", "i2", "i3"]], items=3)
    print(rank3_to_triplets(result3))

    print("\n" + "=" * 80, "\nresponse_dimension / cfa_icc_index\n", "=" * 80, sep="")
    print(response_dimension(range(1, 19), 3, [1, 2]))
    print(response_dimension(range(1, 19), 3, [1, 3]))
    print(response_dimension(range(1, 19), 3, [2, 3]))
    print(cfa_icc_index(nitems=18, nfactors=3))

    print("\n" + "=" * 80, "\nicc_cfa / compute_map / compute_icc_thurstonian / compute_ability\n", "=" * 80, sep="")
    gamma = [0.556, -1.253, -1.729, 0.618, 0.937, 0.295, -0.672, -1.127, -0.446, 0.632, 1.147, 0.498]
    psi = [2.172, 1.883, 2.055, 1.869, 2.231, 2.100, 1.762, 1.803, 1.565, 1.892, 1.794, 1.686]
    lambda_ = [1.082, 1.082, -1.297, -1.297, 0.802, 0.802, 1.083, 1.083]
    gamma_12 = [gamma[i - 1] for i in response_dimension(range(1, 13), 3, [1, 2])]
    psi_12 = [psi[i - 1] for i in response_dimension(range(1, 13), 3, [1, 2])]
    eta = np.arange(-6, 6.01, .1)
    result = compute_icc_thurstonian(eta=eta, gamma=gamma_12, lambda_=lambda_, psi=psi_12, plot=True)
    result["plot"].save("plot_icc_thurstonian.png", verbose=False)
    print("saved plot_icc_thurstonian.png")

    map_prior = compute_map(eta=eta, mean=0, sd=1)
    for label, response in [("all-0", [0] * 8), ("all-1", [1] * 8), ("alt-10", [1, 0] * 4), ("alt-01", [0, 1] * 4)]:
        r = compute_ability(response, eta, gamma_12, lambda_, psi_12, map=map_prior, plot=False)
        print(f"{label}: ML={r['ability_ml']}, MAP={r['ability_map']}")

    print("\n" + "=" * 80, "\ncompute_scores\n", "=" * 80, sep="")
    response_df = pd.DataFrame([[0] * 8, [1] * 8, [1, 0] * 4, [0, 1] * 4])
    print(compute_scores(response_df, eta=eta, gamma=gamma_12, lambda_=lambda_, psi=psi_12, map=map_prior, plot=False))

    print("\n" + "=" * 80, "\ncompute_solve\n", "=" * 80, sep="")
    A = np.array([[2., 1.], [1., 3.]])
    b = np.array([1., 2.])
    x = compute_solve(A, b)
    print("x =", x, "| A@x =", A @ x, "(should equal b)")
    B = np.column_stack([[1., 2.], [0., 1.]])
    X = compute_solve(A, B)
    print("X =\n", X, "\nA@X =\n", A @ X, "(should equal B)")
    A_inv = compute_solve(A)
    print("A_inv =\n", A_inv, "\nA@A_inv =\n", A @ A_inv, "(should be identity)")

    print("\n" + "=" * 80, "\nscore_tirt_pattern / score_tirt (synthetic, no R needed)\n", "=" * 80, sep="")
    lambda_synth = np.array([[1., 0.], [0., 1.], [1., -1.]])
    theta_diag_synth = np.array([1., 1., 1.])
    tau_synth = np.array([0., 0., 0.])
    Psi_synth = np.eye(2)
    print(score_tirt_pattern([1, 0, 1], lambda_synth, theta_diag_synth, tau_synth, Psi_synth))
    patterns_synth = pd.DataFrame({"a": [1, 0], "b": [0, 1], "c": [1, 0]})
    lambda_df_synth = pd.DataFrame(lambda_synth, index=["a", "b", "c"], columns=["t1", "t2"])
    print(score_tirt(patterns_synth, lambda_df_synth, theta_diag_synth, tau_synth, Psi_synth))

    print("\n" + "=" * 80, "\nfit_tirt / extract_tirt_params / check_heywood\n", "=" * 80, sep="")
    from pwf.datasets import data_path, load_dataset
    triplets = load_dataset("tirt_triplets")
    tirt_model = data_path("tirt_lavaan_model.txt").read_text(encoding="utf-8")
    fit = fit_tirt(tirt_model, triplets)
    pars = extract_tirt_params(fit)
    print("lambda:\n", pars["lambda"].head())
    print("Psi:\n", pars["Psi"])
    print("score_tirt head:\n", score_tirt(triplets, pars["lambda"], pars["theta_diag"], pars["tau"], pars["Psi"]).head())
    check_heywood(fit, verbose=True)
