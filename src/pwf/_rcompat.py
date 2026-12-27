# -*- coding: utf-8 -*-
"""
Private helpers that reproduce R behavior the rwf ports depend on: column
selection by name or 1-based position, R's as.character() for numbers and
labels, make.names(), factor levels, grDevices color ramps, R's t and F
quantiles and lm.influence().
"""
import collections
import contextvars
import functools
import inspect
import math
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd

try:
    from . import _ldouble as _ld  # R's long double on every platform
except ImportError:
    import _ldouble as _ld


def resolve_columns(df, columns=None):
    """
    Column names from names or 1-based positions, as rwf's names(df)[index].
    None selects every column.
    """
    if columns is None:
        return list(df.columns)
    if isinstance(columns, (str, int, np.integer)) or np.isscalar(columns):
        columns = [columns]
    return [df.columns[c - 1] if isinstance(c, (int, np.integer)) and not isinstance(c, bool) else c
            for c in columns]


def r_number(x):
    """R's as.character() of one number: 15 significant digits, scientific when shorter."""
    if isinstance(x, (bool, np.bool_)):
        return "TRUE" if x else "FALSE"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if np.isnan(x):
        return np.nan
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.14e}".split("e")
    exponent = int(exponent)
    digits = mantissa.lstrip("-").replace(".", "").rstrip("0") or "0"
    sign = "-" if x < 0 else ""
    sci = f"{sign}{digits[0]}{'.' + digits[1:] if len(digits) > 1 else ''}e{'+' if exponent >= 0 else '-'}{abs(exponent):02d}"
    fixed = f"{x:.{max(0, len(digits) - 1 - exponent)}f}"
    return fixed if len(fixed) <= len(sci) else sci


def r_label(value):
    """R's as.character() of a label or factor level: 2.0 -> "2", True -> "TRUE"."""
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, np.integer)) and abs(int(value)) > 2147483647:
        return r_number(float(value))  # beyond R's integers: a double, "3e+09"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return r_number(value)
    return str(value)


def r_is_na(value):
    """R's NA among texts: None, pandas' NA or a float NaN."""
    return (value is None or value is pd.NA
            or (isinstance(value, (float, np.floating)) and value != value))


def r_strings(x):
    """
    x as R's character vector: whether it is a single value, and its elements, numbers written as
    R's as.character() does and missing values kept (None, NaN, pandas' NA). A single number or
    missing value is one element.
    """
    is_scalar = isinstance(x, str) or r_is_na(x) or np.isscalar(x)
    items = [x] if is_scalar else list(x)
    return is_scalar, [v if r_is_na(v) or isinstance(v, str) else r_label(v) for v in items]


# R's \s in gsub() (TRE, glibc's iswspace); Python's \s also takes U+001C-001F, U+0085, NBSP,
# U+2007 and U+202F
_R_SPACES = re.compile("[\t\n\v\f\r \u1680\u2000-\u2006\u2008-\u200a\u2028\u2029\u205f\u3000]+")


def r_squish(text):
    """R's trimws(gsub("\\s+", " ", text)) for one text: R's white space runs become a space."""
    return _R_SPACES.sub(" ", text).strip(" ")


def r_tolower(text):
    """
    R's tolower() on Linux: one character to one (glibc's towlower), so a capital sigma is always
    "σ" (Python writes "ς" at the end of a word) and "İ" is "i" (Python gives two characters).
    """
    return "".join("i" if char == "İ" else char.lower() if len(char.lower()) == 1 else char
                   for char in text)


def r_toupper(text):
    """
    R's toupper() on Linux: one character to one (glibc's towupper, Unicode's simple mapping), so
    "ß" and "ﬁ" stay as they are and "ᾳ" is "ᾼ", where Python's upper() gives two characters.
    """
    return "".join(char.upper() if len(char.upper()) == 1
                   else char.title() if len(char.title()) == 1 else char for char in text)


def r_row_names(labels):
    """
    R's row names of the rows a model used: a data frame read by R is numbered from 1, so pandas' integer
    labels (positions from 0) become label + 1; other labels are kept as text.
    """
    labels = list(labels)
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in labels):
        return [str(int(v) + 1) for v in labels]
    return [str(v) for v in labels]


def r_levels(values):
    """Levels of R's factor(values): sorted unique non-missing values (category order for categoricals)."""
    if isinstance(getattr(values, "dtype", None), pd.CategoricalDtype):
        present = set(values.dropna())
        return [c for c in values.cat.categories if c in present]
    observed = pd.Series(values).dropna()
    return sorted(pd.unique(observed), key=_sort_key)


def _sort_key(value):
    """Sort key of r_levels(): numbers first, then text in R's (ICU's) order, as r_collate_key()."""
    if isinstance(value, str):
        return (1, r_collate_key(value))
    return (0, value, ())


def r_data_matrix(frame):
    """
    R's data.matrix(frame), as a float array: numbers stay as they are (also those of an object
    column, R's numeric column), a logical column becomes 0 and 1, a factor (categorical) the
    positions of its values among its levels (unused levels counted, as as.integer() of a factor)
    and text the codes of factor(text), whose levels are sorted as R sorts them (r_levels:
    a < A < b < B); numbers among text are R's text of them (as.character(): 2.0 is "2"). A
    missing value stays missing (NaN).
    """
    columns = []
    for name in frame.columns:
        column = frame[name]
        observed = column.dropna()
        if isinstance(column.dtype, pd.CategoricalDtype):
            codes = column.cat.codes.to_numpy(dtype=float) + 1  # pandas' code of NA is -1
            codes[codes == 0] = np.nan
        elif len(observed) and all(isinstance(v, (bool, np.bool_)) for v in observed):
            # a logical column, also with missing values (TRUE, FALSE and NA)
            codes = np.array([np.nan if r_is_na(v) else float(v) for v in column])
        elif pd.api.types.is_numeric_dtype(column):
            codes = column.to_numpy(dtype=float, na_value=np.nan)
        elif all(isinstance(v, (bool, int, float, np.bool_, np.number)) for v in observed):
            # numbers of an object column (a frame filled a row at a time has them): R's numeric
            # column, whose numbers data.matrix() keeps (TRUE among them is 1)
            codes = np.array([np.nan if r_is_na(v) else float(v) for v in column])
        else:  # text: as.integer(factor(text)), its numbers as R's text of them
            text = pd.Series(r_strings(column)[1], index=column.index, dtype=object)
            position = {level: i + 1.0 for i, level in enumerate(r_levels(text))}
            codes = np.array([np.nan if r_is_na(v) else position[v] for v in text])
        columns.append(codes)
    return np.column_stack(columns) if columns else np.empty((len(frame), 0))


def r_match_arg(arg, choices):
    """
    R's match.arg(arg, choices): an exact match, else a unique prefix ("g" is "greater"); None or
    all the choices give the first one, as R's default; anything else raises R's error.
    """
    choices = list(choices)
    if arg is None or (isinstance(arg, (list, tuple)) and list(arg) == choices):
        return choices[0]
    if isinstance(arg, (list, tuple)):
        if len(arg) != 1:
            raise ValueError("'arg' must be of length 1")
        arg = arg[0]
    hits = []
    if isinstance(arg, str) and arg:
        hits = [c for c in choices if c.startswith(arg)]
        hits = [arg] if arg in choices else hits
    if len(hits) != 1:
        raise ValueError("'arg' should be one of " + ", ".join(f"“{c}”" for c in choices))
    return hits[0]


def r_match_alternative(alternative):
    """R's match.arg(alternative) on "two.sided", "less" and "greater" (see r_match_arg())."""
    return r_match_arg(alternative, ["two.sided", "less", "greater"])


# R's reserved words (?Reserved), which make.names() ends with a "."
_R_RESERVED = {"if", "else", "repeat", "while", "function", "for", "in", "next", "break", "TRUE",
               "FALSE", "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_",
               "NA_complex_"}


def r_make_names(names):
    """
    R's make.names(names, unique = TRUE): syntactically valid, unique names; a reserved word and a
    missing value (None, NaN) end with a "." ("if.", "NA."). As R's, make.unique runs over the
    names that were already valid first, so they keep their name and a changed name that now
    equals one of them gets the suffix; the missing values come last, as in R's order().

    Examples:
    >>> r_make_names(["a b", "a.b", "1x", "a.b"])
    ['a.b.2', 'a.b', 'X1x', 'a.b.1']
    >>> r_make_names(["if", "if.", "NA", None, "NA."])
    ['if..1', 'if.', 'NA..1', 'NA..2', 'NA.']
    """
    missing = [r_is_na(name) for name in names]
    names = ["NA" if na else str(name) for name, na in zip(names, missing)]
    valid = []
    for name in names:
        name = re.sub(r"[^0-9A-Za-z._]", ".", name)
        if not re.match(r"^([A-Za-z]|\.(?![0-9]))", name):
            name = "X" + name
        if name in _R_RESERVED:
            name += "."
        valid.append(name)
    # R's order(names != names2): stable, with the missing values (NA there) last
    order = sorted(range(len(names)), key=lambda k: 2 if missing[k] else names[k] != valid[k])
    result = list(valid)
    for k, name in zip(order, r_make_unique([valid[k] for k in order])):
        result[k] = name
    return result


def r_color_ramp(low, high, n):
    """
    grDevices::colorRampPalette(c(low, high))(n): linear RGB steps as upper-case
    hex. R's rgb(..., maxColorValue = 255) truncates fractional channel values.
    """
    low = np.array([int(low[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    high = np.array([int(high[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    steps = np.linspace(0, 1, n)[:, None]
    rgb = np.floor(low + (high - low) * steps + 1e-9).astype(int)
    return ["#{:02X}{:02X}{:02X}".format(*row) for row in rgb]


_D65 = np.array([95.047, 100.0, 108.883])  # farver's white reference (ColorSpace's Xyz)


def _rgb_to_lab(rgb):
    """farver::decode_colour(to = "lab"): 0-255 sRGB to CIE Lab (D65), ColorSpace's formulas."""
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92) * 100.0
    xyz = np.array([c[0] * 0.4124564 + c[1] * 0.3575761 + c[2] * 0.1804375,
                    c[0] * 0.2126729 + c[1] * 0.7151522 + c[2] * 0.0721750,
                    c[0] * 0.0193339 + c[1] * 0.1191920 + c[2] * 0.9503041]) / _D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.array([116.0 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _lab_to_hex(lab):
    """farver::encode_colour(from = "lab"): CIE Lab (D65) to "#RRGGBB", rounded to even and capped to 0-255."""
    y = (lab[0] + 16.0) / 116.0
    f = np.array([lab[1] / 500.0 + y, y, y - lab[2] / 200.0])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787) * _D65 / 100.0
    rgb = np.array([xyz[0] * 3.2404542 + xyz[1] * -1.5371385 + xyz[2] * -0.4985314,
                    xyz[0] * -0.9692660 + xyz[1] * 1.8760108 + xyz[2] * 0.0415560,
                    xyz[0] * 0.0556434 + xyz[1] * -0.2040259 + xyz[2] * 1.0572252])
    with np.errstate(invalid="ignore"):
        rgb = np.where(rgb > 0.0031308, 1.055 * np.abs(rgb) ** (1 / 2.4) - 0.055, 12.92 * rgb) * 255.0
    channels = np.clip(np.rint(rgb), 0, 255).astype(int)  # farver's double2int rounds half to even
    return "#{:02X}{:02X}{:02X}".format(*channels)


def r_colour_ramp(colours):
    """
    scales::colour_ramp(colours), the palette of ggplot2's gradient scales (seq_gradient_pal and
    div_gradient_pal): the colors interpolated linearly in CIE Lab at x in [0, 1], as farver converts them.
    plotnine interpolates in RGB, so its midpoint of #FAFAFF and #56B1F7 is #A8D5FB where ggplot2's is #B3D5FB.

    Returns:
    function: x (array-like in [0, 1]) -> list of "#RRGGBB" (None for missing x).
    """
    lab = np.array([_rgb_to_lab(_r_rgb(c)) for c in colours])
    knots = np.linspace(0, 1, len(colours))

    def ramp(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return [None if np.isnan(v) else _lab_to_hex([np.interp(v, knots, lab[:, k]) for k in range(3)]) for v in x]
    return ramp


# R's color names are X11's; these four differ from the CSS colors matplotlib knows by the same names
_X11_CLASHES = {"gray": "#BEBEBE", "grey": "#BEBEBE", "green": "#00FF00", "maroon": "#B03060", "purple": "#A020F0"}


def _r_rgb(colour):
    """
    An R color as 0-255 RGB: "#RRGGBB" (or "#RRGGBBFF"), or one of R's names, read as R reads them: gray0 to
    gray100 from R's table, gray, green, maroon and purple as X11's, the other names as the CSS colors
    matplotlib knows (the same as X11's); R's numbered names such as "steelblue3" are not known here.
    """
    text = r_color(str(colour).strip())
    text = _X11_CLASHES.get(text.lower().replace(" ", ""), text)
    if not text.startswith("#"):
        from matplotlib.colors import to_hex
        try:
            text = to_hex(text.lower().replace(" ", ""))
        except ValueError:
            raise ValueError(f"unknown colour {colour!r}: give it as \"#RRGGBB\"") from None
    if len(text) == 9 and text[7:].upper() == "FF":
        text = text[:7]
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", text):
        raise ValueError(f"colour {colour!r}: only opaque \"#RRGGBB\" colours are supported")
    return [int(text[i:i + 2], 16) for i in (1, 3, 5)]


def r_scale_fill_gradient2(low="#832424", mid="#FFFFFF", high="#3A3A98", midpoint=0, **kwargs):
    """
    ggplot2's scale_fill_gradient2: plotnine's scale (the same mid-point rescaling, limits, legend and grey50
    for missing values) with ggplot2's palette, the colors interpolated in CIE Lab (r_colour_ramp) where
    plotnine interpolates in RGB, and ggplot2's censoring: values outside the limits are missing before they
    are rescaled (plotnine censors after, so with limits that aren't symmetric about the mid point it would
    color values that ggplot2 grays).

    The defaults are ggplot2's: low muted("red"), mid "white", high muted("blue"). kwargs go to plotnine's
    scale_fill_gradient2 (name, limits, ...).
    """
    from mizani.bounds import rescale_mid
    from plotnine import scale_fill_gradient2

    palette = r_colour_ramp([low, mid, high])  # reads R's color names, which plotnine may not know
    low, mid, high = ("#{:02X}{:02X}{:02X}".format(*_r_rgb(c)) for c in (low, mid, high))
    scale = scale_fill_gradient2(low=low, mid=mid, high=high, midpoint=midpoint, **kwargs)
    scale.palette = palette

    def rescaler(x, to=(0, 1), _from=None):
        x = np.array(x, dtype=float)
        _from = (np.nanmin(x), np.nanmax(x)) if _from is None else _from
        x[np.isfinite(x) & ((x < _from[0]) | (x > _from[1]))] = np.nan  # scales::censor() on the data's scale
        return rescale_mid(x, to=to, _from=_from, mid=midpoint)

    scale.rescaler = rescaler
    return scale


def r_rescale(x):
    """scales::rescale(x): x mapped linearly from its range to [0, 1]; 0.5 when the range is zero."""
    x = np.asarray(x, dtype=float)
    low, high = np.nanmin(x), np.nanmax(x)
    return np.where(np.isnan(x), np.nan, 0.5) if high == low else (x - low) / (high - low)


def r_recycle(values, length):
    """R's recycling of a vector to a given length."""
    values = list(values)
    if not values:
        return [np.nan] * length
    return [values[i % len(values)] for i in range(length)]


def r_recycle_arrays(*args, warn=True):
    """
    R's recycling of the arguments of vectorized arithmetic to the longest length, with R's warning
    when a length is not a multiple of the shorter ones. As in R, a matrix argument of the longest
    length keeps its shape and shorter vectors run down its columns. Returns the float arrays and
    whether all arguments were single numbers. warn=False leaves the warning to r_arith().
    """
    scalars = all(np.ndim(v) == 0 for v in args)
    arrays = [np.ravel(np.asarray(v, dtype=float), order="F") for v in args]
    n = max(len(v) for v in arrays) if all(len(v) for v in arrays) else 0
    if warn and any(n % len(v) for v in arrays if len(v)):
        warnings.warn("longer object length is not a multiple of shorter object length")
    shape = next((np.shape(v) for v in args if np.ndim(v) > 1 and np.size(v) == n), (n,))
    return [np.resize(v, n).reshape(shape, order="F") for v in arrays], scalars


def r_arith(op, x, y):
    """
    One R arithmetic operation op(x, y) on flat arrays (arithmetic.c): the shorter operand runs to
    the longer length, with R's warning when the longer is not a multiple of the shorter; a zero
    length gives an empty result. Chained calls follow R's order of operations, so the warnings
    and the recycled values are R's.
    """
    x, y = np.ravel(np.asarray(x, dtype=float)), np.ravel(np.asarray(y, dtype=float))
    n = max(len(x), len(y)) if len(x) and len(y) else 0
    if n and n % min(len(x), len(y)):
        warnings.warn("longer object length is not a multiple of shorter object length")
    with np.errstate(all="ignore"):  # R's arithmetic does not warn
        return op(np.resize(x, n), np.resize(y, n))


def r_sqrt(x):
    """R's sqrt(): NaN for a negative number, with the warning "NaNs produced" once per call."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        out = np.sqrt(x)
    if np.any(np.isnan(out) & ~np.isnan(x)):
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
    return out


def r_colon(from_, to):
    """
    R's from:to (seq_colon in src/main/seq.c): steps of 1 from `from_` towards
    `to`, counting down when to < from_, floor(|to - from_| + 1 + FLT_EPSILON)
    values. So 2:1 is c(2, 1) and 1:0 is c(1, 0): an rwf loop
    `for (i in 2:n)` runs twice when n is 1. Integers when from_ is a whole
    number, as R's.
    """
    n = int(abs(to - from_) + 1 + np.finfo(np.float32).eps)
    values = from_ + (1 if from_ <= to else -1) * np.arange(n)
    return values.astype(int) if float(from_).is_integer() else values.astype(float)


def r_round(x, digits=0):
    """
    R's round() for one number, a port of R 4's fround() (src/nmath/fround.c).

    Of the candidates floor(x * 10^d) / 10^d and ceil(x * 10^d) / 10^d it
    takes the one closer to x in double arithmetic, and the even one on a
    tie. Python's round() rounds the exact binary value instead, so it gives
    -0.1 for round(-0.05, 1) where R gives 0 (157 of 53,010 random cases
    differed; this port matched R 4.6.2 on all of them).
    """
    if x is None or pd.isna(x):
        return np.nan
    x = float(x)
    if not np.isfinite(x) or digits > 323 or x == 0.0:
        return x
    if digits < -308:
        return 0.0
    if digits == 0:
        return float(np.rint(x))
    dig = int(np.floor(digits + 0.5))
    sign = 1.0
    if x < 0:
        sign, x = -1.0, -x
    if dig > 0 and (np.floor(np.log2(x)) + 0.5) * np.log10(2) + dig > 15:  # more digits than a double holds
        return sign * x
    pow10 = 10.0 ** dig if dig >= 0 else 1.0 / 10.0 ** -dig
    x10 = pow10 * x
    i10 = np.floor(x10)
    down, up = i10 / pow10, np.ceil(x10) / pow10
    return sign * (up if up - x < x - down or (up - x == x - down and i10 % 2 == 1) else down)


def r_p_adjust(p, method="holm"):
    """
    R's stats::p.adjust(p, method): "holm", "hochberg", "hommel", "bonferroni",
    "BH" (alias "fdr"), "BY" or "none". Missing values stay missing and are not
    counted.
    """
    p = np.asarray(p, dtype=float)
    result = p.copy()
    keep = ~np.isnan(p)
    values = p[keep]
    n = len(values)
    if n <= 1 or method == "none":
        return result
    if n == 2 and method == "hommel":
        method = "hochberg"
    if method == "bonferroni":
        adjusted = np.minimum(1, n * values)
    elif method == "holm":
        order = np.argsort(values, kind="stable")
        adjusted = np.empty(n)
        adjusted[order] = np.minimum(1, np.maximum.accumulate((n - np.arange(n)) * values[order]))
    elif method in ("hochberg", "BH", "fdr", "BY"):
        order = np.argsort(-values, kind="stable")
        i = np.arange(n, 0, -1)
        if method == "hochberg":
            scaled = (n + 1 - i) * values[order]
        elif method == "BY":
            scaled = np.sum(1 / np.arange(1, n + 1)) * n / i * values[order]
        else:
            scaled = n / i * values[order]
        adjusted = np.empty(n)
        adjusted[order] = np.minimum(1, np.minimum.accumulate(scaled))
    elif method == "hommel":
        order = np.argsort(values, kind="stable")
        sorted_p = values[order]
        i = np.arange(1, n + 1)
        q = np.full(n, np.min(n * sorted_p / i))
        pa = q.copy()
        for m in range(n - 1, 1, -1):
            i1 = np.arange(n - m + 1)
            i2 = np.arange(n - m + 1, n)
            q1 = np.min(m * sorted_p[i2] / np.arange(2, m + 1))
            q[i1] = np.minimum(m * sorted_p[i1], q1)
            q[i2] = q[n - m]
            pa = np.maximum(pa, q)
        adjusted = np.empty(n)
        adjusted[order] = np.maximum(pa, sorted_p)
    else:
        raise ValueError(f"unknown p.adjust method {method!r}")
    result[keep] = adjusted
    return result


def _r_strip_chars(name, minlength):
    """The C routine behind R's abbreviate() (use.classes = TRUE) for one name."""
    chars = list(name.lstrip())
    if len(chars) < minlength:
        return "".join(chars)

    def first_char(i):
        return chars[i - 1].isspace()

    def last_char(i):
        return not chars[i - 1].isspace() and (i + 1 >= len(chars) or chars[i + 1].isspace())

    def lower_vowel(i):
        return chars[i] in "aeiou"

    n_space = 0
    upper = len(chars) - 1
    done = False
    trailing = True
    for i in range(upper, 0, -1):
        if i < len(chars) and chars[i].isspace():
            if trailing:
                del chars[i:]
            else:
                n_space += 1
        else:
            trailing = False
        if len(chars) - n_space <= minlength:
            done = True
            break
    tests = [lambda i: lower_vowel(i) and last_char(i), lambda i: lower_vowel(i) and not first_char(i),
             lambda i: chars[i].islower() and last_char(i), lambda i: chars[i].islower() and not first_char(i),
             lambda i: not first_char(i) and not chars[i].isspace()]
    for test in tests:
        if done:
            break
        for i in range(len(chars) - 1, 0, -1):
            if i < len(chars) and test(i):
                del chars[i]
            if len(chars) - n_space <= minlength:
                done = True
                break
    if len(chars) > minlength:
        chars = [chars[0]] + [c for c in chars[1:] if not c.isspace()]
    return "".join(chars)


def r_abbreviate(names, minlength=4):
    """R's abbreviate(names, minlength): drop lower-case vowels, then lower-case letters, from the end
    until the names are minlength characters long, lengthening duplicates until they are unique."""
    names = [str(name).strip(" ") for name in names]
    unique = list(dict.fromkeys(names))
    x = list(unique)
    redo = [True] * len(unique)
    length = minlength
    while True:
        for k, flag in enumerate(redo):
            if flag:
                x[k] = _r_strip_chars(unique[k], length)
        seen, duplicated = set(), []
        for value in x:
            duplicated.append(value in seen)
            seen.add(value)
        if not any(duplicated):
            break
        length += 1
        repeated = {x[k] for k, flag in enumerate(duplicated) if flag}
        redo = [value in repeated for value in x]
    mapping = dict(zip(unique, x))
    return [mapping[name] for name in names]


# glibc's order of the punctuation (before digits and letters), as 'sort(c("_", "-", ".", " "))' gives in R
_PUNCTUATION_RANK = {ord(c): i + 1 for i, c in enumerate(" _-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$")}


# ICU's second-level order of the accents U+0300 to U+036F, as sort() in R 4.6.2 orders "a" followed
# by each (á à ă â ǎ å ä ő ã ȧ ç ą ā ...); accents not listed follow by code point. E000 stands for
# the mark ICU gives æ, œ, ß and ð after all accents (ae < áe < æ, ss < ß)
_ICU_ACCENTS = ("034F 0332 0313 0343 0314 0301 0341 0300 0340 0306 0302 030C 030A 0342 0308 0344 "
                "030B 0303 0307 0338 0327 0328 0304 0352 033D 030D 030E 035D 0312 034A 034B 034C "
                "033F 0346 031A 0315 035B 033E 035E 0350 0351 0357 0356 0317 0319 033B 033C 035C "
                "031F 0348 0349 031C 031D 031E 034D 0318 0320 032A 033A 032C 0353 0354 032F 034E "
                "0347 0359 032B 0362 0316 0355 0329 035F 0333 035A 0337 0336 0335 0305 0309 030F "
                "0310 0311 031B 0321 0322 0323 0324 0325 0326 032D 032E 0330 0331 0334 0339 0345 "
                "0358 0360 0361 E000 0363 0368 0369 0364 036A 0365 036B 0366 036C 036D 0367 036E "
                "036F").split()
_ICU_ACCENT_RANK = {chr(int(code, 16)): i + 1 for i, code in enumerate(_ICU_ACCENTS)}
# letters ICU sorts as a base letter with an accent (ø after ȯ, đ ł ħ after ḑ, ð after all accents)
# or as two letters (æ œ ß); Unicode does not decompose them
_ICU_LETTERS = str.maketrans({"ø": "o\u0338", "Ø": "O\u0338", "đ": "d\u0335", "Đ": "D\u0335",
                              "ł": "l\u0335", "Ł": "L\u0335", "ħ": "h\u0335", "Ħ": "H\u0335",
                              "ð": "d\ue000", "Ð": "D\ue000", "æ": "a\ue000e", "Æ": "A\ue000E",
                              "œ": "o\ue000e", "Œ": "O\ue000E", "ß": "s\ue000s", "ẞ": "S\ue000S"})
# letters of their own that ICU puts after all words of a base letter (iz < ı < j, z < þ)
_ICU_OWN_LETTERS = str.maketrans({c: base + "\U0010ffff" for c, base in
                                  zip("ɐƒıŋĸŧþ", "afinqtz")})


def r_collate_key(text):
    """
    Sort key of R's sort() on text in an English UTF-8 locale (ICU): letters ignoring case and
    accents first (a < A < b, e < é < f), then the accents, then lower case before upper case.
    """
    decomposed = unicodedata.normalize("NFD", str(text)).translate(_ICU_LETTERS)
    marks = [c in _ICU_ACCENT_RANK or unicodedata.combining(c) > 0 for c in decomposed]
    plain = "".join(c for c, mark in zip(decomposed, marks) if not mark)
    plain = plain.translate(_PUNCTUATION_RANK).casefold().translate(_ICU_OWN_LETTERS)
    # ICU's second level: the accents of each letter in turn, no accent first (ενα < ένα)
    accents = []
    for c, mark in zip(decomposed, marks):
        if mark and accents:
            accents[-1] += chr(_ICU_ACCENT_RANK.get(c, ord(c)))
        else:
            accents.extend([""] * len(c.casefold()))  # a slot per letter of plain ("ß" is "ss")
    # third level: lower case before upper case, the final sigma last (σ < Σ < ς)
    return (plain, tuple(accents), str(text).casefold(),
            str(text).replace("ς", "\U0010ffff").swapcase())


# gtools 3.9.5's mixedorder() (numeric.type = "decimal", scientific = TRUE) cuts text at this pattern: a number
# with an optional sign, decimals ("1." and ".5" too) and an exponent; the rest is text
_GTOOLS_NUMBER = re.compile(r"[-+]?(?=\.?[0-9])[0-9]*(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?")
# R sorts text with ICU in a UTF-8 locale: the root order of the printable ASCII characters (letters case folded,
# checked with sort() in R 4.6.2, en_US.UTF-8); other characters follow by code point
_ICU_ASCII = " _-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$0123456789abcdefghijklmnopqrstuvwxyz"
_ICU_WEIGHT = {c: i for i, c in enumerate(_ICU_ASCII)}


def _mixedsort_piece(piece):
    """One text piece of gtools' mixedorder(): as.numeric() reads Inf, so gtools ranks that piece as a number."""
    word = piece.strip().lower()
    if word in ("inf", "+inf", "infinity", "+infinity", "-inf", "-infinity"):
        return (0, -np.inf if word.startswith("-") else np.inf, ())
    return (2, 0.0, tuple(_ICU_WEIGHT.get(c, len(_ICU_ASCII) + ord(c)) for c in piece.upper().casefold()))


def r_mixedsort_key(text):
    """
    Sort key of gtools::mixedsort(), for sorted(): the text is cut into numbers (with sign, decimals and
    exponent, by gtools' pattern, so "-2" sorts before "-1") and text. At each position numbers come first by
    value, then the end of a shorter string, then text by its upper case in R's (ICU's) order; "" comes first.
    Pieces that tie (2 and 2., or a and A) keep their input order, as R's order() keeps them: pass the values in
    R's order (that of unique()), not a set.
    """
    s = str(text)
    if s == "":
        return [(-1, 0.0, ())]  # mixedsort(blank.last = FALSE) puts blanks first
    key, start = [], 0
    for match in _GTOOLS_NUMBER.finditer(s):
        if match.start() > start:
            key.append(_mixedsort_piece(s[start:match.start()]))
        key.append((0, float(match.group()), ()))
        start = match.end()
    if start < len(s):
        key.append(_mixedsort_piece(s[start:]))
    key.append((1, 0.0, ()))  # a string that ends here ranks after the numbers and before the text at this position
    return key


def r_optim_bfgs(fn, gr, par, reltol=1.490116119384765625e-08, abstol=-np.inf, maxit=100):
    """
    R's optim(par, fn, gr, method = "BFGS"), a line-by-line port of vmmin()
    (Nash's variable metric method, R's src/appl/optim.c), so an estimate
    stops where R's does. reltol, abstol and maxit default to optim's.

    Returns:
    dict: par, value, convergence (0, or 1 when maxit was reached) and
    counts (function, gradient), as optim's.
    """
    stepredn, acctol, reltest = 0.2, 0.0001, 10.0
    b = np.array(par, dtype=float)
    n = b.size
    f = float(fn(b))
    if not np.isfinite(f):
        raise ValueError("initial value in 'vmmin' is not finite")
    fmin = f
    funcount = gradcount = 1
    g = np.array(gr(b), dtype=float)
    iteration = 1
    ilast = gradcount
    B = np.zeros((n, n))
    X, c, t = np.zeros(n), np.zeros(n), np.zeros(n)
    while True:
        if ilast == gradcount:
            B = np.eye(n)
        X[:], c[:] = b, g
        gradproj = 0.0
        for i in range(n):  # t = -B g, B kept in its lower triangle
            s = 0.0
            for j in range(i + 1):
                s -= B[i, j] * g[j]
            for j in range(i + 1, n):
                s -= B[j, i] * g[j]
            t[i] = s
            gradproj += s * g[i]
        if gradproj < 0.0:  # downhill: backtrack from a unit step
            steplength = 1.0
            accpoint = False
            while True:
                count = 0
                for i in range(n):
                    b[i] = X[i] + steplength * t[i]
                    if reltest + X[i] == reltest + b[i]:
                        count += 1
                if count < n:
                    f = float(fn(b))
                    funcount += 1
                    accpoint = bool(np.isfinite(f)) and f <= fmin + gradproj * steplength * acctol
                    if not accpoint:
                        steplength *= stepredn
                if count == n or accpoint:
                    break
            enough = f > abstol and abs(f - fmin) > reltol * (abs(fmin) + reltol)
            if not enough:
                count = n
                fmin = f
            if count < n:  # progress: BFGS update of B
                fmin = f
                g = np.array(gr(b), dtype=float)
                gradcount += 1
                iteration += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[i] - c[i]
                    D1 += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i, j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j, i] * c[j]
                        X[i] = s
                        D2 += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i, j] += (D2 * t[i] * t[j] - X[i] * t[j] - t[i] * X[j]) / D1
                else:
                    ilast = gradcount
            elif ilast < gradcount:  # no progress: restart from the gradient
                count = 0
                ilast = gradcount
        else:  # uphill: restart unless just restarted
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if iteration >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount  # periodic restart
        if count == n and ilast == gradcount:
            break
    return {"par": b, "value": fmin, "convergence": 0 if iteration < maxit else 1,
            "counts": (funcount, gradcount)}


# R's (X11's) levels of gray0 ... gray100, from grDevices::col2rgb(); no rounding rule gives all of them
_R_GRAY = (
    0, 3, 5, 8, 10, 13, 15, 18, 20, 23, 26, 28, 31, 33, 36, 38, 41, 43, 46, 48, 51, 54, 56, 59, 61,
    64, 66, 69, 71, 74, 77, 79, 82, 84, 87, 89, 92, 94, 97, 99, 102, 105, 107, 110, 112, 115, 117,
    120, 122, 125, 127, 130, 133, 135, 138, 140, 143, 145, 148, 150, 153, 156, 158, 161, 163, 166,
    168, 171, 173, 176, 179, 181, 184, 186, 189, 191, 194, 196, 199, 201, 204, 207, 209, 212, 214,
    217, 219, 222, 224, 227, 229, 232, 235, 237, 240, 242, 245, 247, 250, 252, 255
)


def r_color(name):
    """An R color name for matplotlib/plotnine: R's "gray25"/"grey25" become R's hex, others pass through."""
    match = re.fullmatch(r"gr[ae]y(\d{1,3})", str(name))
    if match and int(match.group(1)) <= 100:
        return "#{0:02X}{0:02X}{0:02X}".format(_R_GRAY[int(match.group(1))])
    return name


def r_uniroot(f, lower, upper, f_lower=None, f_upper=None, tol=np.finfo(float).eps ** 0.25, maxiter=1000):
    """
    R's uniroot(f, c(lower, upper), tol = tol)$root, a line-by-line port of
    R_zeroin2() (Brent's method, R's src/library/stats/src/zeroin.c), so a
    loose tol stops where R's does. f_lower/f_upper default to f(lower) and
    f(upper); as uniroot, their signs must differ.
    """
    eps = np.finfo(float).eps
    a, b = float(lower), float(upper)
    fa = float(f(a)) if f_lower is None else float(f_lower)
    fb = float(f(b)) if f_upper is None else float(f_upper)
    if fa * fb > 0:
        raise ValueError("f() values at end points not of opposite sign")
    c, fc = a, fa
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(maxiter + 1):
        prev_step = b - a
        if abs(fc) < abs(fb):  # b becomes the best approximation
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol_act = 2 * eps * abs(b) + tol / 2
        new_step = (c - b) / 2
        if abs(new_step) <= tol_act or fb == 0.0:
            return b
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):  # try interpolation
            cb = c - b
            if a == c:  # linear
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:  # inverse quadratic
                q, t1, t2 = fa / fc, fb / fc, fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0 else -tol_act
        a, fa = b, fb
        b += new_step
        fb = float(f(b))
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b


def r_make_unique(names, sep="."):
    """
    R's make.unique(names, sep): a repeated name gets sep and the first count
    (1, 2, ...) that makes it unique, as rbind() does to row names with
    sep = "" (E1, E1 -> E1, E11).
    """
    names = [str(name) for name in names]
    used, seen, counts, result = set(names), set(), {}, []
    for name in names:
        if name not in seen:
            seen.add(name)
            result.append(name)
            continue
        count = counts.get(name, 0)
        while True:
            count += 1
            candidate = f"{name}{sep}{count}"
            if candidate not in used:
                break
        counts[name] = count
        used.add(candidate)
        result.append(candidate)
    return result


def r_optimize(f, lower, upper, tol=np.finfo(float).eps ** 0.25):
    """
    R's optimize(f, c(lower, upper), tol = tol)$minimum, a line-by-line port
    of Brent_fmin() (R's src/library/stats/src/optimize.c), so a loose tol
    stops where R's does. As R, a non-finite f is replaced by the largest
    double.
    """
    def value(x):
        result = float(f(x))
        return result if np.isfinite(result) else np.finfo(float).max

    c = (3.0 - np.sqrt(5.0)) * 0.5  # squared inverse of the golden ratio
    eps = np.sqrt(np.finfo(float).eps)
    a, b = float(lower), float(upper)
    v = w = x = a + c * (b - a)
    d = e = 0.0
    fx = fv = fw = value(x)
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            break
        p = q = r = 0.0
        if abs(e) > tol1:  # fit a parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):  # golden-section step
            e = (b - x) if x < xm else (a - x)
            d = c * e
        else:  # parabolic-interpolation step
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1 if x < xm else -tol1
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = value(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def _r_dnorm(x, sd=1, mean=0):
    """
    R's dnorm(x, mean, sd) (dnorm4 in nmath/dnorm.c): its accurate tail for |x - mean| / sd >= 5,
    Inf at the mean and 0 elsewhere when sd = 0, 0 for an infinite sd, and NaN with the warning
    "NaNs produced" for a negative sd.
    """
    one_over_sqrt_2pi = 0.398942280401432677939946059934
    x, mean, sd = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, mean, sd)))
    with np.errstate(all="ignore"):
        z = np.abs((x - mean) / sd)
        result = one_over_sqrt_2pi * np.exp(-0.5 * z * z) / sd
        tail = z >= 5
        if tail.any():
            zt, sdt = z[tail], sd[tail]
            x1 = np.ldexp(np.rint(np.ldexp(zt, 16)), -16)
            x2 = zt - x1
            values = one_over_sqrt_2pi / sdt * (np.exp(-0.5 * x1 * x1)
                                                * np.exp((-0.5 * x2 - x1) * x2))
            values[zt > np.sqrt(-2 * 0.693147180559945309417232121458 * (-1021 + 1 - 53))] = 0.0
            result[tail] = values
    result = np.where(sd == 0, np.where(x == mean, np.inf, 0.0), result)
    result = np.where(np.isinf(sd) & (sd > 0) & ~np.isnan(x + mean), 0.0, result)
    negative = (sd < 0) & ~np.isnan(x + mean)
    if negative.any():
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
    return np.where(negative, np.nan, result)


# R's t and F quantiles: scipy's t.ppf is up to 4e-11 (relative) from R's qt in scipy 1.15 and up
# to 80 ulp in 1.18, f.isf up to 6000 ulp in 1.15; these follow R's algorithms (nmath/qt.c, qf.c)
_DBL_EPSILON = np.finfo(float).eps
_DBL_MIN = np.finfo(float).tiny
_DBL_MAX = np.finfo(float).max


def _r_qnorm(p):
    """R's qnorm(p) for 0 < p < 1 (Wichura's AS 241, nmath/qnorm.c); scipy's ndtri is an ulp off."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return (q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r
                          + 67265.770927008700853) * r + 45921.953931549871457) * r
                        + 13731.693765509461125) * r + 1971.5909503065514427) * r
                      + 133.14166789178437745) * r + 3.387132872796366608)
                / (((((((r * 5226.495278852854561 + 28729.085735721942674) * r
                        + 39307.89580009271061) * r + 21213.794301586595867) * r
                      + 5394.1960214247511077) * r + 687.1870074920579083) * r
                    + 42.313330701600911252) * r + 1.0))
    r = math.sqrt(-math.log(0.5 - p + 0.5 if q > 0 else p))
    if r <= 5:
        r -= 1.6
        value = ((((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r
                       + 0.24178072517745061177) * r + 1.27045825245236838258) * r
                     + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                   + 4.6303378461565452959) * r + 1.42343711074968357734)
                 / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r
                         + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
                       + 0.68976733498510000455) * r + 1.6763848301838038494) * r
                     + 2.05319162663775882187) * r + 1.0))
    else:
        r -= 5
        value = ((((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r
                       + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
                     + 0.29656057182850489123) * r + 1.7848265399172913358) * r
                   + 5.4637849111641143699) * r + 6.6579046435011037772)
                 / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r
                         + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
                       + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
                     + 0.59983220655588793769) * r + 1.0))
    return -value if q < 0 else value


def _r_pt_upper(q, df):
    """R's pt(q, df, lower.tail = FALSE) for q >= 0, through the incomplete beta as nmath/pt.c."""
    from scipy import special
    nx = 1 + (q / df) * q
    if nx > 1e100:
        value = math.exp(-0.5 * df * (2 * math.log(abs(q)) - math.log(df))
                         - special.betaln(0.5 * df, 0.5) - math.log(0.5 * df))
    elif df > q * q:
        value = special.betaincc(0.5, df / 2, q * q / (df + q * q))
    else:
        value = special.betainc(df / 2, 0.5, 1 / nx)
    return float(value) / 2


def _r_pt(q, df):
    """R's pt(q, df) for df > 0."""
    return 0.5 - _r_pt_upper(q, df) + 0.5 if q > 0 else _r_pt_upper(-q, df)


def r_pt(q, df, lower_tail=True):
    """
    R's pt(q, df, lower.tail) for df > 0: nmath/pt.c's incomplete beta of the same argument, with
    scipy's betainc for R's pbeta. Within a few ulp of R where scipy's t.cdf and t.sf are up to 16
    ulp off. A float for scalar arguments, else an array.

    Parameters:
    q (float or array-like): The quantiles.
    df (float or array-like): The degrees of freedom.
    lower_tail (bool): P[T <= q] when True, else P[T > q].

    Returns:
    float or numpy.ndarray: the probabilities.

    Examples:
    >>> round(r_pt(-2.0, 10), 12), round(r_pt(2.0, 10, lower_tail=False), 12)
    (0.036694017385, 0.036694017385)
    """
    def one(value, degrees):
        if math.isnan(value) or math.isnan(degrees):
            return value + degrees
        if math.isinf(value):
            return 0.0 if (value < 0) == bool(lower_tail) else 1.0
        return _r_pt(value, degrees) if lower_tail else _r_pt(-value, degrees)
    result = np.vectorize(one, otypes=[float])(q, df)
    return float(result) if result.ndim == 0 else result


def _r_dt(q, df):
    """The density of Student's t, for the Taylor steps of _r_qt_one()."""
    from scipy import special
    return math.exp(special.gammaln((df + 1) / 2) - special.gammaln(df / 2)
                    - 0.5 * math.log(df * math.pi) - (df + 1) / 2 * math.log1p(q * q / df))


def _r_tanpi(x):
    """R's tanpi(x): tan(pi x), exact at multiples of 1/4."""
    x = math.fmod(x, 1.0)
    x = x + 1 if x <= -0.5 else x - 1 if x > 0.5 else x
    if x in (0.0, 0.5):
        return 0.0 if x == 0 else math.nan
    return 1.0 if x == 0.25 else -1.0 if x == -0.25 else math.tan(math.pi * x)


def _r_qt_df_below_one(p, df):
    """R's qt(p, df) for 0 < df < 1, p the lower tail: bisection on pt()."""
    if p > 1 - _DBL_EPSILON:
        return math.inf
    target = min(1 - _DBL_EPSILON, p * (1 + 1e-11))
    upper = 1.0
    while upper < _DBL_MAX and _r_pt(upper, df) < target:
        upper *= 2
    target = p * (1 - 1e-11)
    lower = -1.0
    while lower > -_DBL_MAX and _r_pt(lower, df) > target:
        lower *= 2
    for _ in range(1000):
        middle = 0.5 * (lower + upper)
        if _r_pt(middle, df) > p:
            upper = middle
        else:
            lower = middle
        if not upper - lower > 1e-13 * abs(middle):
            break
    return 0.5 * (lower + upper)


def _r_qt_one(p, df, lower_tail):
    """R's qt(p, df, lower.tail) for one p and df (nmath/qt.c without log.p)."""
    if math.isnan(p) or math.isnan(df):
        return p + df
    if p < 0 or p > 1 or df <= 0:
        return math.nan
    if p in (0.0, 1.0):
        return -math.inf if (p == 0) == lower_tail else math.inf
    if df < 1:
        return _r_qt_df_below_one(p if lower_tail else 0.5 - p + 0.5, df)
    if df > 1e20:
        return _r_qnorm(p if lower_tail else 0.5 - p + 0.5)
    negative = (not lower_tail or p < 0.5) and (lower_tail or p > 0.5)
    tails = 2 * (p if negative == lower_tail else 0.5 - p + 0.5)  # both tails beyond |q|
    if abs(df - 2) < 1e-12:
        if tails <= _DBL_MIN:
            q = math.inf
        elif 3 * tails < _DBL_EPSILON:
            q = 1 / math.sqrt(tails)
        elif tails > 0.9:
            q = (1 - tails) * math.sqrt(2 / (tails * (2 - tails)))
        else:
            q = math.sqrt(2 / (tails * (2 - tails)) - 2)
        return -q if negative else q
    if df < 1 + 1e-12:  # Cauchy
        q = 0.0 if tails == 1 else 1 / _r_tanpi(tails / 2)
        return -q if negative else q
    # Hill's (1970) algorithm 396
    a = 1 / (df - 0.5)
    b = 48 / (a * a)
    c = ((20700 * a / b - 98) * a - 16) * a + 96.36
    d = ((94.5 / (b + c) - 3) / b + 1) * math.sqrt(a * math.pi / 2) * df
    y = (d * tails) ** (2.0 / df)
    x = 0.0
    small = y < _DBL_EPSILON
    if small:
        x = (math.log(d) + math.log(2) + math.log(tails / 2)) / df
        y = math.exp(2 * x)
    if (df < 2.1 and tails > 0.5) or y > 0.05 + a:  # asymptotic inverse expansion about the normal
        x = _r_qnorm(0.5 * tails)
        y = x * x
        if df < 5:
            c += 0.3 * (df - 4.5) * (x + 0.6)
        c = (((0.05 * d * x - 5) * x - 7) * x - 2) * x + b + c
        y = (((((0.4 * y + 6.3) * y + 36) * y + 94.5) / c - y - 3) / b + 1) * x
        q = math.sqrt(df * math.expm1(a * y * y))
    elif small and x < -math.log(2) * 53:
        q = math.sqrt(df) * math.exp(-x)
    else:
        y = (((1 / (((df + 6) / (df * y) - 0.089 * d - 0.822) * (df + 2) * 3) + 0.5 / (df + 4)) * y
              - 1) * (df + 1) / (df + 2) + 1 / y)
        q = math.sqrt(df * y)
    # Hill's (1981) two-term Taylor steps
    big = abs(math.sqrt(_DBL_MAX / 2) - df)
    for _ in range(10):
        density = _r_dt(q, df)
        if not density > 0:
            break
        x = (_r_pt_upper(q, df) - tails / 2) / density
        if not (math.isfinite(x) and abs(x) > 1e-14 * abs(q)):
            break
        f = q * (df + 1) / (2 * (q * q + df)) if abs(q) < big else (df + 1) / (2 * (q + df / q))
        step = x * (1 + x * f)
        if math.isfinite(step) and math.isfinite(q + step):
            q += step
        elif math.isfinite(q + x):
            q += x
        else:
            break
    return -q if negative else q


def r_qt(p, df, lower_tail=True):
    """
    R's qt(p, df, lower.tail): a port of nmath/qt.c (Hill's algorithm and its Taylor steps on pt()),
    within a few ulp of R where scipy's t.ppf is up to 4e-11 (relative) away. A float for scalar
    arguments, else an array.
    """
    result = np.vectorize(_r_qt_one, otypes=[float])(p, df, bool(lower_tail))
    return float(result) if result.ndim == 0 else result


def _r_qf_one(p, df1, df2, lower_tail):
    """R's qf(p, df1, df2, lower.tail) for one set of arguments (nmath/qf.c)."""
    from scipy import special, stats
    if math.isnan(p) or math.isnan(df1) or math.isnan(df2):
        return p + df1 + df2
    if df1 <= 0 or df2 <= 0 or p < 0 or p > 1:
        return math.nan
    if p in (0.0, 1.0):
        return 0.0 if (p == 0) == lower_tail else math.inf
    if df1 <= df2 and df2 > 4e5:
        if math.isinf(df1):
            return 1.0
        chisq = stats.chi2.ppf(p, df1) if lower_tail else stats.chi2.isf(p, df1)
        return float(chisq) / df1
    if df1 > 4e5:
        return df2 / float(stats.chi2.isf(p, df2) if lower_tail else stats.chi2.ppf(p, df2))
    # qbeta(p, df2 / 2, df1 / 2, !lower.tail)
    inverse = special.betainccinv if lower_tail else special.betaincinv
    x = inverse(df2 / 2, df1 / 2, p)
    return (1 / float(x) - 1) * (df2 / df1)


def r_qf(p, df1, df2, lower_tail=True):
    """
    R's qf(p, df1, df2, lower.tail): (1 / qbeta(p, df2 / 2, df1 / 2, !lower.tail) - 1) * df2 / df1,
    as nmath/qf.c, with scipy's inverse incomplete beta for qbeta. A float for scalar arguments,
    else an array. As R (math3 in arithmetic.c), a NaN from arguments that are not NaN (df1 or
    df2 <= 0, p outside [0, 1]) gives the warning "NaNs produced" once per call.
    """
    result = np.vectorize(_r_qf_one, otypes=[float])(p, df1, df2, bool(lower_tail))
    given = np.isnan(np.asarray(p, dtype=float) + np.asarray(df1, dtype=float)
                     + np.asarray(df2, dtype=float))
    if np.any(np.isnan(result) & ~given):
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
    return float(result) if result.ndim == 0 else result


def _r_lbeta(a, b):
    """
    R's lbeta(a, b) (nmath/lbeta.c): with an argument of 10 or more from lgammacor, which keeps the
    digits that lgamma(a) + lgamma(b) - lgamma(a + b) loses (1e-12 for a = 3, b = 1000), else from
    gamma functions (scipy's, within a few ulp of R's gammafn).

    Parameters:
    a (float): The first parameter, >= 0.
    b (float): The second parameter, >= 0.

    Returns:
    float: log(beta(a, b)).

    Examples:
    >>> round(_r_lbeta(3.0, 1000.0), 10)
    -20.0331161594
    """
    from scipy import special
    try:
        from ._ptukey import _M_LN_SQRT_2PI, _lgamma, _lgammacor
    except ImportError:
        from _ptukey import _M_LN_SQRT_2PI, _lgamma, _lgammacor
    if math.isnan(a) or math.isnan(b):
        return a + b
    p, q = min(a, b), max(a, b)
    if p < 0:
        return math.nan
    if p == 0:
        return math.inf
    if math.isinf(q):
        return -math.inf
    if p >= 10:
        corr = float(_lgammacor(p) + _lgammacor(q) - _lgammacor(p + q))
        return (math.log(q) * -0.5 + _M_LN_SQRT_2PI + corr + (p - 0.5) * math.log(p / (p + q))
                + q * math.log1p(-p / (p + q)))
    if q >= 10:
        corr = float(_lgammacor(q) - _lgammacor(p + q))
        return (float(_lgamma(p)) + corr + p - p * math.log(p + q)
                + (q - 0.5) * math.log1p(-p / (p + q)))
    if p < 1e-306:
        return float(special.gammaln(p) + (special.gammaln(q) - special.gammaln(p + q)))
    return math.log(float(special.gamma(p) * (special.gamma(q) / special.gamma(p + q))))


def _r_pnbeta_lower(x, o_x, a, b, ncp):
    """
    nmath/pnbeta.c's pnbeta_raw: P[X <= x] of a noncentral beta (AS 226 with R's changes), summed
    from the Poisson term of largest weight on until the bound of the error left falls to 1e-9 (R's
    errmax) or after 10000 terms. o_x is 1 - x, given apart as R does; scipy's betainc stands in for
    toms708's bratio (up to 9e-16 off at 0.95). lbeta and lgammafn are R's (_r_lbeta, _ptukey._lgamma).
    R keeps the sums in long double, which changes nothing here (tried).
    """
    from scipy import special
    if x < 0 or o_x > 1 or (x == 0 and o_x == 1):
        return 0.0
    if x > 1 or o_x < 0 or (x == 1 and o_x == 0):
        return 1.0
    try:
        from ._ptukey import _lgamma
    except ImportError:
        from _ptukey import _lgamma

    def lgammafn(value):
        return float(_lgamma(value))

    errmax, itrmax = 1.0e-9, 10000
    c = ncp / 2
    x0 = math.floor(max(c - 7 * math.sqrt(c), 0.0))
    a0 = a + x0
    lbeta = _r_lbeta(a0, b)
    # bratio(a0, b, x, o_x): from the smaller of x and 1 - x
    temp = float(special.betainc(a0, b, x) if x <= 0.5 else special.betaincc(b, a0, o_x))
    gx = math.exp(a0 * math.log(x) + b * (math.log1p(-x) if x < 0.5 else math.log(o_x)) - lbeta
                  - math.log(a0))
    q = math.exp(-c + x0 * math.log(c) - lgammafn(x0 + 1)) if a0 > a else math.exp(-c)
    sumq = 1 - q
    ans = q * temp
    j = x0
    while True:
        j += 1
        temp -= gx
        gx *= x * (a + b + j - 1) / (a + j)
        q *= c / j
        sumq -= q
        ans += temp * q
        errbd = (temp - gx) * sumq
        if not (errbd > errmax and j < itrmax + x0):
            break
    if errbd > errmax:
        warnings.warn("full precision may not have been achieved in 'pnbeta'", RuntimeWarning,
                      stacklevel=4)
    if j >= itrmax + x0:
        warnings.warn("convergence failed in 'pnbeta'", RuntimeWarning, stacklevel=4)
    return ans


def _r_pnf_one(q, df1, df2, ncp, lower_tail):
    """R's pf(q, df1, df2, ncp, lower.tail) for one set of arguments (nmath/pnf.c)."""
    from scipy import stats
    if math.isnan(q) or math.isnan(df1) or math.isnan(df2) or math.isnan(ncp):
        return q + df2 + df1 + ncp
    if df1 <= 0 or df2 <= 0 or ncp < 0 or math.isinf(ncp) or (math.isinf(df1) and math.isinf(df2)):
        return math.nan
    if q <= 0 or math.isinf(q):
        return 0.0 if (q <= 0) == lower_tail else 1.0
    if df2 > 1e8:  # R's pnchisq(q * df1, df1, ncp), with scipy's ncx2 in its place
        chisq = stats.ncx2.cdf if lower_tail else stats.ncx2.sf
        return float(chisq(q * df1, df1, ncp))
    y = (df1 / df2) * q
    ans = _r_pnbeta_lower(y / (1 + y), 1 / (1 + y), df1 / 2, df2 / 2, ncp)
    if lower_tail:
        return ans
    if ans > 1 - 1e-10:
        warnings.warn("full precision may not have been achieved in 'pnbeta'", RuntimeWarning,
                      stacklevel=3)
    return 1 - min(ans, 1.0)


def r_pnf(q, df1, df2, ncp, lower_tail=True):
    """
    R's pf(q, df1, df2, ncp, lower.tail), the noncentral F: nmath's pnbeta series as R sums it, which
    stops once the error left is below 1e-9, so R's values are that far from the exact ones (scipy's
    ncf.sf, more exact, differed from R by up to 2e-8). Within about 5e-15 (relative) of R. A float
    for scalar arguments, else an array. As R (math4 in arithmetic.c), a NaN from arguments that are
    not NaN (df1 or df2 <= 0, ncp < 0 or Inf) gives the warning "NaNs produced" once per call.

    Parameters:
    q (float or array-like): The quantiles.
    df1 (float or array-like): The degrees of freedom of the numerator.
    df2 (float or array-like): The degrees of freedom of the denominator.
    ncp (float or array-like): The noncentrality parameter.
    lower_tail (bool): P[F <= q] when True, else P[F > q].

    Returns:
    float or numpy.ndarray: the probabilities.

    Examples:
    >>> round(r_pnf(3.354130828529197, 2, 27, 4.5, lower_tail=False), 12)
    0.417804131012
    """
    result = np.vectorize(_r_pnf_one, otypes=[float])(q, df1, df2, ncp, bool(lower_tail))
    given = np.isnan(np.asarray(q, dtype=float) + np.asarray(df1, dtype=float)
                     + np.asarray(df2, dtype=float) + np.asarray(ncp, dtype=float))
    if np.any(np.isnan(result) & ~given):
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
    return float(result) if result.ndim == 0 else result


def _r_inf_to_nan(values):
    """R's res[is.infinite(res)] <- NaN."""
    return np.where(np.isinf(values), np.nan, values)


def _r_lm_kept_columns(x, tol=1e-7):
    """
    The columns of the model matrix x that R's lm keeps, as LINPACK's dqrdc2 (tol 1e-7) decides
    from left to right: a column whose part orthogonal to the kept columns before it is below tol
    times its own norm (a zero column too) is aliased, its coefficient NA, and moves to the end.
    """
    kept = []
    q = np.zeros((x.shape[0], 0))
    for j in range(x.shape[1]):
        column = x[:, j]
        rest = column - q @ (q.T @ column)
        if np.linalg.norm(rest) >= tol * (np.linalg.norm(column) or 1.0):
            kept.append(j)
            q = np.linalg.qr(x[:, kept])[0]
    return kept


def r_lm_influence(x, residuals):
    """
    R's lm.influence() of an unweighted least squares fit with model matrix x, and the measures
    stats computes from it: hat values (1 from 1 - 10 eps up), the leave-one-out sigma (lminfl.f:
    sqrt(RSS / (n - p - 1)) for a hat value of 1), dfbeta, rstandard, rstudent, cooks.distance,
    dffits and covratio, with R's NaN for a hat value of 1. As lm.influence, residuals below 100
    eps times their median absolute value count as 0 in sigma, dfbeta, rstandard and rstudent.
    An aliased model (rank below the columns of x) is R's: the QR of the kept columns
    (_r_lm_kept_columns) gives the hat values, p is the rank, and dfbeta has a column for each
    kept column only (R's coefficients that are not NA); "kept" lists them and "rank" is lm's.
    """
    eps = np.finfo(float).eps
    x = np.asarray(x, dtype=float)
    res = np.asarray(residuals, dtype=float)
    n = x.shape[0]
    kept = _r_lm_kept_columns(x)
    rank = len(kept)
    q, r = np.linalg.qr(x[:, kept])
    e = np.where(np.abs(res) < 100 * eps * np.median(np.abs(res)), 0.0, res)
    hat = np.sum(q ** 2, axis=1)
    hat = np.where(hat >= 1 - 10 * eps, 1.0, hat)
    omh = 1 - hat
    total = np.sum(e ** 2)
    sd = np.sqrt(np.sum(res ** 2) / (n - rank))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.where(hat < 1, np.sqrt((total - e ** 2 / omh) / (n - rank - 1)),
                         np.sqrt(total / (n - rank - 1)))
        if rank == 0:  # lm.influence: sigma from all residuals and the residual df n
            sigma = np.full(n, np.sqrt(np.sum(res ** 2) / n))
        dfbeta = (q @ np.linalg.inv(r).T) * np.where(hat == 1, 0.0, e / omh)[:, None]
        e_star = _r_inf_to_nan(res / (sigma * np.sqrt(omh)))
        result = {
            "hat": hat, "sigma": sigma, "dfbeta": dfbeta,
            "rstandard": _r_inf_to_nan(e / (sd * np.sqrt(omh))),
            "rstudent": _r_inf_to_nan(e / (sigma * np.sqrt(omh))),
            "cooks": _r_inf_to_nan((res / (omh * sd)) ** 2 * hat / rank),
            "dffits": _r_inf_to_nan(res * np.sqrt(hat) / (sigma * omh)),
            "covratio": 1 / (omh * (((n - rank - 1) + e_star ** 2) / (n - rank)) ** rank),
            "kept": kept, "rank": rank,
        }
    return result


def r_bw_nrd0(x):
    """R's bw.nrd0(x): 0.9 * min(sd, IQR / 1.34) * n^-0.2, IQR from R's type 7 quantiles."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        raise ValueError("need at least 2 data points")
    ordered = np.sort(x)

    def quantile7(p):  # R's quantile(type = 7), its own formula
        index = 1 + (len(ordered) - 1) * p
        lo, hi = int(np.floor(index)), int(np.ceil(index))
        q = ordered[lo - 1]
        if index > lo and ordered[hi - 1] != q:
            h = index - lo
            q = (1 - h) * q + h * ordered[hi - 1]
        return q

    hi = float(np.std(x, ddof=1))
    lo = min(hi, (quantile7(0.75) - quantile7(0.25)) / 1.34)
    if not lo:
        lo = hi or abs(x[0]) or 1.0
    return 0.9 * lo * len(x) ** -0.2


def r_density(x, bw="nrd0", adjust=1, n=512, from_=None, to=None, cut=3, ext=4):
    """
    R's density(x, bw, adjust, n = n, from, to, cut, ext) with the Gaussian
    kernel: R's linear binning (BinDist) on its grid, the FFT convolution and
    linear interpolation onto n points (R >= 4.4 coordinates). Missing values
    must be removed first (R's na.rm); non-finite values are dropped as R's.

    Returns:
    tuple: (x, y, bw) as density()'s $x, $y and $bw.
    """
    x = np.asarray(x, dtype=float)
    total = len(x)
    x = x[np.isfinite(x)]
    nx = len(x)
    weights = np.full(nx, 1 / nx)
    n_user = n
    n = max(n, 512)
    if n > 512:
        n = 2 ** int(np.ceil(np.log2(n)))
    if isinstance(bw, str):
        if bw.lower() != "nrd0":
            raise ValueError("only bw = 'nrd0' (R's default) is supported")
        bw = r_bw_nrd0(x)
    bw = adjust * bw
    if bw <= 0:
        raise ValueError("'bw' is not positive.")
    from_ = x.min() - cut * bw if from_ is None else from_
    to = x.max() + cut * bw if to is None else to
    lo, up = from_ - ext * bw, to + ext * bw
    # BinDist (massdist.c): each point's weight split between its two grid neighbors, added in data order
    delta = (up - lo) / (n - 1)
    position = (x - lo) / delta
    ix = np.floor(position).astype(int)
    fx = position - ix
    index = np.column_stack([ix, ix + 1]).ravel()
    mass = np.column_stack([weights * (1 - fx), weights * fx]).ravel()
    keep = np.column_stack([(ix >= 0) & (ix <= n - 1), (ix >= -1) & (ix <= n - 2)]).ravel()
    y = np.zeros(2 * n)
    np.add.at(y, index[keep], mass[keep])
    y *= nx / total
    # seq.int(from, to, length.out) is from + i * by with the last point set to `to`: np.linspace, bit for bit
    kords = np.linspace(0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)
    kords[n + 1:] = -kords[n - 1:0:-1]
    kords = _r_dnorm(kords, bw)
    # R's fft(z, inverse = TRUE) / length(y) is numpy's normalized ifft
    kords = np.maximum(0, np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kords))).real[:n])
    xords = np.linspace(lo, up, n)
    grid = np.linspace(from_, to, n_user)
    # approx(): y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i])), exact at the nodes
    i = np.clip(np.searchsorted(xords, grid, side="right") - 1, 0, n - 2)
    j = i + 1
    values = kords[i] + (kords[j] - kords[i]) * ((grid - xords[i]) / (xords[j] - xords[i]))
    values = np.where(grid == xords[j], kords[j], np.where(grid == xords[i], kords[i], values))
    return grid, values, bw


def r_pretty(x, n=5, min_n=None, shrink_sml=0.75, high_u_bias=1.5, u5_bias=None, eps_correct=0, f_min=2 ** -20):
    """
    R's pretty(x, n, min.n, ...) (R >= 4.2, bounds = TRUE): a port of R_pretty()
    (src/appl/pretty.c) and pretty.default(), giving R's round breakpoints.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return x
    n = int(n)
    min_n = n // 3 if min_n is None else int(min_n)
    h, h5 = high_u_bias, (0.5 + 1.5 * high_u_bias if u5_bias is None else u5_bias)
    eps, rounding_eps = np.finfo(float).eps, 1e-10
    lo = lo_ = float(x.min())
    up = up_ = float(x.max())
    dx = up_ - lo_
    if dx == 0 and up_ == 0:
        cell, i_small = 1.0, True
    else:
        cell = max(abs(lo_), abs(up_))
        bound = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        bound *= max(1, n) * eps
        i_small = dx < cell * bound * 3
    if i_small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= shrink_sml
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx
        if n > 1:
            cell /= n
    subsmall = f_min * np.finfo(float).tiny or np.finfo(float).tiny
    if cell < subsmall:
        cell = subsmall
    elif cell > np.finfo(float).max / 1.25:
        cell = np.finfo(float).max / 1.25
    base = 10.0 ** np.floor(np.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    ns = np.floor(lo_ / unit + rounding_eps)
    nu = np.ceil(up_ / unit - rounding_eps)
    if eps_correct and (eps_correct > 1 or not i_small):
        lo = lo_ * (1 - eps) if lo_ != 0 else -np.finfo(float).tiny
        up = up_ * (1 + eps) if up_ != 0 else np.finfo(float).tiny
    while ns * unit > lo + rounding_eps * unit:
        ns -= 1
    while not np.isfinite(ns * unit):
        ns += 1
    while nu * unit < up - rounding_eps * unit:
        nu += 1
    while not np.isfinite(nu * unit):
        nu -= 1
    k = int(0.5 + nu - ns)
    if k < min_n:  # add divisions to reach min_n; a range ending at 0 keeps 0 as its bound (as R 4.6)
        k = min_n - k
        if lo_ == 0 and ns == 0 and up_ != 0:
            nu += k
        elif up_ == 0 and nu == 0 and lo_ != 0:
            ns -= k
        elif ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
        ndiv = min_n
    else:
        ndiv = k
    if ns * unit < lo:
        lo = ns * unit
    if nu * unit > up:
        up = nu * unit
    s = np.linspace(lo, up, ndiv + 1)  # seq.int(l, u, length.out = n + 1)
    if not eps_correct and ndiv:
        s[np.abs(s) < 1e-14 * (up / ndiv - lo / ndiv)] = 0.0
    return s


def r_hist(x, breaks="Sturges"):
    """
    R's hist(x, breaks)$breaks and $counts: breaks from pretty() on Sturges'
    (or Scott's, Freedman-Diaconis') number of classes, a number of classes, or
    the breakpoints themselves; right-closed classes with R's fuzz.

    Returns:
    tuple: (breaks, counts) as numpy arrays.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if isinstance(breaks, str):
        kind = breaks.lower()
        if kind == "sturges":
            breaks = int(np.ceil(np.log2(len(x)) + 1))
        elif kind == "scott":
            width = 3.5 * np.sqrt(np.var(x, ddof=1)) * len(x) ** (-1 / 3)
            breaks = max(1, int(np.ceil(np.ptp(x) / width))) if width > 0 else 1
        elif kind in ("fd", "freedman-diaconis"):
            rounded = np.array([float(f"{v:.5g}") for v in x])  # signif(x, 5)
            width = 2 * (np.quantile(rounded, 0.75) - np.quantile(rounded, 0.25))
            alpha = 1 / 4
            while width == 0 and (alpha := alpha / 2) >= 1 / 512:
                width = (np.quantile(rounded, 1 - alpha) - np.quantile(rounded, alpha)) / (1 - 2 * alpha)
            breaks = max(1, int(np.ceil(np.ptp(x) / (width * len(x) ** (-1 / 3))))) if width > 0 else 1
        else:
            raise ValueError("unknown 'breaks' algorithm")
    breaks = np.atleast_1d(np.asarray(breaks, dtype=float))
    if len(breaks) == 1:
        breaks = r_pretty([x.min(), x.max()], n=int(breaks[0]), min_n=1)
    else:
        breaks = np.sort(breaks)
    widths = np.diff(breaks)
    nb = len(breaks)
    diddle = 1e-7 * (np.median(widths) if nb > 5 else np.ptp(x) if nb <= 3 else widths[widths > 0].min())
    fuzzy = breaks + np.r_[-diddle, np.full(nb - 1, diddle)]  # right = TRUE, include.lowest = TRUE
    inside = (fuzzy[0] <= x) & (x <= fuzzy[-1])
    bins = np.clip(np.searchsorted(fuzzy, x[inside], side="left") - 1, 0, nb - 2)
    return breaks, np.bincount(bins, minlength=nb - 1)


def r_ppoints(n):
    """R's ppoints(n): (1:n - a) / (n + 1 - 2a), a = 3/8 for n <= 10, else 1/2."""
    a = 3 / 8 if n <= 10 else 0.5
    return (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)


def r_boxplot_stats(x, coef=1.5):
    """
    R's boxplot.stats(x, coef): Tukey's five numbers (fivenum: hinges, not
    quantiles), whiskers at the most extreme values within coef * IQR of the
    hinges, and the values beyond them.

    Returns:
    dict: stats (whisker, hinge, median, hinge, whisker), n, conf and out.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    ordered = np.sort(x)
    n = len(ordered)
    n4 = np.floor((n + 3) / 2) / 2
    d = np.array([1, n4, (n + 1) / 2, n + 1 - n4, n]) - 1
    five = 0.5 * (ordered[np.floor(d).astype(int)] + ordered[np.ceil(d).astype(int)])
    iqr = five[3] - five[1]
    out = (x < five[1] - coef * iqr) | (x > five[3] + coef * iqr)
    if out.any():
        five[[0, 4]] = x[~out].min(), x[~out].max()
    return {"stats": five, "n": n, "conf": five[2] + np.array([-1.58, 1.58]) * iqr / np.sqrt(n), "out": x[out]}


_MATCHED_CALL = contextvars.ContextVar("pwf_matched_call", default=None)


def r_records_call(function):
    """
    Decorator that keeps, while function runs, the arguments its caller gave (by name, in the
    order of the signature, defaults left out unless given): what R's match.call() keeps, which
    rwf writes on its "call" sheets. r_matched_call() returns them.

    Parameters:
    function (callable): The function whose calls are recorded.

    Returns:
    callable: function, recording its calls.

    Examples:
    >>> @r_records_call
    ... def f(x, type=3, file=None):
    ...     return r_matched_call()
    >>> f(1, type=3)
    {'x': 1, 'type': 3}
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        token = _MATCHED_CALL.set(dict(signature.bind(*args, **kwargs).arguments))
        try:
            return function(*args, **kwargs)
        finally:
            _MATCHED_CALL.reset(token)
    return wrapper


def r_matched_call():
    """
    The arguments given to the innermost running call of a function decorated with
    r_records_call(), by name; None outside such a call.

    Returns:
    dict or None: argument names and the values given.

    Examples:
    >>> r_matched_call() is None
    True
    """
    return _MATCHED_CALL.get()


# R's deparse() of a string (encodeString()): the escapes of backslashes, quotes and control
# characters
_R_DEPARSE_ESCAPES = str.maketrans({"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t",
                                    "\r": "\\r", "\a": "\\a", "\b": "\\b", "\f": "\\f",
                                    "\v": "\\v"})


def r_call_text(function, arguments, frame=None, as_given=False):
    """
    rwf's call text: R's deparse(match.call()) with quotes and spaces removed,
    built from the arguments that were given, (name, value) pairs in order.
    None and empty lists are left out, unless as_given is True: then the arguments are the ones
    the caller gave (r_matched_call()) and all are written, None as NULL, as match.call() keeps
    them. A data frame is written by the name it has in frame's
    callers ("df" when not found); lists are c(...), dicts list(...); texts with deparse()'s
    escapes (a backslash is written twice), single quotes kept.

    Parameters:
    function (str): The name of the R function.
    arguments (list): (name, value) pairs, in the order of R's formals.
    frame (frame, optional): The frame whose callers name the data frames.
    as_given (bool, optional): Write every argument, None as NULL. Defaults to False.

    Returns:
    str: the call text.

    Examples:
    >>> r_call_text("f", [("x", ["a", "b"]), ("type", None), ("file", "out")])
    'f(x=c(a,b),file=out)'
    >>> r_call_text("f", [("x", "a"), ("type", None)], as_given=True)
    'f(x=a,type=NULL)'
    >>> r_call_text("f", [("file", "C:/out/O'Brien")])
    "f(file=C:/out/O'Brien)"
    >>> r_call_text("f", [("file", chr(92).join(["C:", "out"]))]).count(chr(92))
    2
    """
    def name_of(value):
        caller = frame
        while caller is not None:
            found = [k for k, v in {**caller.f_globals, **caller.f_locals}.items()
                     if v is value and not k.startswith("_")]
            if found:
                return found[0]
            caller = caller.f_back
        return "df"

    def text(value):
        if isinstance(value, pd.DataFrame):
            return name_of(value)
        if isinstance(value, dict):
            return "list(" + ",".join(f"{k}={text(v)}" for k, v in value.items()) + ")"
        if isinstance(value, (list, tuple, np.ndarray, pd.Index, pd.Series)):
            values = list(value)
            return text(values[0]) if len(values) == 1 else "c(" + ",".join(text(v) for v in values) + ")"
        if isinstance(value, str):
            # deparse() escapes backslashes, quotes and control characters: a Windows path
            # "C:\out" is written C:\\out; its quotes then go, as rwf removes them
            return value.translate(_R_DEPARSE_ESCAPES)
        return r_label(value)

    def given(value):
        empty = isinstance(value, (list, tuple, dict)) and len(value) == 0
        return as_given or (value is not None and not empty)

    parts = [f"{name}={'NULL' if value is None else text(value)}"
             for name, value in arguments if given(value)]
    # rwf removes the spaces and the double quotes, not single quotes ("O'Brien")
    return f"{function}({','.join(parts)})".replace(" ", "").replace('"', "")


def r_deparse_call(function, arguments, cutoff=60, vectors=False):
    """
    Lines of R's deparse() of a call function(name = value, ...): after each argument's ", " and after
    each binary operator of a formula (" ~ ", " + ", ...), deparse ends the line once it is longer than
    width.cutoff (60) characters; continuation lines are indented by 4 spaces. With vectors=True the
    ", " between the elements of a value such as c("a", "b") is a place to end the line too, as R's.
    """
    lines, line = [], f"{function}("

    def check():
        nonlocal line
        if len(line) > cutoff:
            lines.append(line)
            line = "    "

    pattern = r"( [~+\-*/] |, )" if vectors else r"( [~+\-*/] )"
    for k, (name, value) in enumerate(arguments):
        line += f"{name} = "
        for piece in re.split(pattern, value):
            line += piece
            if re.fullmatch(pattern, piece):
                check()
        if k < len(arguments) - 1:
            line += ", "
            check()
    lines.append(line + ")")
    return lines


# ggplot2 gives text sizes in mm and line widths in its own unit (about 0.75 mm); plotnine takes text sizes in
# points and multiplies line sizes by sqrt(pi) points
GG_PT = 72.27 / 25.4  # ggplot2's .pt (points per mm)


def gg_text_size(size):
    """plotnine text size (points) for a ggplot2 text size (mm): size * .pt, the fontsize grid draws with."""
    return size * GG_PT


def gg_linewidth(linewidth):
    """
    plotnine line size for a ggplot2 linewidth: ggplot2 draws lwd = linewidth * .pt, R's lwd 1 is 1/96 inch,
    and plotnine draws size * sqrt(pi) points (1/72 inch).
    """
    return linewidth * GG_PT * 72 / 96 / np.sqrt(np.pi)


def gg_point_size(size=1.5, stroke=0.5, border=True):
    """
    plotnine point size for a ggplot2 point of the same size and stroke, so that both are as wide.

    ggplot2 draws a point of font size size * .pt + stroke * .stroke / 2 (points), a circle of 3/4 of that
    across, plus a border of stroke * .stroke / 2 lwd (1/96 inch) unless the shape has none (16, 17, 18). plotnine
    draws (size + 2 * stroke) * sqrt(pi) points across (the stroke counts twice: in the marker and as its border),
    so pass the same stroke to geom_point and this size. The default point is size 1.5, stroke 0.5.
    border=False is for the shapes without a border; plotnine always draws one when stroke > 0.
    plotnine's marker is never narrower than 2 * stroke * sqrt(pi) points, so a small size with a large stroke
    is clamped at 0 (the point is then wider than in ggplot2) instead of returning a negative size.

    Examples:
    >>> round(float(gg_point_size(1.5)), 3)
    1.606
    >>> gg_point_size(0.5, 2)  # a small size with a large stroke is narrower than plotnine can draw
    0.0
    """
    half_stroke = stroke * 96 / 25.4 / 2  # ggplot2's lwd (1/96 inch) and the stroke's share of the font size
    width = 0.75 * (size * GG_PT + half_stroke) + (0.75 * half_stroke if border else 0)
    return max(width / np.sqrt(np.pi) - 2 * stroke, 0.0)


def gg_point(base_size=11, size=None, border=True):
    """
    plotnine geom_point keywords (size and stroke) for ggplot2 4's point under theme_*(base_size):
    ggplot2 takes the default size (1.5 * base_size / 11) and the stroke (base_size / 22) from the
    theme, so both grow with base_size (ggplot_build: size 1.364 and stroke 0.4545 at base_size 10).
    An explicit size (geom_point(size = 5)) still takes its stroke from the theme. border as in
    gg_point_size. Lines likewise: ggplot2 4's default linewidth is gg_linewidth(base_size / 22).

    Examples:
    >>> {k: round(v, 3) for k, v in gg_point(10).items()}
    {'size': 1.46, 'stroke': 0.455}
    """
    stroke = base_size / 22
    size = 1.5 * base_size / 11 if size is None else size
    return {"size": float(gg_point_size(size, stroke, border)), "stroke": stroke}


def gg_theme_linewidth(linewidth):
    """
    plotnine theme line size (points) for a ggplot2 theme linewidth: theme sizes are points, not multiplied by
    sqrt(pi) as geom sizes are, so this is gg_linewidth() times sqrt(pi).
    """
    return linewidth * GG_PT * 72 / 96


def gg_theme_lines(base_size=11):
    """
    plotnine theme() with the line sizes of ggplot2's theme_gray()/theme_bw(): base_size / 22 (ggplot2's
    base_line_size and base_rect_size), half of it for the minor grid. The grid colour is ggplot2's grey92
    (#EBEBEB); plotnine's theme_bw draws it darker (229). plotnine fixes them at 1 (0.5 minor)
    whatever the base_size; add this after the theme_*(). The panel border gets half of it, because ggplot2
    clips the border at the panel and shows only its inner half (measured: 0.534 pt of 1.067 pt at base_size 11).
    The strip border is clipped the same way (measured: 1.067 pt of 2.134 pt at base_size 22).
    plotnine drops the blank axis_line_x, axis_line_y and legend_frame when line is set, which
    would draw axis lines that ggplot2's themes don't have, so they are blanked again.

    Examples:
    >>> t = gg_theme_lines(11)
    """
    from plotnine import element_blank, element_line, element_rect, theme
    width = gg_theme_linewidth(base_size / 22)
    return theme(line=element_line(size=width), rect=element_rect(size=width),
                 axis_ticks=element_line(size=width), axis_ticks_minor=element_line(size=width / 2),
                 panel_grid_major=element_line(size=width, color="#EBEBEB"),
                 panel_grid_minor=element_line(size=width / 2, color="#EBEBEB"),
                 panel_border=element_rect(size=width / 2),
                 strip_background=element_rect(size=width / 2),
                 axis_line_x=element_blank(), axis_line_y=element_blank(),
                 legend_frame=element_blank())


def gg_ggplot_with_margin(margin_pt=20):
    """
    An empty ggplot whose plot margin is margin_pt points on every side, as ggplot2's
    theme(plot.margin = margin(20, 20, 20, 20)). plotnine's margins are fractions of the figure, so the plot
    works them out from the figure width (theme figure_size) each time it is drawn or saved, and a size set
    later with theme(figure_size = ...) or save(width, height) is followed. Layers are added as usual.

    Examples:
    >>> p = gg_ggplot_with_margin(20)
    """
    from plotnine import element_text, ggplot, theme

    class MarginPlot(ggplot):
        def draw(self, *args, **kwargs):
            # all four margins are fractions of the figure WIDTH (measured: 0.1 on an 8 x 4 inch figure is
            # 0.8 inch at the top as well as at the left)
            width, height = self.theme.getp("figure_size")
            fraction = margin_pt / 72.27 / width
            self.theme = self.theme + theme(plot_margin_left=fraction, plot_margin_right=fraction,
                                            plot_margin_top=fraction, plot_margin_bottom=fraction)
            # plotnine converts a title's top and bottom margins in points to fractions of the
            # height and then multiplies them by width / height, so a 10 x 4 inch figure got 2.5
            # times ggplot2's margin(b = 8) under the title, a shorter panel and, with coord_fixed,
            # wider sides; scaled by height / width first, the title margins are ggplot2's
            if not hasattr(self, "_unscaled_margins"):  # kept: a second draw scales them only once
                names = ("plot_title", "plot_subtitle", "plot_caption")
                self._unscaled_margins = {name: self.theme.get_margin(name) for name in names}
            for name, m in self._unscaled_margins.items():
                if m is not None and m.unit != "fig":
                    scaled = {"t": m.t * height / width, "b": m.b * height / width, "l": m.l,
                              "r": m.r, "units": m.unit}
                    self.theme = self.theme + theme(**{name: element_text(margin=scaled)})
            return super().draw(*args, **kwargs)

    return MarginPlot()


def gg_unit_pt(value):
    """Inches of grid's unit(value, "pt") (1/72.27 inch), e.g. ggplot2's arrow(length = unit(6, "pt"))."""
    return value / 72.27


def r_layout_in_circle(n):
    """igraph's layout_in_circle(): vertex i at angle 2 * pi / n * i on the unit circle (cigraph layout_circle)."""
    phi = 2 * np.pi / n * np.arange(n)
    return np.column_stack([np.cos(phi), np.sin(phi)])


def r_layout_as_tree(n, edges, roots, flip_y=True):
    """
    igraph's layout_as_tree(graph, root = roots, mode = "out", flip.y) for a directed graph with vertices
    0, ..., n - 1 and edges (from, to): a port of the Reingold-Tilford layout in cigraph's
    layout/reingold_tilford.c (igraph 2.x). With several roots a virtual root above them is added (and removed
    from the result); vertices it cannot reach get an edge from it; children are taken in vertex order, each
    subtree is placed one unit from its left neighbor's contour and parents are centered on the mean of their
    children. Returns an (n, 2) array of x, y.
    """
    edges = [(int(a), int(b)) for a, b in edges]
    roots = [int(r) for r in roots]
    total = n
    if len(roots) == 1:
        real_root = roots[0]
    else:
        real_root = total
        total += 1
        edges = edges + [(real_root, r) for r in roots]

    def adjacency(edge_list):  # igraph_adjlist_init(mode = OUT, no loops, no multiple edges): sorted neighbors
        neighbours = [set() for _ in range(total)]
        for a, b in edge_list:
            if a != b:
                neighbours[a].add(b)
        return [sorted(s) for s in neighbours]

    adjacent = adjacency(edges)
    visited = [False] * total
    queue = collections.deque([real_root])
    while queue:
        node = queue.popleft()
        visited[node] = True
        queue.extend(v for v in adjacent[node] if not visited[v])
    unreachable = [(real_root, v) for v in range(total) if not visited[v]]
    if unreachable:
        adjacent = adjacency(edges + unreachable)

    parent, y = [-1] * total, [0.0] * total
    parent[real_root] = real_root
    queue = collections.deque([(real_root, 0)])
    while queue:  # step 1: levels (y) by breadth-first search, and each vertex's parent
        node, distance = queue.popleft()
        for v in adjacent[node]:
            if parent[v] >= 0:
                continue
            y[v] = distance + 1
            queue.append((v, distance + 1))
            parent[v] = node
    children = [[] for _ in range(total)]
    for v in range(total):
        if parent[v] >= 0 and parent[v] != v:
            children[parent[v]].append(v)

    minsep = 1.0
    offset = [0.0] * total
    left_contour, right_contour = [-1] * total, [-1] * total
    to_left_contour, to_right_contour = [0.0] * total, [0.0] * total
    left_extreme, right_extreme = list(range(total)), list(range(total))
    to_left_extreme, to_right_extreme = [0.0] * total, [0.0] * total

    def postorder(node):  # step 2: offsets of each subtree from its parent
        for child in children[node]:
            postorder(child)
        if not children[node]:
            return
        leftroot, average = -1, 0.0
        for j, i in enumerate(children[node]):
            if leftroot >= 0:
                lnode, rnode = leftroot, i
                rootsep = offset[leftroot] + minsep
                loffset = offset[leftroot]
                roffset = loffset + minsep
                right_contour[node], to_right_contour[node] = i, rootsep
                while lnode >= 0 and rnode >= 0:
                    if right_contour[lnode] >= 0:
                        loffset += to_right_contour[lnode]
                        lnode = right_contour[lnode]
                    else:
                        if left_contour[rnode] >= 0:
                            aux = left_extreme[node]
                            new_offset = (to_right_extreme[node] - to_left_extreme[node]) + minsep \
                                + to_left_contour[rnode]
                            left_contour[aux] = right_contour[aux] = left_contour[rnode]
                            to_left_contour[aux] = to_right_contour[aux] = new_offset
                            left_extreme[node], right_extreme[node] = left_extreme[i], right_extreme[i]
                            to_left_extreme[node] = to_left_extreme[i] + rootsep
                            to_right_extreme[node] = to_right_extreme[i] + rootsep
                        else:
                            right_extreme[node] = right_extreme[i]
                            to_right_extreme[node] = to_right_extreme[i] + rootsep
                        lnode = -1
                    if left_contour[rnode] >= 0:
                        roffset += to_left_contour[rnode]
                        rnode = left_contour[rnode]
                    else:
                        if lnode >= 0:
                            aux = right_extreme[i]
                            new_offset = loffset - rootsep - to_right_extreme[i]
                            left_contour[aux] = right_contour[aux] = lnode
                            to_left_contour[aux] = to_right_contour[aux] = new_offset
                        rnode = -1
                    if lnode >= 0 and rnode >= 0 and roffset - loffset < minsep:
                        rootsep += minsep - roffset + loffset
                        roffset = loffset + minsep
                        to_right_contour[node] = rootsep
                offset[i] = rootsep
                to_right_contour[node] = rootsep
                average = (average * j) / (j + 1) + rootsep / (j + 1)
                leftroot = i
            else:
                leftroot = i
                left_contour[node] = right_contour[node] = i
                to_left_contour[node] = to_right_contour[node] = 0.0
                left_extreme[node], right_extreme[node] = left_extreme[i], right_extreme[i]
                to_left_extreme[node], to_right_extreme[node] = to_left_extreme[i], to_right_extreme[i]
                average = offset[i]
        to_left_contour[node] -= average
        to_right_contour[node] -= average
        to_left_extreme[node] -= average
        to_right_extreme[node] -= average
        for child in children[node]:
            offset[child] -= average

    x = [0.0] * total

    def coordinates(node, position):  # step 3: x from the offsets
        x[node] = position
        for child in children[node]:
            coordinates(child, position + offset[child])

    postorder(real_root)
    coordinates(real_root, offset[real_root])
    layout = np.column_stack([x[:n], y[:n]]).astype(float)
    if flip_y and n > 0:
        layout[:, 1] = layout[:, 1].max() - layout[:, 1]
    return layout


def _r_curve_origin(x1, y1, x2, y2, origin):
    """grid's calcOrigin(): the center of the arc's rotation in the 'square' region."""
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    slope = (y2 - y1) / (x2 - x1)
    oslope = -1 / slope
    tmpox = xm if not np.isfinite(slope) else xm + origin * (x2 - x1) / 2
    if not np.isfinite(slope):
        tmpoy = ym + origin * (y2 - y1) / 2
    elif not np.isfinite(oslope):
        tmpoy = ym
    else:
        tmpoy = ym + origin * (y2 - y1) / 2
    sintheta = -1
    return xm - (tmpoy - ym) * sintheta, ym + (tmpox - xm) * sintheta


def r_curve_control_points(x1, y1, x2, y2, curvature, angle=90, ncp=5):
    """
    grid's calcControlPoints(x1, y1, x2, y2, curvature, angle, ncp) for one curve: the ncp control points
    curveGrob() (ggplot2's geom_curve) passes to its X-spline, rotated from the start point around an origin
    that depends on the curvature (positive: a right-hand curve).
    """
    x1, y1, x2, y2 = (np.float64(v) for v in (x1, y1, x2, y2))
    with np.errstate(divide="ignore", invalid="ignore"):
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        angle = angle / 180 * np.pi
        sina, cosa = np.sin(angle), np.cos(angle)
        cornerx = xm + (x1 - xm) * cosa - (y1 - ym) * sina
        cornery = ym + (y1 - ym) * cosa + (x1 - xm) * sina
        beta = -np.arctan((cornery - y1) / (cornerx - x1))
        sinb, cosb = np.sin(beta), np.cos(beta)
        newx2 = x1 + dx * cosb - dy * sinb
        newy2 = y1 + dy * cosb + dx * sinb
        scalex = (newy2 - y1) / (newx2 - x1)
        newx1 = x1 * scalex
        newx2 = newx2 * scalex
        ratio = 2 * np.sin(np.arctan(curvature)) ** 2
        origin = curvature - curvature / ratio
        direction = 1 if curvature > 0 else -1
        ox, oy = _r_curve_origin(newx1, y1, newx2, newy2, origin)
        maxtheta = np.pi + np.sign(origin * direction) * 2 * np.arctan(abs(origin))
        by = direction * maxtheta / (ncp + 1)
        steps = int((direction * maxtheta) / by + 1e-10)  # seq(0, dir * maxtheta, by), less its two ends
        theta = (np.arange(steps + 1) * by)[1:ncp + 1]
        costheta, sintheta = np.cos(theta), np.sin(theta)
        cpx = ox + (newx1 - ox) * costheta - (y1 - oy) * sintheta
        cpy = oy + (y1 - oy) * costheta + (newx1 - ox) * sintheta
        cpx = cpx / scalex
        sinnb, cosnb = np.sin(-beta), np.cos(-beta)
        return x1 + (cpx - x1) * cosnb - (cpy - y1) * sinnb, y1 + (cpy - y1) * cosnb + (cpx - x1) * sinnb


def _xspline_f(numerator, denominator):
    p = 2 * denominator * denominator
    u = numerator / denominator
    u2 = u * u
    return u * u2 * (10 - p + (2 * p - 15) * u + (6 - p) * u2)


def _xspline_g(u, q):
    return u * (q + u * (2 * q + u * (8 - 12 * q + u * (14 * q - 11 + u * (4 - 5 * q)))))


def _xspline_h(u, q):
    u2 = u * u
    return u * (q + u * (2 * q + u2 * (-2 * q - u * q)))


def _xspline_blend(k, t, s1, s2, negative_s2=False):
    """
    The four blending weights of X-spline segment k at t (R's xspline.c *_influence functions); a shape
    below 0 uses the negative influence, as R's (negative_s2 also for s2 = 0, as R's middle point).
    """
    if s1 < 0:
        a0, a2 = _xspline_h(-t, -s1), _xspline_g(t, -s1)
    else:
        tk = k + 1 + s1
        a0 = _xspline_f(t + k + 1 - tk, k - tk) if t + k + 1 < tk else 0.0
        tk = k + 1 - s1
        a2 = _xspline_f(t + k + 1 - tk, k + 2 - tk)
    if s2 < 0 or negative_s2:
        a1, a3 = _xspline_g(1 - t, -s2), _xspline_h(t - 1, -s2)
    else:
        tk = k + 2 + s2
        a1 = _xspline_f(t + k + 1 - tk, k + 1 - tk)
        tk = k + 2 - s2
        a3 = _xspline_f(t + k + 1 - tk, k + 3 - tk) if t + k + 1 > tk else 0.0
    return a0, a1, a2, a3


def _xspline_point(weights, px, py):
    total = weights[0] + weights[1] + weights[2] + weights[3]
    return (sum(w * p for w, p in zip(weights, px)) / total, sum(w * p for w, p in zip(weights, py)) / total)


def _xspline_step(k, px, py, s1, s2, precision, device_diagonal):
    """R's step_computing(): the t step for one segment, from its length and bend (in 1200 ppi units)."""
    if s1 == 0 and s2 == 0:
        return 1.0
    xstart, ystart = _xspline_point(_xspline_blend(k, 0.0, s1, s2), px, py) if s1 > 0 else (px[1], py[1])
    xend, yend = _xspline_point(_xspline_blend(k, 1.0, s1, s2), px, py) if s2 > 0 else (px[2], py[2])
    xmid, ymid = _xspline_point(_xspline_blend(k, 0.5, s1, s2, negative_s2=s2 <= 0), px, py)
    xv1, yv1, xv2, yv2 = xstart - xmid, ystart - ymid, xend - xmid, yend - ymid
    sides = np.sqrt((xv1 * xv1 + yv1 * yv1) * (xv2 * xv2 + yv2 * yv2))
    angle_cos = 0.0 if sides == 0 else (xv1 * xv2 + yv1 * yv2) / sides
    distance = min(np.sqrt((xend - xstart) ** 2 + (yend - ystart) ** 2), device_diagonal)
    steps = np.sqrt(distance) / 2 + int((1 + angle_cos) * 10)
    step = 1.0 if steps == 0 else precision / steps
    return 0.2 if step > 0.2 or step == 0 else step


def r_xspline(x, y, shape, inches_per_unit=1.0, device_diagonal=np.inf):
    """
    The points of grid's open X-spline with repeated end points (xsplineGrob(open = TRUE, repEnds = TRUE)):
    a port of compute_open_spline() in R's src/main/xspline.c (Blanc and Schlick's X-splines). R samples each
    segment in steps that depend on its size on the device (1200 points per inch); inches_per_unit converts
    x and y to inches for that, and device_diagonal (in 1200ths of an inch) caps the length R uses.
    Returns arrays of x and y in the units of x and y.
    """
    scale = 1200 * inches_per_unit
    xs, ys, ss = np.asarray(x, dtype=float) * scale, np.asarray(y, dtype=float) * scale, list(shape)
    n = len(xs)
    if n < 2:
        raise ValueError("there must be at least two control points")
    out_x, out_y = [], []

    def add(px_, py_):
        if out_x and out_x[-1] == px_ and out_y[-1] == py_:
            return
        out_x.append(px_)
        out_y.append(py_)

    def segment(k, px, py, s1, s2):
        step = _xspline_step(k, px, py, s1, s2, 1.0, device_diagonal)  # GEXspline uses LOW_PRECISION
        t = 0.0
        while t < 1:
            add(*_xspline_point(_xspline_blend(k, t, s1, s2), px, py))
            t += step

    def control(indices):
        return [xs[i % n] for i in indices], [ys[i % n] for i in indices], [ss[i % n] for i in indices]

    px, py, ps = control([0, 0, 1, 1 if n == 2 else 2])
    k = 0
    while True:
        segment(k, px, py, ps[1], ps[2])
        if k + 3 >= n:
            break
        px, py, ps = control([k, k + 1, k + 2, k + 3])
        k += 1
    px, py, ps = control([n - 2 if n == 2 else n - 3, n - 2, n - 1, n - 1])
    segment(k, px, py, ps[1], ps[2])
    add(px[3], py[3])
    return np.array(out_x) / scale, np.array(out_y) / scale


def r_curve(x1, y1, x2, y2, curvature=0.5, angle=90, ncp=5, shape=0.5, inches_per_unit=1.0):
    """
    The line ggplot2's geom_curve() draws between two points (grid's curveGrob() with square = FALSE and
    inflect = FALSE): an X-spline from the start through calcControlPoints()'s control points (shape 0.5)
    to the end. Computed in the units of the points, which must be equally scaled on both axes (as with
    coord_fixed()); returns arrays of x and y.
    """
    if x1 == x2 and y1 == y2:
        raise ValueError("end points must not be identical")
    if curvature == 0 or angle < 1 or angle > 179:
        return np.array([x1, x2], dtype=float), np.array([y1, y2], dtype=float)
    cpx, cpy = r_curve_control_points(x1, y1, x2, y2, curvature, angle, ncp)
    return r_xspline(np.concatenate([[x1], cpx, [x2]]), np.concatenate([[y1], cpy, [y2]]),
                     [0] + [shape] * ncp + [0], inches_per_unit=inches_per_unit)


def _sequential_sum(values):
    """A C loop's sum (s += v[i], in order): np.cumsum adds sequentially, np.sum pairwise."""
    return float(np.cumsum(values)[-1]) if len(values) else 0.0


def _lowess_fit(x, y, n, xs, nleft, nright, userw, rw):
    """R's lowest() (stats/src/lowess.c), 0-based: the locally weighted fit at xs, or None when all weights are 0."""
    span = x[n - 1] - x[0]
    h = max(xs - x[nleft], x[nright] - xs)
    h9, h1 = 0.999 * h, 0.001 * h
    r = np.abs(x[nleft:] - xs)
    stop = np.flatnonzero((r > h9) & (x[nleft:] > xs))  # pick up all ties on the right
    nrt = nleft + (stop[0] if len(stop) else n - nleft) - 1
    r = r[:nrt - nleft + 1]
    with np.errstate(divide="ignore", invalid="ignore"):  # h = 0 when the window holds ties only
        q = r / h
        cube = q * q * q
        w = np.where(r <= h9, np.where(r <= h1, 1.0, (1.0 - cube) * (1.0 - cube) * (1.0 - cube)), 0.0)
    if userw:
        w = np.where(r <= h9, w * rw[nleft:nrt + 1], 0.0)
    a = _sequential_sum(w)
    if a <= 0:
        return None
    w = w / a
    xw = x[nleft:nrt + 1]
    if h > 0:
        a = _sequential_sum(w * xw)
        b = xs - a
        d = xw - a
        c = _sequential_sum(w * (d * d))
        if np.sqrt(c) > 0.001 * span:
            b /= c
            w = w * (b * (xw - a) + 1.0)
    return _sequential_sum(w * y[nleft:nrt + 1])


def r_lowess(x, y, f=2 / 3, iter=3, delta=None):
    """
    R's lowess(x, y, f, iter, delta): a port of clowess() (R's stats/src/lowess.c), Cleveland's robust locally
    weighted regression. Points closer than delta (default 1% of the range of x) to the last fitted point are
    interpolated; ties share one fit. Returns (x sorted, fitted y), as lowess()'s list(x, y).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if delta is None:
        delta = 0.01 * (x.max() - x.min())
    order = np.argsort(x, kind="stable")  # R's order(): ties keep their order
    x, y = x[order], y[order]
    n = len(x)
    ys = np.empty(n)
    if n < 2:
        return x, y.copy()
    ns = max(2, min(n, int(f * n + 1e-7)))
    rw = np.ones(n)
    res = np.zeros(n)
    iteration = 1
    while iteration <= iter + 1:
        nleft, nright, last, i = 0, ns - 1, -1, 0
        while True:
            if nright < n - 1:
                d1 = x[i] - x[nleft]
                d2 = x[nright + 1] - x[i]
                if d1 > d2:
                    nleft += 1
                    nright += 1
                    continue
            fitted = _lowess_fit(x, y, n, x[i], nleft, nright, iteration > 1, rw)
            ys[i] = y[i] if fitted is None else fitted
            if last < i - 1:
                denom = x[i] - x[last]
                for j in range(last + 1, i):
                    alpha = (x[j] - x[last]) / denom
                    ys[j] = alpha * ys[i] + (1.0 - alpha) * ys[last]
            last = i
            cut = x[last] + delta
            i = last + 1
            while i < n:
                if x[i] > cut:
                    break
                if x[i] == x[last]:
                    ys[i] = ys[last]
                    last = i
                i += 1
            i = max(last + 1, i - 1)
            if last >= n - 1:
                break
        res = y - ys
        sc = _sequential_sum(np.abs(res)) / n
        if iteration > iter:
            break
        ordered = np.sort(np.abs(res))
        m1 = n // 2
        cmad = 3.0 * (ordered[m1] + ordered[n - m1 - 1]) if n % 2 == 0 else 6.0 * ordered[m1]
        if cmad < 1e-7 * sc:
            break
        c9, c1 = 0.999 * cmad, 0.001 * cmad
        r = np.abs(res)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = r / cmad
            square = 1.0 - q * q
            rw = np.where(r <= c1, 1.0, np.where(r <= c9, square * square, 0.0))
        iteration += 1
    return x, ys


def r_qqnorm(y):
    """R's qqnorm(y, plot.it = FALSE): (qnorm(ppoints(n))[order(order(y))], y), missing values kept as NaN."""
    from scipy import stats
    y = np.asarray(y, dtype=float)
    x = np.full(len(y), np.nan)
    present = ~np.isnan(y)
    values = y[present]
    ranks = np.empty(len(values), dtype=int)
    ranks[np.argsort(values, kind="stable")] = np.arange(len(values))
    x[present] = stats.norm.ppf(r_ppoints(len(values)))[ranks]
    return x, y


def r_quantile7(x, probs):
    """R's quantile(x, probs, type = 7, na.rm = TRUE), with R's own (1 - h) * x[lo] + h * x[hi]."""
    x = np.sort(np.asarray(x, dtype=float)[~np.isnan(np.asarray(x, dtype=float))])
    n = len(x)
    result = []
    for p in np.atleast_1d(probs):
        index = 1 + max(n - 1, 0) * p
        lo, hi = int(np.floor(index)), int(np.ceil(index))
        q = x[lo - 1]
        h = index - lo
        if index > lo and x[hi - 1] != q:
            q = (1 - h) * q + h * x[hi - 1]
        result.append(q)
    return np.array(result)


def _r_isort_with_index(x, index):
    """R's isort_with_index() (src/main/util.c): Shell sort of integer codes, carrying an index (not stable)."""
    n = len(x)
    h = 1
    while h <= n // 9:
        h = 3 * h + 1
    while h > 0:
        for i in range(h, n):
            v, iv = x[i], index[i]
            j = i
            while j >= h and x[j - h] > v:
                x[j], index[j] = x[j - h], index[j - h]
                j -= h
            x[j], index[j] = v, iv
        h //= 3


def r_merge_rows(x_keys, y_keys):
    """
    The rows R's merge(x, y, by.x, by.y) pairs for an inner join on one text key, in its result order
    (sort = TRUE): match codes of the common keys, R's do_merge() pairing after its Shell sort of the codes
    (so tied rows are not always in their original order), then sort.list() of the keys (stable, by the
    locale's collation). Returns 0-based (x rows, y rows).
    """
    x_keys, y_keys = list(x_keys), list(y_keys)
    in_y = set(y_keys)
    first = {}
    for position, key in enumerate((k for k in x_keys if k in in_y), start=1):  # bxy <- bx[comm > 0]
        first.setdefault(key, position)
    xinds, yinds = [first.get(k, 0) for k in x_keys], [first.get(k, 0) for k in y_keys]
    ix, iy = list(range(1, len(xinds) + 1)), list(range(1, len(yinds) + 1))
    _r_isort_with_index(xinds, ix)
    _r_isort_with_index(yinds, iy)
    nx, ny = len(xinds), len(yinds)
    i = next((p for p in range(nx) if xinds[p] > 0), nx)
    j = next((p for p in range(ny) if yinds[p] > 0), ny)
    xi, yi = [], []
    while i < nx:
        code = xinds[i]
        nnx = i
        while nnx < nx and xinds[nnx] == code:
            nnx += 1
        while j < ny and yinds[j] < code:
            j += 1
        nny = j
        while nny < ny and yinds[nny] == code:
            nny += 1
        for i0 in range(i, nnx):
            for j0 in range(j, nny):
                xi.append(ix[i0] - 1)
                yi.append(iy[j0] - 1)
        i, j = nnx, nny
    order = sorted(range(len(xi)), key=lambda k: _sort_key(x_keys[xi[k]]))
    return [xi[k] for k in order], [yi[k] for k in order]


# ggplot2's linetype "longdash": the dash pattern "73" (7 on, 3 off, in line widths; matplotlib
# scales by the width too)
GG_LONGDASH = (0, (7, 3))


def theme_bw(base_size=11, base_family=None):
    """
    plotnine's theme_bw with ggplot2's left-aligned plot title (plotnine centers titles by
    default), ggplot2's line widths and grid color (gg_theme_lines), and ggplot2's grey20
    (#333333) panel and strip borders and grey85 (#D9D9D9) strip, where plotnine has grey50 and
    grey80.
    """
    from plotnine import element_rect, element_text, theme, theme_bw as plotnine_theme_bw
    return (plotnine_theme_bw(base_size=base_size, base_family=base_family)
            + theme(plot_title=element_text(ha="left")) + gg_theme_lines(base_size)
            + theme(panel_border=element_rect(color="#333333"),
                    strip_background=element_rect(fill="#D9D9D9", color="#333333")))


# long double cells of one block of rows in _r_block_sum: the emulated long double (Windows) takes
# one vector step per row, so a step covers all the columns, and blocks of rows bound the memory;
# blocks that stay in the processor's cache are the fastest (10000 x 50: 4.7 s, with 10^6 cells 6 s)
_COV_CELLS = 65_536


def _r_seq_sum(values):
    """
    sum += values[k] in order down each column, in R's long double: values are long doubles made by
    _ldouble (doubles would be added in double on Windows); np.sum adds pairwise, R in order.
    """
    return _ld.seq_sum(values, axis=0)


def _r_block_sum(n, width, terms):
    """
    _r_seq_sum of an n x width long double matrix that terms(start, stop) makes a block of rows at
    a time (rows start:stop), so that one block is in memory at a time: the sums of a block start
    the next one, as R's sums go on down the rows.
    """
    rows = max(16, _COV_CELLS // max(1, width))
    total = _r_seq_sum(terms(0, min(n, rows)))
    for start in range(rows, n, rows):
        total = _r_seq_sum(_ld.concatenate([total[None], terms(start, min(n, start + rows))]))
    return total


def _r_cov_mean(values):
    """
    cov.c's MEAN of each column: the long double mean, refined by a second pass when finite, as a
    double.
    """
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    vl = _ld.array(values)
    mean = _r_seq_sum(vl) / n
    first = np.asarray(_ld.to_double(mean), dtype=float)
    refined = np.asarray(_ld.to_double(mean + _r_seq_sum(vl - mean) / n), dtype=float)
    return np.where(np.isfinite(first), refined, first)


def _r_clamp(value):
    """cov.c's CLAMP: a correlation kept within [-1, 1]."""
    return 1.0 if value >= 1 else (-1.0 if value <= -1 else value)


def _r_kendall_sum(a, b):
    """sum(sign(a[k] - a[l]) * sign(b[k] - b[l])) over all k and l, as an exact integer."""
    sa = np.sign(a[:, None] - a[None, :]).astype(np.int8)
    sb = np.sign(b[:, None] - b[None, :]).astype(np.int8)
    return float(np.sum(sa * sb, dtype=np.int64))


def _r_cov_sd(values, means, missing, n1):
    """
    cov.c's COV_SDEV, the standard deviations when y is given: sqrtl(sum of squares / (n - 1)),
    or for Kendall (means None) sqrtl of the number of unequal pairs; as doubles.
    """
    sd = np.full(values.shape[1], np.nan)
    keep = np.flatnonzero(~np.asarray(missing, dtype=bool))
    if keep.size == 0:
        return sd
    if means is None:
        total = _ld.array([_r_kendall_sum(values[:, k], values[:, k]) for k in keep])
    else:
        # (xx[k] - xxm) * (xx[k] - xxm): the mean is a double, the differences long double
        centered = _ld.array(values[:, keep]) - np.asarray(means, dtype=float)[keep]
        total = _r_seq_sum(centered * centered) / n1
    sd[keep] = _ld.to_double(_ld.sqrt(total))
    return sd


def _r_pairwise_cells(x, y, cor=True, i=None, j=None):
    """
    Cells of R's cov(use = "pairwise") / cor(use = "pairwise") (stats/src/cov.c, COV_PAIRWISE_BODY),
    column i[k] of x with column j[k] of y (column k of each when i and j are None): the rows where
    both are present, the means and sums in long double (_ldouble: R's 80-bit type on every
    platform), added in order as R does (np.sum adds pairwise), the sums of squares divided by
    n - 1, the correlation clamped to [-1, 1] and NA for a constant variable. All the pairs at
    once, a block of rows at a time (_r_block_sum); pairs of two columns without NA share their
    columns' sums (_r_pairwise_complete), the others have their own (_r_pairwise_missing). Returns
    covariances, correlations and whether R's "the standard deviation is zero" applies, one value
    per pair.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i = np.arange(x.shape[1]) if i is None else np.asarray(i)
    j = np.arange(y.shape[1]) if j is None else np.asarray(j)
    complete = ~np.isnan(x).any(axis=0)[i] & ~np.isnan(y).any(axis=0)[j]
    cov, value = np.full(len(i), np.nan), np.full(len(i), np.nan)
    zero = np.zeros(len(i), dtype=bool)
    for pairs, sums in ((complete, _r_pairwise_complete), (~complete, _r_pairwise_missing)):
        k = np.flatnonzero(pairs)
        if k.size:
            cov[k], value[k], zero[k] = _r_pairwise_finish(*sums(x, y, cor, i[k], j[k]), cor=cor)
    return cov, value, zero


def _r_pairwise_finish(cross, xsd, ysd, nobs, cor):
    """
    The cells of _r_pairwise_cells from its long double sums: the covariance cross / (n - 1) and the
    correlation (cross / (n - 1)) / (sqrtl(xsd / (n - 1)) * sqrtl(ysd / (n - 1))) clamped to
    [-1, 1], NA for fewer than two rows or a constant variable, as doubles; and where a variable
    is constant.
    """
    n1 = np.maximum(nobs - 1, 1).astype(float)
    few = nobs < 2
    cov = np.where(few, np.nan, _ld.to_double(cross / n1))
    if not cor:
        return cov, np.full(len(nobs), np.nan), np.zeros(len(nobs), dtype=bool)
    zero = ~few & ((xsd == 0) | (ysd == 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        value = _ld.to_double((cross / n1) / (_ld.sqrt(xsd / n1) * _ld.sqrt(ysd / n1)))
    # cov.c clamps in long double; rounding to double can't cross 1, so clamping after is the same
    value = np.where(few | zero, np.nan, np.clip(value, -1.0, 1.0))
    return cov, value, zero


def _r_pairwise_complete(x, y, cor, i, j):
    """
    The long double sums of _r_pairwise_cells for pairs of two columns without NA: a column's mean
    (the long double sum / n), its deviations and its sum of squares serve all its pairs, and only
    the cross products are a pair's own. Returns the sums of the cross products, the sums of
    squares of x and of y (None without cor) and the numbers of rows.
    """
    if x is y:
        columns, index = np.unique(np.concatenate([i, j]), return_inverse=True)
        z, ix, jy = x[:, columns], index[:len(i)], index[len(i):]
    else:
        columns_x, ix = np.unique(i, return_inverse=True)
        columns_y, jy = np.unique(j, return_inverse=True)
        z, jy = np.concatenate([x[:, columns_x], y[:, columns_y]], axis=1), jy + len(columns_x)
    n, m = z.shape

    def values(start, stop):
        """The columns' values in rows start:stop as long doubles."""
        return _ld.array(z[start:stop])

    mean = _r_block_sum(n, m, values) / max(n, 1)

    def products(start, stop):
        """(xx[k] - xmean) * (yy[k] - ymean) of each pair and, for cor, each column's squares."""
        d = _ld.array(z[start:stop]) - mean
        cross = d[:, ix] * d[:, jy]
        return _ld.concatenate([cross, d * d], axis=1) if cor else cross

    sums = _r_block_sum(n, len(ix) + (m if cor else 0), products)
    nobs = np.full(len(ix), n)
    if not cor:
        return sums, None, None, nobs
    squares = sums[len(ix):]
    return sums[:len(ix)], squares[ix], squares[jy], nobs


def _r_pairwise_missing(x, y, cor, i, j):
    """
    The long double sums of _r_pairwise_cells for pairs with an NA: each pair's means over the rows
    where both values are present, then its sums of cross products and, for cor, of squares (None
    without cor). Returns them and the numbers of rows.
    """
    n, p = x.shape[0], len(i)

    def present(start, stop):
        """The pairs in rows start:stop, 0 where either value is missing, and where both are."""
        a, b = x[start:stop][:, i], y[start:stop][:, j]
        both = ~np.isnan(a) & ~np.isnan(b)
        return np.where(both, a, 0.0), np.where(both, b, 0.0), both

    rows = max(16, 16 * _COV_CELLS // max(1, p))  # counting needs no long doubles
    nobs = np.zeros(p, dtype=int)
    for start in range(0, n, rows):
        nobs += present(start, start + rows)[2].sum(axis=0)
    divisor = np.maximum(nobs, 1).astype(float)

    def values(start, stop):
        """The values of x and of y, side by side, as long doubles."""
        return _ld.array(np.concatenate(present(start, stop)[:2], axis=1))

    means = _r_block_sum(n, 2 * p, values) / np.concatenate([divisor, divisor])

    def deviations(start, stop):
        """xx[k] - xmean and yy[k] - ymean in long double, 0 where either value is missing."""
        a, b, both = present(start, stop)
        return (_ld.where(both, _ld.array(a) - means[:p], 0.0),
                _ld.where(both, _ld.array(b) - means[p:], 0.0))

    def products(start, stop):
        """The cross products and, for cor, the squares of x and of y, side by side."""
        xm, ym = deviations(start, stop)
        return _ld.concatenate([xm * ym, xm * xm, ym * ym], axis=1) if cor else xm * ym

    if not cor:
        return _r_block_sum(n, p, products), None, None, nobs
    sums = _r_block_sum(n, 3 * p, products)
    return sums[:p], sums[p:2 * p], sums[2 * p:], nobs


def r_mean(x):
    """
    R's mean() of doubles (summary.c): the long double sum (_ldouble, added in order), divided by n,
    then refined by the mean of the deviations when finite. Missing values give NaN, as in R
    without na.rm.

    Parameters:
    x (array-like): The values.

    Returns:
    float: the mean (NaN for no values).

    Examples:
    >>> r_mean([0.1, 0.2, 0.3]) == 0.2
    True
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return np.nan
    xl = _ld.array(x)
    total = _ld.seq_sum(xl) / x.size
    if np.isfinite(_ld.to_double(total)):
        total = total + _ld.seq_sum(xl - total) / x.size
    return float(_ld.to_double(total))


def r_sum(x):
    """
    R's sum() of doubles (summary.c's rsum): a long double sum (_ldouble) in order, rounded once to
    double. Missing values give NaN, as in R without na.rm.

    Parameters:
    x (array-like): The values, in R's order (for a matrix, column-major: x.ravel(order="F")).

    Returns:
    numpy.float64: the sum (0 for no values); numpy's float, so that x / 0 is Inf as in R.

    Examples:
    >>> float(r_sum([0.1, 0.2, 0.3])), 0.1 + 0.2 + 0.3
    (0.6, 0.6000000000000001)
    """
    x = np.asarray(x, dtype=float).ravel()
    return np.float64(_ld.to_double(_ld.seq_sum(_ld.array(x))))


def r_var(x):
    """
    R's var() of one vector (cov.c, as r_cov): NaN for fewer than 2 values, as R's NA.

    Parameters:
    x (array-like): The values.

    Returns:
    float: the variance with divisor n - 1.

    Examples:
    >>> r_var([1.0, 2.0, 4.0])
    2.3333333333333335
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 2:
        return np.nan
    return float(r_cov(x.reshape(-1, 1))[0, 0])


def r_cov(x, y=None, use="everything", cor=False, kendall=False):
    """
    R's cov(x, y, use) and cor(x, y, use) with method "pearson" (cor = True), or the C part of
    method "kendall" (kendall = True), ported from R 4.6.2's src/library/stats/src/cov.c to the
    last bit. use is "everything" (a column with an NA gives NA), "complete" (complete.obs: the
    rows complete in x and y) or "pairwise" (pairwise.complete.obs, Pearson only).

    In order:
    - "pairwise": for each pair, the means over the rows where both are present, then
      sum((x - mx) * (y - my)) / (n - 1), all in long double; cor divides by
      sqrtl(sxx / (n - 1)) * sqrtl(syy / (n - 1)) in long double.
    - "complete" and "everything": each mean is the long double sum / n plus a second pass,
      sum(x - mean) / n, and is stored as a double; the products (x - mean) * (y - mean) are
      added in long double and divided by n - 1. cor without y divides by
      sqrt(var x) * sqrt(var y) in double; with y, by sqrtl(sum of squares / (n - 1)) of each.
      cov.c writes (LDOUBLE)(xx[k] - xxm) * (yy[k] - yym), but gcc (-fexcess-precision=fast,
      its default) takes the differences in long double too, and R's results show it: the
      differences here are long double, as R built with gcc on x86-64 computes them.
    - kendall: the sums of sign(x[k] - x[l]) * sign(y[k] - y[l]) over all k and l (integers,
      exact), cor divided as above.
    Correlations are clamped to [-1, 1] and NA for a constant column. Sums run in R's order, not
    numpy's pairwise order.

    Long double is R's LDOUBLE, the 80-bit x87 type, which R for Windows (built with gcc) keeps
    too. _ldouble computes in it on every platform: numpy's longdouble where it is that type
    (x86-64 Linux), else an emulation, so the results equal R's on Windows as well. The emulation
    takes one vector step per row, so a large matrix takes seconds there: 10000 rows and 50
    columns about five. The last bit matters where a later step depends on it, such as the signs
    of eigenvectors in MASS::mvrnorm.

    Parameters:
    x (array-like): Numeric matrix (rows are observations).
    y (array-like, optional): Second matrix with the same rows. Defaults to None (x with itself).
    use (str, optional): "everything" (default), "complete" or "pairwise".
    cor (bool, optional): Correlations instead of covariances. Defaults to False.
    kendall (bool, optional): Kendall's sums of signs instead of Pearson's products. Defaults to
        False.

    Returns:
    numpy.ndarray: ncol(x) x ncol(y) matrix, NaN where R gives NA.

    Examples:
    >>> r_cov(np.array([[1.0, 2.0], [2.0, 5.0], [4.0, np.nan]]), use="pairwise")
    """
    x = np.atleast_2d(np.asarray(x, dtype=float).T).T
    other = x if y is None else np.atleast_2d(np.asarray(y, dtype=float).T).T
    p, q = x.shape[1], other.shape[1]
    out = np.full((p, q), np.nan)
    # the cells cov.c computes: j <= i without y (mirrored at the end), else all of them
    rows, cols = np.tril_indices(p) if y is None else np.indices((p, q)).reshape(2, -1)
    if use == "pairwise":
        if kendall:
            raise ValueError("r_cov: kendall with use = 'pairwise' is not ported")
        cov, value, _ = _r_pairwise_cells(x, other, cor, rows, cols)
        out[rows, cols] = value if cor else cov
        if y is None:
            out[cols, rows] = out[rows, cols]
        return out
    if use == "complete":
        complete = ~(np.isnan(x).any(axis=1) | np.isnan(other).any(axis=1))
        x, other = x[complete], other[complete]
        missing_x, missing_y = np.zeros(p, dtype=bool), np.zeros(q, dtype=bool)
    else:
        missing_x, missing_y = np.isnan(x).any(axis=0), np.isnan(other).any(axis=0)
    n = x.shape[0]
    if n <= 1:
        return out
    n1 = n - 1
    present = ~(missing_x[rows] | missing_y[cols])
    rows, cols = rows[present], cols[present]
    if kendall:
        for i, j in zip(rows, cols):
            out[i, j] = _r_kendall_sum(x[:, i], other[:, j])
    else:
        # a column with an NA gets no result: 0 in its place keeps the sums of the others fast
        x = np.where(missing_x, 0.0, x)
        mean_x = np.full(p, np.nan)
        mean_x[~missing_x] = _r_cov_mean(x[:, ~missing_x])
        dx = _ld.array(x) - np.where(missing_x, 0.0, mean_x)
        if y is None:
            mean_y, dy = mean_x, dx
        else:
            other = np.where(missing_y, 0.0, other)
            mean_y = np.full(q, np.nan)
            mean_y[~missing_y] = _r_cov_mean(other[:, ~missing_y])
            dy = _ld.array(other) - np.where(missing_y, 0.0, mean_y)

        def products(start, stop):
            """(xx[k] - xxm) * (yy[k] - yym): the means are doubles, the differences long double."""
            return dx[start:stop][:, rows] * dy[start:stop][:, cols]

        out[rows, cols] = _ld.to_double(_r_block_sum(n, len(rows), products) / n1)
    if y is None:
        out[cols, rows] = out[rows, cols]
    if not cor:
        return out
    if y is None:
        sd_x = sd_y = np.sqrt(np.diag(out))  # xm[i] = sqrt(ANS(i,i)), in double
    else:
        sd_x = _r_cov_sd(x, None if kendall else mean_x, missing_x, n1)
        sd_y = _r_cov_sd(other, None if kendall else mean_y, missing_y, n1)
    for i in range(p):
        for j in range(q):
            if missing_x[i] or missing_y[j] or (y is None and i == j):
                continue
            if sd_x[i] == 0 or sd_y[j] == 0:
                out[i, j] = np.nan
            else:
                out[i, j] = _r_clamp(out[i, j] / (sd_x[i] * sd_y[j]))  # in double
    if y is None:
        np.fill_diagonal(out, 1.0)  # ANS(i,i) = 1.0, also for a column with an NA
    return out


def _blas_chol(x):
    """
    The upper Cholesky factor of x by numpy's LAPACK (OpenBLAS), or None where rounding decides whether
    x has one: numpy stops, or a pivot is at most 1e-10 times its variable's variance.
    """
    try:
        factor = np.linalg.cholesky(x.T).T  # numpy reads the lower triangle, R the upper one
    except np.linalg.LinAlgError:
        return None
    return factor if np.all(np.diag(factor) ** 2 > 1e-10 * np.diag(x)) else None


def _dpotrf2(rows, start, stop):
    """
    LAPACK's dpotrf2 (the recursive Cholesky factorization, uplo = "U") of the variables start:stop of a
    matrix given as a list of rows, whose upper triangle becomes the factor. The sums run in the order of
    the reference BLAS, without fused multiply-adds. False when a pivot is not positive.
    """
    size = stop - start
    if size == 1:
        if not rows[start][start] > 0:  # also NaN
            return False
        rows[start][start] = math.sqrt(rows[start][start])
        return True
    middle = start + size // 2
    if not _dpotrf2(rows, start, middle):
        return False
    for j in range(middle, stop):  # dtrsm: the upper right block A12 = inv(A11') A12
        for i in range(start, middle):
            total = rows[i][j]
            for k in range(start, i):
                total -= rows[k][i] * rows[k][j]
            rows[i][j] = total / rows[i][i]
    for j in range(middle, stop):  # dsyrk: the lower right block A22 = A22 - A12' A12
        for i in range(middle, j + 1):
            total = 0.0
            for k in range(start, middle):
                total += rows[k][i] * rows[k][j]
            rows[i][j] -= total
    return _dpotrf2(rows, middle, stop)


def r_chol(x):
    """
    R's chol() of a symmetric matrix: the upper triangular U with U'U = x (of x only the upper triangle
    counts), or None where R stops ("the leading minor of order k is not positive").

    Whether a numerically singular matrix has a factor follows from the last bits of the sums, which
    numpy's OpenBLAS adds in another order on another processor. Where rounding decides, the factor comes
    from a port of LAPACK's dpotrf2, which R's chol() uses up to 64 variables: the decision and the factor
    are then R's (reference BLAS) to the last bit. With more variables LAPACK works in blocks, so the last
    bits can differ. Any other factor is numpy's.

    Parameters:
    x (numpy.ndarray): A symmetric matrix.

    Returns:
    numpy.ndarray or None: the upper triangular factor.

    Examples:
    >>> r_chol(np.array([[4.0, 2.0], [2.0, 5.0]])).tolist()
    [[2.0, 1.0], [0.0, 2.0]]
    >>> r_chol(np.array([[1.0, 2.0], [2.0, 4.0]])) is None
    True
    """
    x = np.asarray(x, dtype=float)
    factor = _blas_chol(x)
    if factor is not None:
        return factor
    rows = np.triu(x).tolist()
    return np.array(rows) if _dpotrf2(rows, 0, len(rows)) else None
