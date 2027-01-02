# The pwf help site

A pkgdown-like website for pwf, built with [quartodoc](https://machow.github.io/quartodoc/) and
[Quarto](https://quarto.org). It has the home page (`README.md`), a reference index grouped like rwf's
and one page per function: signature, description, arguments, return value and examples, with each
example run when the site is built and its real output (text, tables, plots) shown under the code,
and the articles: rwf's articles with pwf's code (see Articles below). The build writes the site to
`docs/` at the repository root, which GitHub Pages serves.

## Build it

```bash
pip install -e ".[docs,r]"    # quartodoc, jupyter, rpy2, ... (Quarto itself is installed from quarto.org)
make site                     # runs: python site/build.py
```

The `r` extra is rpy2. The examples of `fit_irt`, `plot_irt_onefactor` and `report_irt` use it to run R, so
they also need [R](https://cran.r-project.org/) with the mirt and psych packages:
`install.packages(c("mirt", "psych"))`. Without them, those three pages show an error.

`make site` uses the Python of the environment it is run from, and so do the examples. Options of
`python site/build.py`:

| option | what it does |
| --- | --- |
| `--fresh` | forgets the freeze cache, so every example runs again |
| `--jobs N` | pages whose examples run at the same time (default: 8 or the number of CPUs) |
| `--no-render` | only writes the reference pages (`site/reference/*.qmd`), without running anything |

The build ends by printing the examples that failed (page and error). A failing example never stops
the build: its page shows the error where the output would be.

## How it works

1. **`build.py`** finds the public functions of pwf (functions defined in a module that does not start with
   `_`) and groups them with `sections.yml`. `sections.yml` is rwf's reference index (`_pkgdown.yml`): a pwf
   function sits under the section of its rwf namesake. A public function that no section lists goes
   under "pwf only" by itself, so a new function appears on the site without editing anything. The
   private modules stay out, except what `sections.yml` lists by hand under "Engines" (`cfa`, `sem`,
   `simulate_data`, `set_seed`, `get_rng`). A name that two modules define gets one page; `prefer:`
   in `sections.yml` says which module's.
2. **quartodoc** writes one `reference/<function>.qmd` per function from the docstrings.
   `pwf_docstrings.py` first indents pwf's `Parameters:` / `Returns:` / `Examples:` sections, which are
   written at the left margin, so that quartodoc's Google parser reads them; `src/` is not touched.
   A note paragraph after the parameters or the errors (after a blank line, not an entry), or a
   header griffe does not know such as `References:`, ends the section, and a parameter written
   with its type only (`df (pandas.DataFrame)`) gets the colon griffe needs.
3. **`pwf_renderer.py`** is the renderer. It turns each group of `>>>` lines of an Examples section
   into an executable Quarto cell, without the doctest expected-output lines (the real output is shown
   instead). So the examples are never copied by hand: change a docstring and rebuild.
   Every page also gets a hidden first cell that runs **`_prelude.py`**:
   - the example moves into a temporary folder, so a report that writes `.xlsx`, `.pdf` or `.log`
     files writes there and not into the repository; a hidden last cell of the page removes it;
   - every expression of an example shows its value (IPython's `ast_node_interactivity = "all"`),
     as in a doctest and in rwf's examples, not only the last one of a cell;
   - numpy, pandas and matplotlib are imported, rwf's datasets exist as `df_insurance`, ... and every public
     pwf function is in scope, as the examples (written like rwf's `@examples`) assume;
   - a plotnine plot that the example creates but does not print is drawn;
   - a warning shows its type and text, without the file it comes from, which would put a folder of the
     computer that builds the site on the page.
4. **Dataset pages**: `build.py` also writes one page per dataset, as rwf's site has (`reference/df_insurance.qmd`,
   ...), from `DATASET_DOCS` in `src/pwf/datasets.py` (rwf's help pages of its datasets) through
   `describe_dataset()`, with an example that loads the data, and lists them under "Datasets" in the
   reference index and the sidebar.
5. **`README.md`** is copied to `site/index.md` as the home page (links to repository files point to GitHub).
6. **`quarto render`** runs the examples and writes `docs/`. `build.py` first renders the pages in
   parallel (`--jobs`), because every page starts its own Python kernel and a serial render takes
   hours; the final project render then only assembles the site.
7. Quarto's **freeze** (`execute: freeze: auto`) keeps each page's results in `site/_freeze/`: a rebuild
   runs only the pages whose `.qmd` changed. The renderer puts a hash of the function's source into
   each page, so a change to the function's code (not only to its docstring) re-runs its page. A change
   in a function that the example merely calls does not: use `--fresh` after such changes.

## Articles

`site/articles/<NAME>.qmd` is the Python version of rwf's `rwf/vignettes/articles/<NAME>.rmd`: the same
text, data and steps, with pwf's functions in place of rwf's, so the numbers on the page are rwf's
(R is right where they differ). The Articles menu of the navbar (`_quarto.yml`) and `articles/index.qmd`,
a listing of their titles and descriptions, link them: a new article needs a line in that menu.

- `articles/_metadata.yml` holds the options of every article, as rwf's articles set them: warnings
  hidden, plots 7 x 6 inches. Quarto ignores a cell's own `fig-width` and `fig-height` with Jupyter: where
  an rwf chunk sets `fig.width` or `fig.height`, a hidden cell `figure_size(8, 3)` before the cell sizes
  its plots (matplotlib and plotnine), and the next cell is back to 7 x 6. A chunk's `fig.alt` becomes
  the cell's `#| fig-alt:`.
- An article starts with the hidden cell `%run _setup.py` (a temporary working folder, every expression
  of a cell shown, wide pandas tables) and ends with the hidden cell `remove_work_folder()`.
- Its first visible code imports what it uses (`from pwf.glm_hlr import report_hlr`), so a reader can
  copy the code and run it. rwf's datasets come from `pwf.datasets.load_dataset()`, R's from
  statsmodels' `get_rdataset()` (the Rdatasets collection: it needs the internet when the article runs).
  Where Rdatasets does not hold R's data as R has it (`get_rdataset("CO2")` gives the Mauna Loa series,
  not R's CO2; lavaan's HolzingerSwineford1939 is missing), `articles/data/<name>.csv` holds it as R
  wrote it (`write.csv(..., row.names = FALSE)`), and the article reads it by name
  (`pd.read_csv("CO2.csv")`): `_setup.py` copies `data/` into the working folder.
- `build.py` runs the articles with the reference pages; their results go into the same freeze cache
  (`_freeze/articles/`), and a cell that fails is listed at the end of the build.
- One article alone: `QUARTO_PYTHON=$(which python) quarto render site/articles/GLM_HLR.qmd` (writes
  `docs/articles/GLM_HLR.html`; the links to the other pages are checked only by a full build).

## What is committed

| path | committed | why |
| --- | --- | --- |
| `docs/` | yes | the built site, which GitHub Pages serves (set Pages to "Deploy from a branch", folder `/docs`) |
| `site/_quarto.yml`, `build.py`, `pwf_renderer.py`, `pwf_docstrings.py`, `_prelude.py`, `sections.yml`, `styles.css`, `README.md` | yes | the sources of the site |
| `site/articles/` | yes | the articles (`.qmd`), their options and their set-up cell |
| `site/reference/`, `site/index.md`, `site/_sidebar.yml`, `site/objects.json` | no | generated from the docstrings and README.md at every build |
| `site/_freeze/`, `site/.quarto/` | no | Quarto's caches, large and rebuilt on demand |

## Failing examples and missing examples

A docstring problem is not fixed here: the build lists it (function and error) and `src/` stays as it is.
A function without `>>>` lines has a page without an Examples section.
