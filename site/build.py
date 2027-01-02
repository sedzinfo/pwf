"""Build the pwf help site: python site/build.py [--fresh] [--no-render] [--filter PATTERN]

1. finds the public functions of pwf and groups them by sections.yml,
2. writes one reference page per function with quartodoc (pwf_renderer.py makes the examples run),
   and one per dataset from pwf.datasets.DATASET_DOCS,
3. copies README.md to the home page,
4. renders the site with Quarto into docs/, with the articles of site/articles, and
5. lists the examples and articles that failed.
See README.md in this folder.
"""
import argparse
import importlib
import inspect
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
DOCS = ROOT / "docs"
sys.path.insert(0, str(SITE))


def public_functions():
    """(module, name, has_examples) of every public function in a public module of pwf."""
    import pwf

    found = []
    for info in pkgutil.iter_modules(pwf.__path__):
        if info.name.startswith("_") or info.name in ("helper", "download_nltk_data"):
            continue
        try:
            module = importlib.import_module("pwf." + info.name)
        except Exception as error:
            print(f"warning: pwf.{info.name} cannot be imported ({error}); left out of the site")
            continue
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if obj.__module__ == module.__name__ and not name.startswith("_"):
                found.append((info.name, name, ">>>" in (inspect.getdoc(obj) or "")))
    return found


def page(path):
    """One page per function, named after the function (reference/report_correlation.html, as in pkgdown)."""
    return {"kind": "page", "path": path.split(".")[-1], "contents": [{"name": path}]}


def make_sections():
    """The quartodoc sections: sections.yml, plus 'pwf only' for what no section lists."""
    config = yaml.safe_load((SITE / "sections.yml").read_text())
    functions = public_functions()
    prefer = config.get("prefer", {})
    modules = {}
    for module, name, _ in functions:
        modules.setdefault(name, []).append(module)
    sections, listed, missing = [], set(), []
    for section in config["sections"]:
        contents = []
        for obj in section.get("objects", []):
            contents.append(page(obj))
            listed.add(obj.split(".")[-1])
        for name in section.get("functions", []):
            owners = modules.get(name)
            if not owners:
                missing.append(name)
                continue
            module = prefer.get(name) if prefer.get(name) in owners else owners[0]
            contents.append(page(f"{module}.{name}"))
            listed.add(name)
        sections.append({"title": section["title"], "desc": "", "contents": contents})
    own = [page(f"{prefer[n] if prefer.get(n) in m else m[0]}.{n}") for n, m in sorted(modules.items()) if n not in listed]
    sections.append({"title": "pwf only", "desc": "Functions that pwf has and rwf does not.", "contents": own})
    if missing:
        print("warning: in sections.yml but not in pwf:", ", ".join(missing))
    return sections, functions


def write_reference():
    import quartodoc

    import pwf_renderer  # noqa: F401  (registers the 'pwf' renderer style)

    sections, functions = make_sections()
    cfg = yaml.safe_load((SITE / "_quarto.yml").read_text())
    cfg["quartodoc"]["sections"] = sections
    old = SITE / "reference"
    if old.exists():
        for f in old.glob("*.qmd"):
            f.unlink()  # generated pages only; a function that was removed or renamed loses its page
    os.chdir(SITE)
    quartodoc.Builder.from_quarto_config(cfg).build()
    n_pages = len(list((SITE / "reference").glob("*.qmd"))) - 1
    return n_pages


def dataset_pages():
    """(page, key, title) of each dataset; rwf's datasets are df_insurance, ... as in rwf's site."""
    from pwf.datasets import DATASET_DOCS, DATASETS

    return [(f"df_{key}" if key in DATASETS else key, key, doc["title"])
            for key, doc in DATASET_DOCS.items()]


def find_section(node, title):
    """The {section: title, contents: [...]} entry of quartodoc's sidebar, searched at any depth."""
    if isinstance(node, dict):
        if node.get("section") == title and isinstance(node.get("contents"), list):
            return node
        node = list(node.values())
    for item in node if isinstance(node, list) else []:
        found = find_section(item, title)
        if found is not None:
            return found
    return None


def list_in_index(pages):
    """The dataset pages as rows after the last row of the Datasets table of reference/index.qmd."""
    index = SITE / "reference" / "index.qmd"
    lines = index.read_text(encoding="utf-8").splitlines() if index.exists() else []
    start = next((i for i, line in enumerate(lines) if line.strip() == "## Datasets"), None)
    if start is None:
        print("warning: reference/index.qmd has no Datasets section to list the dataset pages")
        return
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end].lstrip().startswith("|")):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    rows = [f"| [{name}]({name}.qmd) | {title} |" for name, _, title in pages]
    index.write_text("\n".join(lines[:end] + rows + lines[end:]) + "\n", encoding="utf-8")


def list_in_sidebar(pages):
    """The dataset pages after the functions of the Datasets section of _sidebar.yml."""
    sidebar = SITE / "_sidebar.yml"
    config = yaml.safe_load(sidebar.read_text(encoding="utf-8")) if sidebar.exists() else None
    section = find_section(config, "Datasets")
    if section is None:
        print("warning: _sidebar.yml has no Datasets section to list the dataset pages")
        return
    first = next((item for item in section["contents"] if isinstance(item, str)), "")
    prefix = first.rsplit("/", 1)[0] + "/" if "/" in first else ""
    section["contents"] += [f"{prefix}{name}.qmd" for name, _, _ in pages]
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    sidebar.write_text(text, encoding="utf-8")


def write_dataset_pages():
    """
    One page per dataset, as rwf's site has: its help page (describe_dataset) and an example that
    loads it, listed under Datasets in the reference index and the sidebar that quartodoc wrote.
    """
    from pwf.datasets import describe_dataset

    pages = dataset_pages()
    for name, key, title in pages:
        body = describe_dataset(key).split("\n", 1)[1]  # the title goes into the front matter
        front = yaml.safe_dump({"title": title}, allow_unicode=True)
        example = (f"```{{python}}\nfrom pwf.datasets import load_dataset\n\n"
                   f'{name} = load_dataset("{key}")\n{name}.head()\n```\n')
        text = f"---\n{front}---\n{body}\n## Examples\n\n{example}"
        (SITE / "reference" / f"{name}.qmd").write_text(text, encoding="utf-8")
    list_in_index(pages)
    list_in_sidebar(pages)
    return len(pages)


def write_home():
    """README.md is the home page; its links to files of the repository point to GitHub."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    def link(match):
        target = match.group(2)
        if re.match(r"^(https?:|#|mailto:)", target):
            return match.group(0)
        return f"[{match.group(1)}](https://github.com/sedzinfo/pwf/blob/main/{target})"

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
    text = text.replace("\n## Documentation\n", "\n## Documentation\n\n"
                        "This site is the help pages, one page per function with its examples run when the site is built, "
                        "and the articles (the Articles menu).\n", 1)
    (SITE / "index.md").write_text(text, encoding="utf-8")


def is_frozen(page):
    """
    True when Quarto's freeze cache holds the results of this exact page: it keys them by the md5 of the .qmd
    with LF line ends, also on Windows, where quartodoc writes the page with CRLF.
    """
    import hashlib
    import json

    stored = SITE / "_freeze" / page.parent.name / page.stem / "execute-results" / "html.json"
    text = page.read_bytes().replace(b"\r\n", b"\n")
    try:
        return json.loads(stored.read_text(encoding="utf-8"))["hash"] == hashlib.md5(text).hexdigest()
    except (OSError, KeyError, ValueError):
        return False


def run_pages(jobs):
    """Run the examples of the pages and the code of the articles that changed, several pages at a time.

    quarto render of the whole project runs the pages one after the other, and every page starts its
    own Python kernel, which takes seconds. So the pages are rendered here in parallel first; their
    results go into the freeze cache (_freeze/), and the final project render only has to assemble
    the site (sidebar, search, index) from it.
    """
    from concurrent.futures import ThreadPoolExecutor

    pages = sorted((SITE / "reference").glob("*.qmd")) + sorted((SITE / "articles").glob("*.qmd"))
    pages = [p for p in pages if p.name != "index.qmd" and not is_frozen(p)]
    print(f"{len(pages)} pages have to run their examples")

    def render(page):
        # --no-execute-daemon: otherwise Quarto keeps each page's Jupyter kernel (0.5 to 1 GB with pwf
        # loaded) alive for 300 s after the page is done, and a full build runs out of memory
        done = subprocess.run(["quarto", "render", str(page), "--quiet", "--no-execute-daemon"],
                              capture_output=True, text=True)
        return page, done.returncode, done.stderr

    retry = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for n, (page, code, err) in enumerate(pool.map(render, pages), 1):
            if code:
                retry.append(page.name)  # two pages writing the shared site files at once can collide
            if n % 25 == 0:
                print(f"  {n}/{len(pages)} pages", flush=True)
    if retry:
        print(f"{len(retry)} pages are left to the final render (it runs them one at a time)")


def failed_examples():
    """Reference pages and articles whose HTML holds an error output, with the error text."""
    failing = []
    for page in sorted((DOCS / "reference").glob("*.html")) + sorted((DOCS / "articles").glob("*.html")):
        html = page.read_text(encoding="utf-8")
        for block in re.findall(r'<div class="cell-output cell-output-error">(.*?)</div>\s*</div>', html, flags=re.S):
            text = re.sub(r"<[^>]+>", "", block)
            text = re.sub(r"\x1b\[[0-9;]*m", "", text)
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            error = next((l for l in reversed(lines) if re.match(r"^[A-Za-z_.]*(Error|Exception|Warning)\b", l)), lines[-1] if lines else "?")
            failing.append((page.stem if page.parent.name == "reference" else f"articles/{page.stem}", error))
            break
    return failing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="forget Quarto's freeze cache: run every example again")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="pages run at the same time before the final render (default %(default)s)")
    parser.add_argument("--no-render", action="store_true", help="only write the reference pages")
    args = parser.parse_args()
    start = time.time()
    # Quarto runs the examples with the Python that runs this script, where pwf is installed
    os.environ["QUARTO_PYTHON"] = sys.executable
    os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    if args.fresh:
        shutil.rmtree(SITE / "_freeze", ignore_errors=True)
    pages = write_reference()
    datasets = write_dataset_pages()
    write_home()
    print(f"{pages} reference pages and {datasets} dataset pages written")
    if args.no_render:
        return 0
    run_pages(args.jobs)
    subprocess.run(["quarto", "render", str(SITE), "--no-execute-daemon"], check=True)
    (DOCS / ".nojekyll").write_text("")
    failing = failed_examples()
    data_pages = {f"{name}.qmd" for name, _, _ in dataset_pages()}
    qmds = [p for p in (SITE / "reference").glob("*.qmd")
            if p.name != "index.qmd" and p.name not in data_pages]
    cells = sum(p.read_text().count("#| error: true") for p in qmds)
    with_examples = sum("#| error: true" in p.read_text() for p in qmds)
    articles = [p for p in (SITE / "articles").glob("*.qmd") if p.name != "index.qmd"]
    print(f"\nsite built in {DOCS} in {time.time() - start:.0f} s: {len(articles)} articles, {pages} function pages, "
          f"{with_examples} with examples ({cells} example blocks), {pages - with_examples} without:")
    print("  " + ", ".join(sorted(p.stem for p in qmds if "#| error: true" not in p.read_text())))
    if failing:
        print(f"{len(failing)} page(s) with an error:")
        for page, error in failing:
            print(f"  {page}: {error}")
    else:
        print("all examples and articles ran")
    return 0


if __name__ == "__main__":
    sys.exit(main())
