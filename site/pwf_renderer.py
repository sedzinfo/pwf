"""quartodoc renderer of the pwf site: runs the Examples section of every docstring.

quartodoc's own renderer prints the Examples section as a code block. This one turns each group of
``>>>`` lines into an executable Quarto cell, so that the page shows the code and, below it, the real
output (text, tables, plots). The doctest expected-output lines are dropped, because the real output is
shown instead. Every page starts with a hidden cell that runs _prelude.py (datasets, temporary folder).
"""
import hashlib
import inspect
import re
from pathlib import Path

from typing import Optional, Union

from griffe import Alias, DocstringSectionExamples, DocstringSectionReturns, Function, Object
from plum import dispatch
from quartodoc import MdRenderer, layout
from quartodoc.renderers.md_renderer import sanitize

import pwf_docstrings

pwf_docstrings.install()

PRELUDE = Path(__file__).with_name("_prelude.py").name


def example_code(text):
    """The code of a doctest block: the lines after '>>> ' and '... ', without the expected output."""
    code = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(">>>"):
            code.append(re.sub(r"^>>> ?", "", stripped))
        elif stripped.startswith("...") and code:
            code.append(re.sub(r"^\.\.\. ?", "", stripped))
        elif not stripped and code and code[-1] != "":
            code.append("")  # a blank line ends a doctest example
    return "\n".join(code).strip()


class PwfRenderer(MdRenderer):
    style = "pwf"

    @dispatch
    def render(self, el: DocstringSectionExamples):
        blocks = []
        for kind, text in el.value:
            if kind.value == "examples":
                code = example_code(text)
                if code:
                    blocks.append("```{python}\n#| error: true\n" + code + "\n```")
                    blocks.append("```{python}\n#| echo: false\nshow_undrawn_plots()\n```")
            elif text.strip():
                blocks.append(text)
        return "\n\n".join(blocks)

    # names without the module, as pkgdown shows them: report_correlation, not glm_correlation.report_correlation
    @dispatch
    def render_header(self, el: layout.Doc) -> str:
        return f"{'#' * self.crnt_header_level} {el.obj.name} {{ #{el.obj.path} }}"

    @dispatch
    def summarize(self, el: layout.Doc, path: Optional[str] = None, shorten: bool = False):
        link = f"[{el.obj.name}]({path}.qmd#{el.anchor})" if path else f"[{el.obj.name}](#{el.anchor})"
        return self._summary_row(link, self.summarize(el.obj))

    @dispatch
    def summarize(self, obj: Union[Object, Alias]) -> str:
        """The first sentence of the description, on one line."""
        parsed = obj.docstring.parsed if obj.docstring else []
        if not parsed or parsed[0].kind.value != "text":
            return ""
        paragraph = " ".join(parsed[0].value.strip().split("\n\n")[0].split())
        return re.split(r"(?<=[a-z0-9)])\.\s", paragraph, maxsplit=1)[0].rstrip(".") + "."

    @dispatch
    def render(self, el: DocstringSectionReturns):
        """A Type | Description table. pwf writes "Returns:" as "type: description" (or just the type),
        and griffe takes that type for a name or for the description."""
        rows = []
        for item in el.value:
            kind = self.render_annotation(item.annotation) or item.name or ""
            text = item.description or ""
            if not kind and re.fullmatch(r"[\w.\[\], |]{1,60}", text.strip()):
                kind, text = text.strip(), ""
            rows.append(f"| {sanitize(kind)} | {sanitize(text, allow_markdown=True)} |")
        return "\n".join(["| Type | Description |", "| --- | --- |", *rows])

    @dispatch
    def render(self, el: Function):
        out = super().render(el)
        has_examples = any(isinstance(s, DocstringSectionExamples) for s in (el.docstring.parsed if el.docstring else []))
        if not has_examples:
            return out
        # one hidden set-up cell per page, before the first example
        setup = f"```{{python}}\n#| include: false\nPWF_MODULE = '{el.parent.path}'\nexec(open('../{PRELUDE}').read())\n```\n\n"
        # and a hidden last cell that removes the temporary folder of the examples
        cleanup = "\n\n```{python}\n#| include: false\nremove_work_folder()\n```\n"
        return setup + out + cleanup + self._source_stamp(el)

    @staticmethod
    def _source_stamp(el):
        """A hidden hash of the function's source: Quarto's freeze re-runs a page when its file changes,
        so a change to the function's code (not only to its docstring) re-runs its examples."""
        try:
            import importlib
            module = importlib.import_module(el.parent.path)
            source = inspect.getsource(getattr(module, el.name))
        except Exception:
            source = ""
        source += Path(__file__).with_name(PRELUDE).read_text()  # a change to the set-up re-runs every page
        return "\n\n<!-- source " + hashlib.sha1(source.encode()).hexdigest()[:12] + " -->\n"
