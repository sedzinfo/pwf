"""Reads pwf's docstrings, which are Google-like but not strictly Google style.

pwf writes ``Parameters:``, ``Returns:`` and ``Examples:`` at the left margin, with their content at the
same margin, while griffe's Google parser (the one quartodoc uses) expects the content indented under the
header. install() wraps that parser: it indents the content of those sections, in memory, before
parsing. The few docstrings in NumPy style (an underlined ``Examples`` header) go to the NumPy parser.
The sources in src/ are not touched.
"""
import re

from griffe._internal.docstrings.parsers import parsers
from griffe._internal.enumerations import Parser

HEADER = re.compile(r"^(Parameters|Returns|Examples?|Raises|Notes):\s*$")
NUMPY = re.compile(r"^\s*-{3,}\s*$", re.M)
# an entry of Parameters or Raises: "name (type): text", "a, b: text", "*args, **kwargs: text",
# "ValueError: text"
ENTRY = re.compile(r"^[\w*.]+(, *[\w*.]+)*(\s*\([^)]*\))?\s*:")
# a header griffe does not know, such as "References:", which ends the section before it
OTHER_HEADER = re.compile(r"^\w+:\s*$")
# a parameter given with its type only, "df (pandas.DataFrame)", which griffe reads only with a
# colon after it
BARE = re.compile(r"^\w+ \([^)]*\)$")


def normalize(text):
    """The docstring with the content of each section header indented by 4 spaces (Returns: its first
    line at 4 and the rest at 8, because rwf-style return text continues on unindented lines).

    A paragraph after a blank line in Parameters or Raises that is not an entry ends the section: it
    is text of the description (pwf writes notes there, after the parameters or the errors), not one
    more entry."""
    out, section, first, blank = [], None, False, False
    for line in text.splitlines():
        header = HEADER.match(line)
        if header:
            section, first = header.group(1), True
            out.append(line if section != "Example" else "Examples:")
        elif (section in ("Parameters", "Raises") and blank and line.strip()
              and (not ENTRY.match(line) or OTHER_HEADER.match(line))):
            section = None
            out.append(line)
        elif section and line.strip():
            if section == "Returns":
                out.append(("    " if first else "        ") + line)
            elif section == "Parameters" and BARE.match(line):
                out.append("    " + line + ":")
            else:
                out.append("    " + line)
            first = False
        else:
            out.append(line)
        blank = not line.strip()
    return "\n".join(out)


def install():
    google, numpy = parsers[Parser.google], parsers[Parser.numpy]
    if getattr(google, "_pwf", False):
        return

    def parse(docstring, **options):
        if NUMPY.search(docstring.value):
            return numpy(docstring)
        original = docstring.value
        docstring.value = normalize(original)
        docstring.__dict__.pop("lines", None)
        try:
            return google(docstring, **options)
        finally:
            docstring.value = original
            docstring.__dict__.pop("lines", None)

    parse._pwf = True
    parsers[Parser.google] = parse
