"""Sphinx settings of the website. Options: https://www.sphinx-doc.org/en/master/usage/configuration.html"""

import re
from pathlib import Path

REPOSITORY = "https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers"
INIT_FILE: Path = Path(__file__).resolve().parents[2] / "src" / "gfo" / "__init__.py"

project = "gradfreeoptimizers"
author = "The CAV Team"
release = re.search(r'__version__ = "(.+)"', INIT_FILE.read_text("utf-8")).group(1)
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]
templates_path = ["_templates"]
exclude_patterns = [
    "_includes",  # Text that several pages include.
    "examples/pso/index.rst",  # Made by Sphinx-Gallery, examples/pso.rst replaces it.
    "sg_execution_times.rst",
    "examples/pso/sg_execution_times.rst",
]

# Placeholders are ".. todo::" blocks, and todo.rst lists all of them. Set this to
# False to hide them.
todo_include_todos = True

# Python API: one page per function and class, made from the docstrings.
autosummary_generate = True
autodoc_typehints = "none"  # The docstrings have the types.
autodoc_member_order = "bysource"
add_module_names = False
python_maximum_signature_line_length = 88
napoleon_google_docstring = False
napoleon_custom_sections = [
    ("Inputs", "Parameters"),
    ("Attributes", "params_style"),  # Allows several names in one line, "lo, hi : float".
]

# Examples: a page for every script in examples/. The scripts are not run, because
# all of them together take about half an hour.
sphinx_gallery_conf = {
    "examples_dirs": "../../examples",
    "gallery_dirs": "examples/pso",
    "within_subsection_order": "FileNameSortKey",
    "plot_gallery": False,
    "download_all_examples": False,
}

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "alpha"
bibtex_reference_style = "author_year"

html_theme = "furo"
html_title = "gradfreeoptimizers"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
# index.rst only holds the table of contents. The home page is a template of its own.
html_additional_pages = {"index": "landing.html"}

# The colours of the landing page (_static/landing.css).
html_theme_options = {
    "source_repository": REPOSITORY,
    "source_branch": "main",
    "source_directory": "docs/source/",
    "dark_css_variables": {
        "color-brand-primary": "#c98aff",
        "color-brand-content": "#c98aff",
        "color-brand-visited": "#b48be0",
        "color-foreground-primary": "#eee6fa",
        "color-foreground-secondary": "#bdb0d6",
        "color-foreground-muted": "#9a8cb8",
        "color-foreground-border": "#56398a",
        "color-background-primary": "#090412",
        "color-background-secondary": "#0f0820",
        "color-background-hover": "#1d1036",
        "color-background-border": "#2b1a4a",
        "color-inline-code-background": "#1a0f30",
        "color-code-background": "#130a24",
        "color-admonition-background": "#130a24",
        "color-card-background": "#130a24",
        "color-card-border": "#38235c",
    },
    "light_css_variables": {
        "color-brand-primary": "#7a18d1",
        "color-brand-content": "#7a18d1",
        "color-brand-visited": "#6a3a9c",
        "color-foreground-primary": "#1f0f38",
        "color-foreground-secondary": "#5d4b7d",
        "color-foreground-muted": "#6d5c8c",
        "color-background-primary": "#fbf9ff",
        "color-background-secondary": "#f4eeff",
        "color-background-hover": "#eadffc",
        "color-background-border": "#e2d5f7",
        "color-inline-code-background": "#f0e8fd",
        "color-code-background": "#f5f0ff",
    },
}
pygments_style = "friendly"
pygments_dark_style = "dracula"

# The copy button leaves out the prompts.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
