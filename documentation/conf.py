import pathlib
import subprocess
import sys

# Project information
project = "Centroid Partition"
author = "Yakau Bubnou"
copyright = f"2026-present, {author}"


# General configuration
need_sphinx = "4.4"
extensions = [
    "breathe",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
]


# Breathe configuration.
breathe_projects = {"centroid_partition": "_xml"}
breathe_default_project = "centroid_partition"
breathe_show_include = True
breathe_domain_by_extension = {"h": "cpp"}


# The documentation is in English language.
language = "en"

# Options for HTML output

html_title = project
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "pygments_light_style": "github-light-default",
    "pygments_dark_style": "github-dark-default",
    "navbar_align": "left",
    "use_edit_page_button": True,
    "search_bar_text": "Search",
    "show_prev_next": True,
    "navigation_with_keys": False,
    "navigation_depth": 2,
    "collapse_navigation": False,
    "sidebar_includehidden": True,
    "announcement": (
        '<a href="https://github.com/ybubnov/centroid_partition/releases/tag/v1.0.0">'
        "Centroid Partition v1.0.0 released</a>"
    ),
    "show_nav_level": 1,
    "show_toc_level": 1,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/ybubnov/centroid_partition",
            "icon": "fa-brands fa-github",
        },
    ],
}
html_context = {
    "github_user": "ybubnov",
    "github_repo": "centroid_partition",
    "github_version": "main",
    "doc_path": "documentation",
}
html_static_path = ["_static"]
html_css_files = ["overrides.css"]
html_show_sourcelink = False

templates_path = ["_templates"]


# Doxygen writes output XMLs to the `_xml` path, exclude it from sphinx result.
exclude_patterns = ["_xml"]


def doxygen(path):
    """Run the doxygen command in the designated path."""
    try:
        retcode = subprocess.call(f"cd {path}; doxygen", shell=True)
        if retcode < 0:
            sys.stderr.write("doxygen terminated by signal %s" % (-retcode))
    except OSError as e:
        sys.stderr.write(f"doxygen execution failed: {e}")


def generate_doxygen_xml(app):
    doxygen(pathlib.Path(__file__).parent.absolute())


def setup(app):
    """Generate doxygen documentation on `sphinx-build` application setup."""
    app.connect("builder-inited", generate_doxygen_xml)
