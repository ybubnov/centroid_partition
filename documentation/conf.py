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
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "numpydoc",
]


# Breathe configuration.
breathe_projects = {"centroid_partition": "_xml"}
breathe_default_project = "centroid_partition"
breathe_show_include = True
breathe_domain_by_extension = {"h": "cpp"}


# The copy button of the examples with the prompts of the Python REPL (">>>" and "...") and
# of the shell ("$") copies the commands only, without the prompts and without the output.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True


# Python API documentation. The docstrings are imported from the sources, so the
# documentation does not need the package installed. The compiled extension is mocked,
# since it needs the C++ build.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.absolute() / "src"))
autodoc_mock_imports = ["centroid_partition._cc"]
autodoc_member_order = "bysource"

# The docstrings are written in the numpydoc format, which renders the sections of the
# parameters and of the attributes alike. The members of the class are listed by the
# autodoc directives instead of the tables of the numpydoc.
numpydoc_show_class_members = False

# The types in the sections of the docstrings are linked to the documentation of Python and
# NumPy, see the intersphinx mapping. The aliases give the objects for the names of the
# docstrings, and the words of the notation, which are not the types, are left as they are.
numpydoc_xref_param_type = True
numpydoc_xref_aliases = {
    "array-like": "numpy.typing.ArrayLike",
    "ndarray": "numpy.ndarray",
    "Self": "typing.Self",
}
numpydoc_xref_ignore = {"of", "shape", "default", "optional", "Ignored"}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}


# The documentation is in English language.
language = "en"

# Options for HTML output

html_title = project
html_theme = "pydata_sphinx_theme"

html_context = {
    "github_user": "ybubnov",
    "github_repo": "centroid_partition",
    "github_version": "main",
    "doc_path": "documentation",
}

# The URL of the GitHub repository is rendered from the context, and the links below use it.
github_repo_url = f"https://github.com/{html_context['github_user']}/{html_context['github_repo']}"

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
        "Centroid Partition "
        f'<a href="{github_repo_url}/releases/tag/v1.0.1">v1.0.1</a> '
        "released. If you'd like to contribute, "
        f'<a href="{github_repo_url}">check out the GitHub repository</a>.'
    ),
    "show_nav_level": 1,
    "show_toc_level": 1,
    "icon_links": [
        {
            "name": "GitHub",
            "url": github_repo_url,
            "icon": "fa-brands fa-github",
        },
    ],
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
