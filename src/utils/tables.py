"""Print the analysis scripts' terminal tables (Rich).

Rich fits a table to the terminal's width. When the output is NOT a terminal -- redirected to a log
file, piped, or run from a notebook's %%bash cell -- Rich assumes 80 columns and wraps or truncates the
cells of any wider table. print_table widens the output to the table's natural width in that case, so a
log keeps one line per row.
"""

from rich.console import Console
from rich.table import Table


def print_table(table: Table) -> None:
    """Print a Rich table, at its natural width when the output is not a terminal.

    Markup is off, so labels such as the default result filenames ("[m=...]_[p=...]") print as written
    instead of being read as Rich style tags.
    """
    console = Console(markup=False)
    # Not console.is_terminal: Jupyter sets FORCE_COLOR, which makes Rich treat a %%bash cell's pipe as a terminal.
    if not console.file.isatty():
        natural_width = console.measure(table, options=console.options.update_width(10_000)).maximum
        console.width = max(console.width, natural_width)
    console.print(table)
