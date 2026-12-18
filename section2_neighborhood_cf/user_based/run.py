# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

"""Launcher for this project folder (whose name contains a dot)."""
from pathlib import Path
import importlib.util
import sys

folder = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "part1_package", folder / "__init__.py",
    submodule_search_locations=[str(folder)]
)
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
from part1_package.experiments import main

if __name__ == "__main__":
    main()
