import sys

if sys.version_info < (3, 11):
    sys.exit(f"STOPPED: Python 3.11 or later is needed, and this is {sys.version.split()[0]}")

from .hide import hide  # noqa: E402

if __name__ == "__main__":
    hide()  # before anything else is loaded
    from .pipeline import main

    sys.exit(main())
