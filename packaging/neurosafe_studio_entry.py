"""PyInstaller entry point that preserves normal ``python -m`` semantics."""

import runpy


def main() -> None:
    runpy.run_module("neurosafe_studio", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
