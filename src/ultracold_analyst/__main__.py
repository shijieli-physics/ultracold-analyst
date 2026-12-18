"""Launch the optional desktop application."""

if __name__ == "__main__":
    try:
        from .app import main
    except ModuleNotFoundError as exc:
        if exc.name not in {"PySide6", "matplotlib"}:
            raise
        raise SystemExit("Install the desktop dependencies with python -m pip install '.[gui]'") from exc
    raise SystemExit(main())
