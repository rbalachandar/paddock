# Contributing
`uv venv && uv pip install -e ".[dev]" && pytest`. New sources go in `src/paddock_bench/sources/` and
must convert to the common schema through a pure, tested function. Never commit downloaded data.
