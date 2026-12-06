[![CI](https://github.com/AlvaroCrespo02/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg?branch=main&event=push)](https://github.com/AlvaroCrespo02/MLOps-Labs-1-to-3/actions/workflows/CI.yml)

# MLOps-Labs-1-to-3

Labs 1 to 3 for the MLOps subject: a small image processor you can use from a command-line tool (CLI) or a REST API, with automated formatting, linting and tests in CI.

> The classifier is a placeholder: `predict_class` returns a random label (`cat`, `dog` or `bird`).

## Project structure

| Path | Contents |
|------|----------|
| `mylib/mylib.py` | Core logic: `predict_class`, `resize_image`, `to_grayscale` (Pillow) |
| `cli/cli.py` | Click CLI with `predict`, `resize` and `grayscale` commands |
| `api/api.py` | FastAPI app with a home page, `/health` and `/prediction` |
| `templates/home.html` | Home page served at `/` |
| `tests/` | Pytest tests for the library, CLI and API |
| `Makefile` | Shortcuts for install, format, lint, test and running the API |
| `.github/workflows/CI.yml` | GitHub Actions pipeline |

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/) (`make install` installs it if it is missing)
- `make` and Bash (on Windows, use Git Bash or WSL)

## Setup

```bash
make install   # installs uv if needed and runs `uv sync --locked`
```

## Usage

### CLI

Run from the project root:

```bash
uv run python -m cli.cli predict photo.jpg                       # prints a class
uv run python -m cli.cli resize photo.jpg 128 128 photo_small.png
uv run python -m cli.cli grayscale photo.jpg photo_gray.png
uv run python -m cli.cli --help
```

### API

```bash
make run-api            # http://localhost:8000 (change the port with PORT=9000)
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Home page with links |
| GET | `/health` | Returns `{"status": "ok"}` |
| POST | `/prediction` | Form fields `image` (JPEG/PNG/WebP, up to 10 MB), `width` and `height` (1–4096). Returns the filename, requested size and predicted class |
| GET | `/docs` | Interactive Swagger documentation |

Example:

```bash
curl -X POST http://localhost:8000/prediction \
  -F "image=@photo.jpg" -F "width=128" -F "height=128"
```

Invalid input returns `400` (wrong type, out-of-range size, empty or corrupted file) or `413` (file too large).

## Development

```bash
make format        # format with black
make lint          # pylint
make test          # pytest with coverage (fails below 90%)
make all           # install + format-check + lint + test (same as CI)
```

## Continuous integration

On every push and pull request to `main` (except changes that only touch `.md` files), GitHub Actions installs the dependencies with uv, then checks formatting, lints and runs the tests.

## License

See [LICENSE](LICENSE).
