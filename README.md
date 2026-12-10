# Video Game Data Classifier

This project uses Google's Gemini API to label video games with a genre, a short description and a player mode (Singleplayer, Multiplayer or Both). `video_game_data.py` reads `game_title` from a CSV file, sends the titles in batches and writes the input rows with the labels added.

## How results are matched to games

Each title in a request gets an identifier, `G1`, `G2` and so on, in input order. Gemini is asked to answer one line per game:

```text
ID | Game Title | Genre | Short Description | Player Mode
```

A row is accepted only when its identifier was in the request, its title matches the game sent with that identifier (ignoring case, spacing and punctuation), the genre and description are not empty, and the player mode is one of the three options. Rows that come back in another order are therefore matched correctly. Other rows are handled explicitly:

- Extra rows with unknown identifiers, header lines, Markdown table separators and prose are ignored.
- A row with too few fields, an empty label or an invalid player mode is ignored and logged.
- An identifier returned twice with the same labels counts once. Returned twice with different labels, it is rejected.
- Games without an accepted row are sent again on their own, up to `--max-retries` requests per batch in total. A failed request resends the whole batch.
- A game still without a label is written with empty `genre`, `short_description` and `player_mode` and a `classification_status` of `unmatched`, or `api_error` if its last request failed. Labeled games have the status `ok`.

## Setup

Python 3.10 or newer is required. These are the commands verified on Windows with [uv](https://docs.astral.sh/uv/) in Git Bash:

```bash
git clone https://github.com/fadhelhdz/eklipse_video_game_data.git
cd eklipse_video_game_data
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

To classify games, put your Gemini API key in a `.env` file in the project root (it is Git-ignored) or in the environment:

```plaintext
GOOGLE_API_KEY=your_api_key_here
```

## Tests

The tests replace Gemini with a scripted fake client, so they need no API key or network access and make no paid requests:

```bash
.venv/Scripts/python -m unittest -v
```

They cover rows returned out of order, missing, duplicated, extra, malformed or attached to the wrong title, retries until the limit is reached, CSV output, and importing the module without credentials or file writes.

## Usage

```bash
.venv/Scripts/python video_game_data.py
```

By default this reads `Game Thumbnail.csv` and writes `output/enhanced_video_games.csv` and `output/video_game_processing.log`. Run `.venv/Scripts/python video_game_data.py --help` for the options, which include `--input`, `--output`, `--log-file`, `--model` (default `gemini-3.6-flash`), `--batch-size` (default 5) and `--request-delay` (4 seconds between batches, about 15 requests a minute).

The script exits with 0 when every game is labeled, 1 when the CSV was written but some games are unlabeled, and 2 when it cannot start: for example, when the input file is missing or has no `game_title` column, or `GOOGLE_API_KEY` is not set. Rows without a title and repeated titles are dropped before classification.

## Output

The output CSV keeps the input columns and adds:

- `genre`: the primary genre of the game, such as RPG, Shooter or Puzzle
- `short_description`: a description of the game in under 30 words
- `player_mode`: Singleplayer, Multiplayer or Both
- `classification_status`: `ok`, `unmatched` or `api_error`

## Archived results

`enhanced_video_games.csv` and `video_game_processing.log` in the project root are from runs on 2025-03-30 with `gemini-2.0-flash` and the earlier version of the script. That version assigned labels by line position and checked only the number of lines, so these labels may not all belong to the game on their row, and the CSV has no `classification_status` column. They are kept unchanged for reference. New runs write to `output/` and do not overwrite them.

`video_game_data.ipynb` is the original exploratory notebook. It has not been updated; use the script.

## Verification

Verified on 2026-12-10 on Windows 11 with Python 3.12.13, google-genai 1.8.0, pandas 2.2.3 and tqdm 4.67.1, using the commands above:

- The pinned requirements installed into a new virtual environment.
- `.venv/Scripts/python -m unittest -v` ran 27 tests, all passing.
- Without `GOOGLE_API_KEY`, `.venv/Scripts/python video_game_data.py` printed `error: API key not found. Set GOOGLE_API_KEY in the environment or in a .env file.`, exited with 2 and created no files.
- With a placeholder key, the module created a `google.genai` client without sending a request.

The default model is `gemini-3.6-flash`. On 2026-12-10, Google's [deprecations page](https://ai.google.dev/gemini-api/docs/deprecations) listed it as stable with no shutdown date, and as the replacement for `gemini-2.0-flash`, which was shut down on June 1, 2026. Pass `--model` to use another model.

Gemini itself was not called, so the prompt has not been checked against the live model.
