"""Classify video game titles with Gemini and save the labels to a CSV file.

Each title in a request gets an identifier such as ``G3``. Gemini must echo the
identifier and the title on every row, and a row is accepted only when both
match the game that was sent. Rows that cannot be matched are retried, and any
game still unmatched is written with empty labels and a status saying why, so
a label never lands on the wrong game.

Importing this module has no side effects: the API client, the ``.env`` file
and the log file are only touched by ``main()``.
"""

import argparse
import logging
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

DEFAULT_INPUT = "Game Thumbnail.csv"
DEFAULT_OUTPUT = "output/enhanced_video_games.csv"
DEFAULT_LOG = "output/video_game_processing.log"
DEFAULT_MODEL = "gemini-2.0-flash"

LABEL_COLUMNS = ["genre", "short_description", "player_mode"]
STATUS_COLUMN = "classification_status"

STATUS_OK = "ok"
STATUS_UNMATCHED = "unmatched"
STATUS_API_ERROR = "api_error"

PLAYER_MODES = {
    "singleplayer": "Singleplayer",
    "multiplayer": "Multiplayer",
    "both": "Both",
}

PROMPT_HEADER = """You are an expert in video games. Classify each of the following video games with the following attributes:
- Genre (the primary one-word genre of the game. (e.g., RPG, Shooter, Puzzle, Strategy, Fighting, Horror, Sports, Adventure, Racing, Platformer, Simulation, MOBA, Battle Royale, etc.))
- Short description (a concise (under 30 words) and engaging description that summarizes the core gameplay and setting of the game.)
- Player mode (respond with ONLY one of these three options: 'Singleplayer', 'Multiplayer', or 'Both'. A game should be classified as 'Both' if it includes any cooperative or online multiplayer features, even if primarily designed for single-player.)

Each game is given as "ID | Game Title". Return exactly one line per game, copy its ID and title unchanged, and do not add a header, numbering or any other text.

Respond in the format:
ID | Game Title | Genre | Short Description | Player Mode

Games:
"""


class SetupError(Exception):
    """Raised when the run cannot start, for example without an API key."""


@dataclass(frozen=True)
class Classification:
    genre: str
    short_description: str
    player_mode: str


def game_id(position):
    """Return the identifier sent to Gemini for the title at ``position``."""
    return f"G{position + 1}"


def normalize_title(title):
    """Compare titles without case, spacing, quote style or punctuation."""
    return re.sub(r"\W+", "", str(title).casefold())


def build_prompt(items):
    """Build the request for ``items``, a list of ``(id, title)`` pairs."""
    lines = [f"{item_id} | {title}" for item_id, title in items]
    return PROMPT_HEADER + "\n".join(lines) + "\n"


def parse_response(text, expected):
    """Match the rows of a Gemini response to the games that were sent.

    Args:
        text (str): The response text.
        expected (dict): Maps each identifier in the request to its title.

    Returns:
        dict: Maps identifiers to ``Classification``. Identifiers that were
        missing, malformed, returned with another title or returned more than
        once with different labels are left out.
    """
    found = {}
    conflicting = set()

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if "|" not in line:
            continue  # Prose or a code fence, not a result row.

        parts = [part.strip() for part in line.strip("|").split("|")]
        if set("".join(parts)) <= set("-: "):
            continue  # Markdown table separator.
        if parts[0].casefold() == "id":
            continue  # Header row.
        if len(parts) < 5:
            logger.warning("Ignoring malformed row: %r", line)
            continue

        # A description may itself contain "|", so it takes the middle fields.
        item_id, title, genre = parts[0], parts[1], parts[2]
        description = " | ".join(parts[3:-1]).strip()
        player_mode = PLAYER_MODES.get(re.sub(r"[\s_-]+", "", parts[-1].casefold()))

        if item_id not in expected:
            logger.warning("Ignoring row for unknown ID %r: %r", item_id, line)
            continue
        if normalize_title(title) != normalize_title(expected[item_id]):
            logger.warning(
                "Ignoring row %s: title %r does not match %r",
                item_id, title, expected[item_id],
            )
            continue
        if not genre or not description or player_mode is None:
            logger.warning("Ignoring incomplete or invalid row: %r", line)
            continue

        result = Classification(genre, description, player_mode)
        if item_id in found and found[item_id] != result:
            conflicting.add(item_id)
        found.setdefault(item_id, result)

    for item_id in conflicting:
        logger.warning("Ignoring %s: it was returned twice with different labels", item_id)
        del found[item_id]

    return found


def classify_games(
    titles,
    client,
    batch_size=5,
    max_retries=3,
    retry_delay=5,
    request_delay=4,
    model=DEFAULT_MODEL,
    sleep=time.sleep,
):
    """Classify titles in batches, one Gemini request per batch.

    A batch is sent up to ``max_retries`` times. After a failed request the
    whole batch is sent again; after a response that leaves some games
    unmatched, only those games are sent again.

    Args:
        titles (list or pandas.Series): Game titles, in output order.
        client: A ``google.genai.Client`` or any object with the same
            ``models.generate_content(model=..., contents=...)`` method.
        batch_size (int): Number of titles in each request.
        max_retries (int): Maximum number of requests per batch.
        retry_delay (float): Seconds to wait before resending a batch.
        request_delay (float): Seconds to wait between batches, to stay
            within the API rate limit.
        model (str): Gemini model name.
        sleep (callable): Used for every wait; tests pass a stub.

    Returns:
        pandas.DataFrame: One row per title, in input order, with the
        columns in ``LABEL_COLUMNS`` and ``classification_status``, which is
        ``ok``, ``unmatched`` or ``api_error``. Labels are empty unless the
        status is ``ok``.
    """
    if hasattr(titles, "tolist"):
        titles = titles.tolist()
    if batch_size < 1 or max_retries < 1:
        raise ValueError("batch_size and max_retries must be at least 1")

    results = [None] * len(titles)
    statuses = [STATUS_UNMATCHED] * len(titles)

    with tqdm(total=len(titles), desc="Classifying games") as progress:
        for start in range(0, len(titles), batch_size):
            if start:
                sleep(request_delay)

            pending = {
                game_id(position): position
                for position in range(start, min(start + batch_size, len(titles)))
            }
            last_attempt_failed = False

            for attempt in range(1, max_retries + 1):
                if attempt > 1:
                    sleep(retry_delay)

                expected = {item_id: titles[position] for item_id, position in pending.items()}
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=build_prompt(expected.items()),
                    )
                    matched = parse_response(response.text, expected)
                except Exception as error:
                    last_attempt_failed = True
                    logger.warning(
                        "Request for %s failed (attempt %d/%d): %s",
                        ", ".join(pending), attempt, max_retries, error,
                    )
                    continue

                last_attempt_failed = False
                for item_id, result in matched.items():
                    position = pending.pop(item_id)
                    results[position] = result
                    statuses[position] = STATUS_OK

                if not pending:
                    break
                logger.warning(
                    "No usable row for %s (attempt %d/%d)",
                    ", ".join(pending), attempt, max_retries,
                )

            status = STATUS_API_ERROR if last_attempt_failed else STATUS_UNMATCHED
            for item_id, position in pending.items():
                statuses[position] = status
                logger.error("Leaving %s (%r) unlabeled: %s", item_id, titles[position], status)

            progress.update(min(batch_size, len(titles) - start))

    rows = []
    for result, status in zip(results, statuses):
        if result is None:
            rows.append({column: pd.NA for column in LABEL_COLUMNS} | {STATUS_COLUMN: status})
        else:
            rows.append({
                "genre": result.genre,
                "short_description": result.short_description,
                "player_mode": result.player_mode,
                STATUS_COLUMN: STATUS_OK,
            })

    failed = sum(status != STATUS_OK for status in statuses)
    if failed:
        logger.warning("%d of %d titles were left unlabeled", failed, len(titles))

    return pd.DataFrame(rows, columns=LABEL_COLUMNS + [STATUS_COLUMN], dtype="string")


def load_video_game_data(file_path):
    """Load the input CSV, dropping rows without a title and repeated titles."""
    if not os.path.exists(file_path):
        raise SetupError(f"Input file not found: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except Exception as error:
        raise SetupError(f"Could not read {file_path}: {error}") from error

    if "game_title" not in df.columns:
        raise SetupError("The input CSV must contain a 'game_title' column")

    original_count = len(df)
    df = df[df["game_title"].notna()].drop_duplicates(subset=["game_title"])
    logger.info("Loaded %d video game records from %s", original_count, file_path)
    if len(df) < original_count:
        logger.info("Removed %d duplicate or empty titles", original_count - len(df))

    return df.reset_index(drop=True)


def add_classifications(df, labels):
    """Return a copy of ``df`` with the label and status columns appended."""
    if len(df) != len(labels):
        raise ValueError("labels must have one row per game")
    enhanced = df.reset_index(drop=True).drop(
        columns=[column for column in labels.columns if column in df.columns]
    )
    return pd.concat([enhanced, labels.reset_index(drop=True)], axis=1)


def save_results(df, output_file):
    """Write ``df`` to ``output_file`` as UTF-8 CSV without a partial file on failure."""
    output_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(output_dir, exist_ok=True)

    handle, temp_path = tempfile.mkstemp(dir=output_dir, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as temp_file:
            df.to_csv(temp_file, index=False)
        os.replace(temp_path, output_file)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    logger.info("Saved results to %s", output_file)


def create_client():
    """Create the Gemini client from ``GOOGLE_API_KEY`` in the environment or ``.env``."""
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SetupError("API key not found. Set GOOGLE_API_KEY in the environment or in a .env file.")

    from google import genai

    return genai.Client(api_key=api_key)


def configure_logging(log_file):
    """Log to the console and, when ``log_file`` is set, to that file."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Classify video game titles with Gemini and save the labels to a CSV file."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help=f"input CSV with a game_title column (default: {DEFAULT_INPUT!r})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"output CSV (default: {DEFAULT_OUTPUT!r})")
    parser.add_argument("--log-file", default=DEFAULT_LOG, help=f"log file; pass '' to log to the console only (default: {DEFAULT_LOG!r})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL!r})")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=5)
    parser.add_argument("--request-delay", type=float, default=4, help="seconds between batches (default: 4, about 15 requests a minute)")
    return parser.parse_args(argv)


def main(argv=None, client=None):
    """Run the classification. Returns 0 on success, 1 if any game is unlabeled, 2 on setup errors."""
    args = parse_args(argv)
    try:
        df = load_video_game_data(args.input)
        if client is None:
            client = create_client()
    except SetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    configure_logging(args.log_file)
    if df.empty:
        logger.warning("No valid game titles to process")
        return 2

    logger.info("Classifying %d game titles with %s", len(df), args.model)
    start_time = time.time()
    labels = classify_games(
        df["game_title"],
        client,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        request_delay=args.request_delay,
        model=args.model,
    )
    save_results(add_classifications(df, labels), args.output)

    unlabeled = int((labels[STATUS_COLUMN] != STATUS_OK).sum())
    logger.info(
        "Classified %d of %d games in %.2f seconds",
        len(df) - unlabeled, len(df), time.time() - start_time,
    )
    return 1 if unlabeled else 0


if __name__ == "__main__":
    sys.exit(main())
