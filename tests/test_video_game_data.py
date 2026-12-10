"""Offline tests for video_game_data. Gemini is replaced by a scripted fake client."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

import video_game_data as vgd

REPO_ROOT = Path(__file__).resolve().parents[1]
TITLES = ["Street Fighter 6", "Balatro", "It Takes Two", "Sid Meier's Civilization VII", "NHL 25"]


class FakeClient:
    """Stands in for google.genai.Client and replays scripted responses.

    Each step is either a response string or an exception to raise.
    """

    def __init__(self, *steps):
        self.steps = list(steps)
        self.prompts = []
        self.models_used = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, model, contents):
        self.models_used.append(model)
        self.prompts.append(contents)
        if not self.steps:
            raise AssertionError("unexpected extra request")
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return SimpleNamespace(text=step)


def row(item_id, title, genre=None, description=None, mode="Both"):
    genre = genre or f"Genre of {title}"
    description = description or f"About {title}."
    return f"{item_id} | {title} | {genre} | {description} | {mode}"


def classify(titles, *steps, **kwargs):
    client = FakeClient(*steps)
    sleep = mock.Mock()
    kwargs.setdefault("batch_size", 5)
    with mock.patch.object(vgd, "tqdm", mock.MagicMock()):
        labels = vgd.classify_games(titles, client, sleep=sleep, **kwargs)
    return labels, client, sleep


def games_in(prompt):
    """Titles sent in a prompt, from its 'ID | Title' lines."""
    games = prompt.split("Games:\n", 1)[1]
    return [line.split(" | ", 1)[1] for line in games.splitlines() if line]


class ResultAlignmentTests(unittest.TestCase):
    def assert_labeled(self, labels, titles):
        self.assertEqual(list(labels["classification_status"]), ["ok"] * len(titles))
        self.assertEqual(list(labels["genre"]), [f"Genre of {title}" for title in titles])
        self.assertEqual(list(labels["short_description"]), [f"About {title}." for title in titles])

    def test_prompt_gives_each_game_an_id(self):
        _, client, _ = classify(TITLES[:2], "\n".join([row("G1", TITLES[0]), row("G2", TITLES[1])]))
        self.assertIn("G1 | Street Fighter 6\nG2 | Balatro\n", client.prompts[0])

    def test_reordered_rows_go_to_the_right_game(self):
        response = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in [4, 2, 0, 3, 1])
        with self.assertNoLogs(vgd.logger, "WARNING"):
            labels, client, _ = classify(TITLES, response)
        self.assert_labeled(labels, TITLES)
        self.assertEqual(len(client.prompts), 1)

    def test_ids_continue_across_batches(self):
        first = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in [1, 0])
        second = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in [3, 2])
        third = row("G5", TITLES[4])
        labels, client, sleep = classify(TITLES, first, second, third, batch_size=2, request_delay=4)
        self.assert_labeled(labels, TITLES)
        self.assertIn("G3 | It Takes Two", client.prompts[1])
        self.assertEqual(sleep.call_args_list, [mock.call(4), mock.call(4)])

    def test_missing_row_is_requested_again_on_its_own(self):
        first = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in [0, 1, 3, 4])
        labels, client, sleep = classify(TITLES, first, row("G3", TITLES[2]), retry_delay=7)
        self.assert_labeled(labels, TITLES)
        self.assertEqual(games_in(client.prompts[1]), ["It Takes Two"])
        sleep.assert_called_once_with(7)

    def test_game_still_missing_after_retries_is_left_unlabeled(self):
        response = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in [0, 1, 3, 4])
        with self.assertLogs(vgd.logger, "WARNING") as logs:
            labels, client, _ = classify(TITLES, response, "", "Sorry, I cannot help.", max_retries=3)
        self.assertIn("1 of 5 titles were left unlabeled", logs.output[-1])
        self.assertEqual(len(client.prompts), 3)
        self.assertEqual(
            list(labels["classification_status"]),
            ["ok", "ok", "unmatched", "ok", "ok"],
        )
        self.assertTrue(labels.loc[2, ["genre", "short_description", "player_mode"]].isna().all())
        self.assertEqual(labels.loc[3, "genre"], "Genre of Sid Meier's Civilization VII")

    def test_duplicate_rows_with_different_labels_are_rejected(self):
        response = "\n".join([
            row("G1", TITLES[0]),
            row("G2", TITLES[1], genre="Puzzle"),
            row("G2", TITLES[1], genre="Card"),
        ])
        labels, client, _ = classify(TITLES[:2], response, row("G2", TITLES[1], genre="Roguelike"))
        self.assertEqual(list(labels["genre"]), ["Genre of Street Fighter 6", "Roguelike"])
        self.assertEqual(games_in(client.prompts[1]), ["Balatro"])

    def test_identical_duplicate_rows_are_accepted(self):
        response = "\n".join([row("G1", TITLES[0]), row("G1", TITLES[0])])
        labels, client, _ = classify(TITLES[:1], response)
        self.assert_labeled(labels, TITLES[:1])
        self.assertEqual(len(client.prompts), 1)

    def test_extra_rows_and_text_are_ignored(self):
        response = "\n".join([
            "Here are the classifications:",
            "```",
            "ID | Game Title | Genre | Short Description | Player Mode",
            "---|---|---|---|---",
            row("G1", TITLES[0]),
            row("G9", "Halo Infinite"),
            row("G2", TITLES[1]),
            "```",
        ])
        labels, _, _ = classify(TITLES[:2], response)
        self.assert_labeled(labels, TITLES[:2])

    def test_row_with_the_right_id_but_another_title_is_rejected(self):
        swapped = "\n".join([row("G1", TITLES[1]), row("G2", TITLES[0])])
        labels, _, _ = classify(TITLES[:2], swapped, swapped, max_retries=2)
        self.assertEqual(list(labels["classification_status"]), ["unmatched", "unmatched"])
        self.assertTrue(labels["genre"].isna().all())

    def test_title_match_ignores_case_and_quote_style(self):
        response = row("G1", "SID MEIER’S CIVILIZATION VII", genre="Strategy")
        labels, _, _ = classify([TITLES[3]], response)
        self.assertEqual(labels.loc[0, "genre"], "Strategy")


class MalformedRowTests(unittest.TestCase):
    def parse(self, *lines):
        expected = {"G1": "Balatro"}
        with self.assertLogs(vgd.logger, "WARNING") as logs:
            vgd.logger.warning("start")  # assertLogs needs at least one record.
            found = vgd.parse_response("\n".join(lines), expected)
        return found, logs.output

    def test_rows_with_missing_fields_are_rejected(self):
        found, logs = self.parse("G1 | Balatro | Puzzle | Both", "G1 | Balatro")
        self.assertEqual(found, {})
        self.assertEqual(sum("malformed" in line for line in logs), 2)

    def test_invalid_player_mode_is_rejected(self):
        found, _ = self.parse("G1 | Balatro | Puzzle | A poker roguelike. | Co-op")
        self.assertEqual(found, {})

    def test_empty_genre_or_description_is_rejected(self):
        found, _ = self.parse("G1 | Balatro |  | A poker roguelike. | Singleplayer", "G1 | Balatro | Puzzle |  | Singleplayer")
        self.assertEqual(found, {})

    def test_player_mode_spelling_is_normalized(self):
        found, _ = self.parse("G1 | Balatro | Puzzle | A poker roguelike. | single-player")
        self.assertEqual(found["G1"].player_mode, "Singleplayer")

    def test_description_may_contain_a_pipe(self):
        found, _ = self.parse("| G1 | Balatro | Puzzle | Poker | but roguelike. | Singleplayer |")
        self.assertEqual(found["G1"].short_description, "Poker | but roguelike.")

    def test_malformed_batch_is_retried_then_left_unlabeled(self):
        labels, client, _ = classify(["Balatro"], "G1 | Balatro | Puzzle", "G1 | Balatro | Puzzle | Text | Maybe", max_retries=2)
        self.assertEqual(len(client.prompts), 2)
        self.assertEqual(labels.loc[0, "classification_status"], "unmatched")

    def test_empty_or_missing_response_text_is_handled(self):
        self.assertEqual(vgd.parse_response(None, {"G1": "Balatro"}), {})
        self.assertEqual(vgd.parse_response("", {"G1": "Balatro"}), {})


class RetryTests(unittest.TestCase):
    def test_retry_exhaustion_marks_the_batch_as_api_error(self):
        labels, client, sleep = classify(
            TITLES[:2] + TITLES[2:4],
            RuntimeError("503"), RuntimeError("503"), RuntimeError("503"),
            "\n".join([row("G3", TITLES[2]), row("G4", TITLES[3])]),
            batch_size=2, max_retries=3, retry_delay=5, request_delay=4,
        )
        self.assertEqual(len(client.prompts), 4)
        self.assertEqual(client.prompts[0], client.prompts[2])
        self.assertEqual(
            list(labels["classification_status"]),
            ["api_error", "api_error", "ok", "ok"],
        )
        self.assertTrue(labels.loc[:1, "genre"].isna().all())
        self.assertEqual(sleep.call_args_list, [mock.call(5), mock.call(5), mock.call(4)])

    def test_transient_error_is_retried(self):
        response = "\n".join(row(f"G{i + 1}", TITLES[i]) for i in range(2))
        labels, client, _ = classify(TITLES[:2], ConnectionError("reset"), response)
        self.assertEqual(list(labels["classification_status"]), ["ok", "ok"])
        self.assertEqual(len(client.prompts), 2)

    def test_error_after_a_partial_response_reports_api_error_for_the_rest(self):
        labels, _, _ = classify(TITLES[:2], row("G1", TITLES[0]), RuntimeError("quota"), max_retries=2)
        self.assertEqual(list(labels["classification_status"]), ["ok", "api_error"])

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            vgd.classify_games(TITLES, FakeClient(), max_retries=0)


class CsvOutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_saved_csv_keeps_input_columns_and_marks_unlabeled_games(self):
        df = pd.DataFrame({
            "game_title": ["Balatro", "Metaphor: ReFantazio"],
            "image_url": ["https://example.com/a.jpg", "https://example.com/b.jpg"],
        })
        labels, _, _ = classify(
            df["game_title"],
            '\n'.join([row("G1", "Balatro", description='A "poker", roguelike.', mode="Singleplayer")]),
            "", max_retries=2,
        )
        output = self.dir / "nested" / "out.csv"
        vgd.save_results(vgd.add_classifications(df, labels), output)

        saved = pd.read_csv(output, keep_default_na=False)
        self.assertEqual(
            list(saved.columns),
            ["game_title", "image_url", "genre", "short_description", "player_mode", "classification_status"],
        )
        self.assertEqual(saved.loc[0].tolist(), [
            "Balatro", "https://example.com/a.jpg", "Genre of Balatro",
            'A "poker", roguelike.', "Singleplayer", "ok",
        ])
        self.assertEqual(saved.loc[1].tolist()[2:], ["", "", "", "unmatched"])
        self.assertEqual(sorted(path.name for path in output.parent.iterdir()), ["out.csv"])

    def test_failed_write_leaves_the_existing_file(self):
        output = self.dir / "out.csv"
        output.write_text("previous\n", encoding="utf-8")
        with mock.patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                vgd.save_results(pd.DataFrame({"a": [1]}), output)
        self.assertEqual(output.read_text(encoding="utf-8"), "previous\n")
        self.assertEqual([path.name for path in self.dir.iterdir()], ["out.csv"])

    def test_main_writes_csv_and_log_with_a_fake_client(self):
        source = self.dir / "games.csv"
        pd.DataFrame({
            "game_title": ["Balatro", "Balatro", None, "NHL 25"],
            "image_url": ["a", "a", "b", "c"],
        }).to_csv(source, index=False)
        client = FakeClient("\n".join([row("G2", "NHL 25", mode="Multiplayer"), row("G1", "Balatro")]))
        output, log_file = self.dir / "out" / "games.csv", self.dir / "out" / "run.log"

        with mock.patch.object(vgd, "tqdm", mock.MagicMock()):
            code = vgd.main(
                ["--input", str(source), "--output", str(output), "--log-file", str(log_file), "--request-delay", "0"],
                client=client,
            )
        self.addCleanup(vgd.configure_logging, None)

        self.assertEqual(code, 0)
        self.assertEqual(client.models_used, ["gemini-3.6-flash"])
        saved = pd.read_csv(output)
        self.assertEqual(list(saved["game_title"]), ["Balatro", "NHL 25"])
        self.assertEqual(list(saved["player_mode"]), ["Both", "Multiplayer"])
        self.assertIn("Classified 2 of 2 games", log_file.read_text(encoding="utf-8"))


class ImportAndSetupTests(unittest.TestCase):
    def test_import_needs_no_credentials_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {key: value for key, value in os.environ.items() if key != "GOOGLE_API_KEY"}
            env["PYTHONPATH"] = str(REPO_ROOT)
            code = (
                "import logging, sys, video_game_data; "
                "assert 'google.genai' not in sys.modules; "
                "assert not logging.getLogger().handlers"
            )
            subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, check=True)
            self.assertEqual(os.listdir(tmp), [])

    def test_missing_api_key_fails_clearly_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.csv"
            source.write_text("game_title\nBalatro\n", encoding="utf-8")
            output = Path(tmp) / "out" / "games.csv"
            with mock.patch.dict(os.environ), mock.patch("dotenv.load_dotenv"), \
                    mock.patch("sys.stderr") as stderr:
                os.environ.pop("GOOGLE_API_KEY", None)
                code = vgd.main(["--input", str(source), "--output", str(output), "--log-file", str(Path(tmp) / "out" / "run.log")])
            self.assertEqual(code, 2)
            self.assertIn("GOOGLE_API_KEY", "".join(call.args[0] for call in stderr.write.call_args_list))
            self.assertEqual(os.listdir(tmp), ["games.csv"])

    def test_unreadable_or_wrong_input_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "wrong.csv"
            wrong.write_text("title\nBalatro\n", encoding="utf-8")
            for path in [Path(tmp) / "missing.csv", wrong]:
                with self.subTest(path=path.name), self.assertRaises(vgd.SetupError):
                    vgd.load_video_game_data(path)


if __name__ == "__main__":
    unittest.main()
