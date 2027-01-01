"""Timing never moves, and a line that slipped is never kept. Run: python3 -m unittest discover tests"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import subtitle_translator as st  # noqa: E402


def srt(*cues, gap=3):
    def stamp(s):
        return f"00:{s // 60:02}:{s % 60:02},000"
    return "\n".join(f"{n}\n{stamp(n * gap)} --> {stamp(n * gap + 2)}\n{text}\n" for n, text in enumerate(cues, 1))


def upper(texts):
    return [text.upper() for text in texts]


def words(text):
    return [lines for _, lines in st.parse(text)]


def good(prompt, count=2):
    return [(n, " ".join(t.split()[:count]), f"fr {t}") for n, t in re.findall(r"(?m)^(\d+)\|(.*)$", prompt)]


def sent(rows):
    return "\n".join("|".join(row) for row in rows)


class Subtitles(unittest.TestCase):
    def test_timing_never_moves_and_forms_are_kept(self):
        source = srt("- Are you ok?\n- No.", "<i>Previously on.</i>", "♪ La la ♪", "MAX: Go away.", "[sighs]", "{\\an8}Up here.")
        done = st.translate_local(source, upper)
        self.assertEqual([t for t, _ in st.parse(done)], [t for t, _ in st.parse(source)])
        self.assertEqual(words(done), [["- ARE YOU OK?", "- NO."], ["<i>PREVIOUSLY ON.</i>"], ["♪ La la ♪"],
                                       ["MAX: GO AWAY."], ["[SIGHS]"], ["UP HERE."]])

    def test_a_sentence_over_two_subtitles_is_translated_whole(self):
        asked = []
        done = st.translate_local(srt("I can't believe you quit", "just to open a bakery. Really."),
                                  lambda texts: asked.extend(texts) or ["Une longue phrase sur une boulangerie."
                                                                       if "quit" in t else "Vraiment." for t in texts])
        self.assertEqual(asked, ["I can't believe you quit just to open a bakery.", "Really."])
        self.assertEqual(" ".join(" ".join(lines) for lines in words(done)), "Une longue phrase sur une boulangerie. Vraiment.")
        self.assertTrue(all(words(done)))
        far = st.translate_local(srt("I can't believe", "you quit.", gap=30), upper)
        self.assertEqual(words(far), [["I CAN'T BELIEVE"], ["YOU QUIT."]])

    def test_titles_do_not_end_sentences_and_long_lines_are_split(self):
        asked = []
        st.translate_local(srt("Mr. Smith is here. Sit down."), lambda texts: asked.extend(texts) or texts)
        self.assertEqual(asked, ["Mr. Smith is here.", "Sit down."])
        lines = st.wrap("A rather long subtitle that could never fit on a single line of the screen")
        self.assertEqual(len(lines), 2)
        self.assertLess(max(map(len, lines)), 45)


    def test_the_sign_the_local_model_cannot_write(self):
        done = st.translate_local(srt("It never stopped."), lambda texts: [" \u2047 a ne s'arrête pas."])
        self.assertEqual(words(done), [["Ça ne s'arrête pas."]])


class Checked(unittest.TestCase):
    source = srt(*(f"Line{n} says hello{n}." for n in range(300)))
    wanted = [[f"fr Line{n} says hello{n}."] for n in range(300)]

    def once(self, fault):
        """A model that makes one mistake, the first time it sees line 7."""
        state = {"left": 1, "calls": 0}

        def ask(prompt, count):
            rows = good(prompt, count)
            state["calls"] += 1
            if state["left"] and any(n == "7" for n, *_ in rows):
                state["left"] = 0
                rows = fault(rows)
            return sent(rows)
        done, lost = st.translate_checked(self.source, ask, "Title")
        self.assertEqual((lost, words(done)), (0, self.wanted))
        self.assertGreater(state["calls"], 3)

    def test_everything_moved_up_by_one(self):
        self.once(lambda rows: rows[:7] + [(n, *after[1:]) for (n, *_), after in zip(rows[7:], rows[8:])])

    def test_two_lines_merged(self):
        self.once(lambda rows: rows[:7] + [(rows[7][0], rows[7][1], "both lines in one")] + rows[9:])

    def test_half_an_answer(self):
        self.once(lambda rows: rows[:40])

    def test_chatter_and_invented_lines(self):
        def ask(prompt, count):
            return "Here you go!\n" + sent([*good(prompt, count), ("9999", "Line9999 says", "invented")]) + "\nEnjoy!"
        done, lost = st.translate_checked(self.source, ask)
        self.assertEqual((lost, words(done)), (0, self.wanted))

    def test_a_few_stubborn_lines_are_counted_and_a_useless_answer_is_refused(self):
        done, lost = st.translate_checked(self.source, lambda p, n: sent(r for r in good(p, n) if r[0] != "7"))
        self.assertEqual((lost, words(done)[7]), (1, ["Line7 says hello7."]))
        with self.assertRaises(ValueError):
            st.translate_checked(self.source, lambda p, n: "Sorry, I can't.")

    def test_the_backup_takes_over_and_says_so(self):
        for failure in (lambda p, n: "Sorry.", mock.Mock(side_effect=subprocess.CalledProcessError(1, "claude"))):
            text, how = st.translate(self.source, failure, spare=upper)
            self.assertEqual((how, words(text)[0]), ("by the local model", ["LINE0 SAYS HELLO0."]))
            with self.assertRaises(ValueError):
                st.translate(self.source, failure)


class Attacks(unittest.TestCase):
    """Each of these fooled an earlier version. Found by Codex on 1 January 2027."""

    def test_lines_that_start_alike(self):
        source, calls = srt("I want tea.", "I want coffee.", "I want water."), []

        def ask(prompt, count):
            rows = good(prompt, count)
            calls.append(count)
            if len(calls) == 1:  # the last two move up by one
                rows = [rows[0]] + [(n, *after[1:]) for (n, *_), after in zip(rows[1:], rows[2:])]
            return sent(rows)
        done, lost = st.translate_checked(source, ask)
        self.assertEqual(calls[0], 3)
        self.assertEqual((lost, words(done)), (0, [["fr I want tea."], ["fr I want coffee."], ["fr I want water."]]))

    def test_two_people_are_never_joined(self):
        asked = []
        st.translate_local(srt("ALICE: Stop", "BOB: I have to get to the station."), lambda texts: asked.extend(texts) or texts)
        self.assertEqual(asked, ["Stop", "I have to get to the station."])

    def test_untidy_files_lose_nothing(self):
        source = ("1\n00:00:01,000 --> 00:00:02,000\nOne. \n2\n00:00:03,000  -->  00:00:04,000\nTwo.\n \n"
                  "3\n0:00:05,5 --> 0:00:06,000\nThree.\n")
        self.assertEqual([lines for _, lines in st.parse(source)], [["One."], ["Two."], ["Three."]])
        with self.assertRaises(ValueError):
            st.parse("1\n00:00:01,000 --> 00:00:02,000\nOne.\nno number\n00:00:03,000 --> 00:00:04,000\nTwo.\n")

    def test_an_empty_answer_does_not_swallow_the_next(self):
        ask = self.answers("0|Go now|\n1|Wait here|Attends ici.", "0|Go now|Vas-y.\n1|Wait here|Attends ici.")
        done, _ = st.translate_checked(srt("Go now.", "Wait here."), ask)
        self.assertEqual(words(done), [["Vas-y."], ["Attends ici."]])

    @staticmethod
    def answers(*texts):
        left = list(texts)
        return lambda prompt, count: left.pop(0) if len(left) > 1 else left[0]

    def test_a_translation_cannot_add_a_subtitle(self):
        trap = "Oui.\r\r9\r00:00:09,000 --> 00:00:10,000\rPiège"
        with self.assertRaises(ValueError):
            st.translate_checked(srt("Yes, of course, my dear friend, whenever you want."), lambda p, n: f"0|Yes, of|{trap}")

    def test_nothing_is_written_when_a_short_file_fails(self):
        with self.assertRaises(ValueError):
            st.translate_checked(srt("One thing.", "Two things.", "Three things."), lambda p, n: "")

    def test_a_planted_link_is_not_followed(self):
        with tempfile.TemporaryDirectory() as box:
            source, result, other = Path(box, "a.srt"), Path(box, "b.srt"), Path(box, "other.txt")
            source.write_text(srt("Hello there."))
            other.write_text("mine")
            Path(box, "b.srt.part").symlink_to(other)
            with mock.patch.object(st.shutil, "which", return_value="/x/claude"), \
                    mock.patch.object(st, "ask_claude", side_effect=lambda p, *_: sent(good(p))), mock.patch("builtins.print"):
                self.assertEqual(st.main([str(source), str(result)]), 0)
            self.assertEqual(other.read_text(), "mine")
            self.assertFalse(result.is_symlink())


class SecondAttack(unittest.TestCase):
    """Found by Codex in the repaired version, the same night."""

    def test_a_timing_without_milliseconds_and_an_empty_line_lose_nothing(self):
        source = srt("One.", "Two.", "Three.").replace("00:00:08,000", "00:00:08").replace("Two.", "Two,\n\nand a half.")
        self.assertEqual(words(source), [["One."], ["Two,", "and a half."], ["Three."]])
        self.assertEqual([t for t, _ in st.parse(st.translate_local(source, upper))], [t for t, _ in st.parse(source)])
        for broken in ("00:00:8,0", "0:8"):
            with self.assertRaises(ValueError):
                st.parse(srt("One.", "Two.").replace("00:00:08,000", broken))

    def test_lines_told_apart_by_a_sign_or_by_their_end(self):
        long = "one two three four five six seven eight nine ten eleven twelve "
        for first, second in (("-5.", "5."), ("No!", "No?"), (long + "north.", long + "south.")):
            lines = [first, second, "Something else."]
            swapped = [("0", second, "b"), ("1", first, "a"), ("2", "Something else", "c")]
            right = [("0", first, "a"), ("1", second, "b"), ("2", "Something else", "c")]
            prompts = []

            def ask(prompt, count):
                prompts.append(prompt)
                asked = re.findall(r"(?m)^(\d+)\|", prompt)
                return sent(row for row in (swapped if len(prompts) == 1 else right) if row[0] in asked)
            done, lost = st.translate_checked(srt(*lines), ask)
            self.assertEqual((lost, words(done)), (0, [["a"], ["b"], ["c"]]))
            self.assertIn("copy the whole line, because another one starts the same way: 0, 1.", prompts[0])

    def test_lines_merged_again_when_asked_again(self):
        source, calls = srt(*["No!"] * 120), []

        def ask(prompt, count):
            rows = good(prompt, count)
            calls.append(len(rows))
            at = next((i for i, row in enumerate(rows) if row[0] == "7"), None)
            if at is not None and len(rows) > at + 1:  # merges 7 and 8 whenever it gets both
                rows[at:at + 2] = [("7", "No!", "Non ! Non !")]
            return sent(rows)
        done, lost = st.translate_checked(source, ask)
        self.assertEqual((lost, words(done)), (0, [["fr No!"]] * 120))
        self.assertEqual(calls, [120, 1, 1])

    def test_is_it_and_i_said_do_not_start_alike(self):
        self.assertTrue(st.belongs("- Is", "- Is it still running?", ["- Is it still running?", "- I said please."]))
        self.assertFalse(st.belongs("- It", "- It never stopped.", ["- It never stopped.", "It isn't the same page."]))

    def test_dashes_and_bars_in_a_line(self):
        done, lost = st.translate_checked(srt("- Yes, I know.\n- No.", "Director | Jane Doe", "Yes, you do."), lambda p, n: sent(good(p, n)))
        self.assertEqual(lost, 0)
        self.assertEqual(words(done)[1], ["fr Director | Jane Doe"])
        example = Path(__file__).resolve().parents[1] / "examples" / "night-shift.en.srt"
        self.assertEqual(st.translate_checked(example.read_text(), lambda p, n: sent(good(p, n)))[1], 0)

    def test_a_translation_shorter_than_its_subtitles(self):
        done = st.translate_local(srt("Thank", "you."), lambda texts: ["Merci."])
        self.assertEqual(words(done), [["Merci."], ["Merci."]])

    def test_words_spoken_over_a_song(self):
        done = st.translate_local(srt("#1 on the list.", "♪ La la ♪\n- Stop singing!", "♪ Happy birthday\nto you ♪", "# La la #"), upper)
        self.assertEqual(words(done), [["#1 ON THE LIST."], ["♪ La la ♪", "- STOP SINGING!"], ["♪ Happy birthday", "to you ♪"], ["# La la #"]])

    def test_offline_never_calls_the_ai(self):
        with tempfile.TemporaryDirectory() as box:
            source, result = Path(box, "a.srt"), Path(box, "b.srt")
            source.write_text(srt("Hello there."))
            with mock.patch.object(st, "ask_claude") as ask, mock.patch.object(st, "local_engine", return_value=upper), mock.patch("builtins.print"):
                self.assertEqual(st.main([str(source), str(result), "--local", box, "--offline"]), 0)
            ask.assert_not_called()
            self.assertEqual(words(result.read_text()), [["HELLO THERE."]])


class Command(unittest.TestCase):
    def test_the_ai_has_no_tool_and_no_project(self):
        with mock.patch.object(subprocess, "run", return_value=mock.Mock(stdout=b"0|a|b")) as run:
            st.ask_claude("0|a", "Spanish")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertIn("--safe-mode", command)
        self.assertIn("Spanish", command[-1])
        self.assertNotEqual(run.call_args.kwargs["cwd"], str(Path.cwd()))

    def test_files(self):
        with tempfile.TemporaryDirectory() as box:
            source, result = Path(box, "a.srt"), Path(box, "b.srt")
            source.write_text("\ufeff" + srt("Hello there."), encoding="utf-8")
            with mock.patch.object(st.shutil, "which", return_value="/x/claude"), \
                    mock.patch.object(st, "ask_claude", side_effect=lambda p, *_: sent(good(p))), mock.patch("builtins.print"):
                self.assertEqual(st.main([str(source), str(result)]), 0)
                with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                    st.main([str(source), str(result)])
            self.assertEqual(words(result.read_text(encoding="utf-8")), [["fr Hello there."]])


if __name__ == "__main__":
    unittest.main()
