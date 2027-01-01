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


def good(prompt):
    return [(n, " ".join(t.split()[:2]), f"fr {t}") for n, t in re.findall(r"(?m)^(\d+)\|(.*)$", prompt)]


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

        def ask(prompt):
            rows = good(prompt)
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
        def ask(prompt):
            return "Here you go!\n" + sent([*good(prompt), ("9999", "Line9999 says", "invented")]) + "\nEnjoy!"
        done, lost = st.translate_checked(self.source, ask)
        self.assertEqual((lost, words(done)), (0, self.wanted))

    def test_a_few_stubborn_lines_are_counted_and_a_useless_answer_is_refused(self):
        done, lost = st.translate_checked(self.source, lambda p: sent(r for r in good(p) if r[0] != "7"))
        self.assertEqual((lost, words(done)[7]), (1, ["Line7 says hello7."]))
        with self.assertRaises(ValueError):
            st.translate_checked(self.source, lambda p: "Sorry, I can't.")

    def test_the_backup_takes_over_and_says_so(self):
        for failure in (lambda p: "Sorry.", mock.Mock(side_effect=subprocess.CalledProcessError(1, "claude"))):
            text, how = st.translate(self.source, failure, spare=upper)
            self.assertEqual((how, words(text)[0]), ("by the local model", ["LINE0 SAYS HELLO0."]))
            with self.assertRaises(ValueError):
                st.translate(self.source, failure)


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
