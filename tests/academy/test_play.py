"""A whole session through injected input and output."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta

from citygate.academy.curriculum import (
    ChoiceExercise,
    FillExercise,
    Lesson,
    MatchExercise,
    OrderExercise,
    Section,
    SqlExercise,
    Unit,
    all_exercises,
    load_curriculum,
)
from citygate.academy.play import PlayKind, play
from citygate.academy.store import load_progress, progress_path
from citygate.academy.streak import visible_streak
from citygate.core.settings import Settings
from tests.academy.fakes import SECTIONS
from tests.academy.test_live import add_run

DAY_ONE = date(2026, 11, 22)


class Console:
    """Records what was shown and answers each question with a function of what was shown."""

    def __init__(self, answer):
        self.shown: list[str] = []
        self._answer = answer

    def show(self, text: str) -> None:
        self.shown.extend(text.split("\n"))

    def ask(self, prompt: str) -> str:
        return self._answer(prompt, self.shown)

    @property
    def text(self) -> str:
        return "\n".join(self.shown)


def always(reply: str) -> Console:
    return Console(lambda prompt, shown: reply)


def run_play(settings, warehouse, console, today=DAY_ONE, sections=SECTIONS):
    return play(settings, warehouse, console.ask, console.show, today, sections=sections)


# --- a bot that solves any exercise from what the terminal shows ---------------------------------


def _right_answer(exercise, prompt: str, numbered: dict[str, str], lettered: dict[str, str], body: list[str]) -> str:
    match exercise:
        case ChoiceExercise() if prompt.startswith("Your choice"):
            return numbered[exercise.options[exercise.answer]]
        case FillExercise() if prompt.startswith("Fill") and exercise.code in body:
            return exercise.accepted[0]
        case OrderExercise() if prompt.startswith("Put"):
            return " ".join(numbered[line] for line in exercise.lines)
        case MatchExercise() if prompt.startswith("Match"):
            return " ".join(f"{numbered[left]}{lettered[right]}" for left, right in exercise.pairs)
        case SqlExercise() if prompt.startswith("SQL"):
            return exercise.gold_sql
    raise KeyError(exercise.id)


def solve(shown: list[str], prompt: str, catalogue: list) -> str:
    """Find the exercise on screen in the catalogue and type its right answer, following the documented protocol."""
    start = len(shown) - 1 - shown[::-1].index("")
    block = shown[start + 1 :]
    question, body = block[0], block[1:]
    numbered = {m.group(2): m.group(1) for line in body if (m := re.match(r"\s+(\d+)\. (.*)", line))}
    lettered = {m.group(2): m.group(1) for line in body if (m := re.match(r"\s+([a-z])\. (.*)", line))}
    for exercise in catalogue:
        if exercise.prompt != question:
            continue
        try:  # several exercises share a prompt such as "Finish the sentence."; the on-screen items tell them apart
            return _right_answer(exercise, prompt, numbered, lettered, body)
        except KeyError:
            continue
    raise AssertionError(f"no exercise for {question!r} / {prompt!r}")


# --- scripted sessions over a small course ---------------------------------------------------------


def test_a_first_session_is_the_first_lesson_and_earns_xp_streak_and_a_save(tmp_path, gold):
    settings = Settings(data_dir=tmp_path)
    console = always("1")  # option 1 is right for every fake exercise
    result = run_play(settings, gold, console)

    assert (result.kind, result.target_id, result.xp, result.passed) == (PlayKind.LESSON, "a-l1", 20, True)
    saved = load_progress(progress_path(settings), DAY_ONE)
    assert saved == result.progress
    assert saved.xp == 20
    assert saved.lessons["a-l1"].completions == 1
    assert visible_streak(saved.streak, DAY_ONE) == 1
    assert "Level 1" in console.text
    assert "Streak 1" in console.text
    assert "Today 20/30 XP" in console.text


def test_the_streak_grows_across_days_and_the_warmup_comes_first_when_due(tmp_path, gold):
    settings = Settings(data_dir=tmp_path)
    run_play(settings, gold, always("1"), DAY_ONE)
    day_two = DAY_ONE + timedelta(days=1)

    warmup = run_play(settings, gold, always("1"), day_two)
    assert warmup.kind is PlayKind.WARMUP
    assert warmup.passed
    assert warmup.progress.streak.count == 2

    lesson = run_play(settings, gold, always("1"), day_two)  # the warm-up is done for the day
    assert (lesson.kind, lesson.target_id) == (PlayKind.LESSON, "a-l2")
    assert lesson.progress.streak.count == 2  # the second session of a day adds no streak day
    assert lesson.progress.xp_by_day[day_two] == warmup.xp + lesson.xp


def test_a_missed_exercise_comes_back_once_and_costs_xp(tmp_path, gold):
    console = always("2")  # every answer is wrong, twice
    result = run_play(Settings(data_dir=tmp_path), gold, console)
    assert result.xp == 10  # five first-try mistakes
    assert console.text.count("Once more:") == 5
    assert "Not quite. The answer:" in console.text


def test_unreadable_answers_count_as_wrong_without_crashing(tmp_path, gold):
    for number, reply in enumerate(("", "banana", "0", "99", "-1", "1 2", "²")):
        settings = Settings(data_dir=tmp_path / str(number))  # a fresh learner for each reply
        result = run_play(settings, gold, always(reply))
        assert result.passed
        assert result.xp == 10


def test_the_course_cannot_get_stuck_after_a_section(tmp_path, gold):
    """Lessons, then the checkpoint, then the next section's first lesson, with the warm-up done once a day."""
    settings = Settings(data_dir=tmp_path)
    kinds = [(run_play(settings, gold, always("1")).kind) for _ in range(6)]
    assert kinds == [
        PlayKind.LESSON, PlayKind.WARMUP, PlayKind.LESSON, PlayKind.LESSON, PlayKind.CHECKPOINT, PlayKind.LESSON,
    ]
    progress = load_progress(progress_path(settings), DAY_ONE)
    assert progress.passed_checkpoints == ("a",)
    assert set(progress.lessons) == {"a-l1", "a-l2", "a-l3", "b-l1"}


def test_a_failed_checkpoint_can_be_retried_the_same_day(tmp_path, gold):
    settings = Settings(data_dir=tmp_path)
    for _ in range(4):  # lesson, warm-up, lesson, lesson
        run_play(settings, gold, always("1"))
    failed = run_play(settings, gold, always("2"))
    assert (failed.kind, failed.passed, failed.xp) == (PlayKind.CHECKPOINT, False, 0)
    assert failed.progress.passed_checkpoints == ()
    retry = run_play(settings, gold, always("1"))
    assert (retry.kind, retry.passed) == (PlayKind.CHECKPOINT, True)


def test_practice_is_offered_when_a_concept_is_fading_and_nothing_else_is_left(tmp_path, gold):
    settings = Settings(data_dir=tmp_path)
    lesson = SECTIONS[0].units[0].lessons[0]
    one_lesson = [Section(id="s", order=1, title="s", blurb="", units=(Unit(id="u", title="u", lessons=(lesson,)),))]
    for _ in range(3):  # the lesson, the warm-up, the checkpoint
        run_play(settings, gold, always("1"), sections=one_lesson)
    next_day = DAY_ONE + timedelta(days=1)
    run_play(settings, gold, always("2"), next_day, sections=one_lesson)  # a failed warm-up weakens every concept

    practice = run_play(settings, gold, always("1"), next_day, sections=one_lesson)
    assert (practice.kind, practice.xp) == (PlayKind.PRACTICE, 5)


def test_a_finished_course_with_nothing_fading_says_so(tmp_path, gold):
    settings = Settings(data_dir=tmp_path)
    lesson = SECTIONS[0].units[0].lessons[0]
    one_lesson = [Section(id="s", order=1, title="s", blurb="", units=(Unit(id="u", title="u", lessons=(lesson,)),))]
    for _ in range(3):  # the lesson, the warm-up, the checkpoint: every concept is now well above the review bar
        run_play(settings, gold, always("1"), sections=one_lesson)
    console = always("1")
    result = run_play(settings, gold, console, sections=one_lesson)
    assert result.kind is PlayKind.NOTHING
    assert "Come back tomorrow" in console.text
    assert result.progress == load_progress(progress_path(settings), DAY_ONE)


# --- every exercise type, through the documented input protocol ----------------------------------------


def test_each_exercise_type_is_answered_through_the_terminal_protocol(tmp_path, gold):
    base = {"explain": "because", "concepts": ("x",)}
    exercises = (
        ChoiceExercise(type="choice", id="e1", prompt="Pick", options=("no", "yes", "maybe"), answer=1, **base),
        FillExercise(type="fill", id="e2", prompt="Fill it", code="2 + 2 = ___", accepted=("4",), **base),
        OrderExercise(type="order", id="e3", prompt="Order it", lines=("one", "two", "three", "four"), **base),
        MatchExercise(type="match", id="e4", prompt="Match it", pairs=(("1", "a"), ("2", "b"), ("3", "c")), **base),
        SqlExercise(type="sql", id="e5", prompt="Count assets", gold_sql="SELECT count(*) AS n FROM dim_asset", **base),
    )
    course = [Section(id="s", order=1, title="s", blurb="", units=(Unit(id="u", title="u", lessons=(
        Lesson(id="s-l1", title="L", teach=("Teaching text.",), exercises=exercises),)),))]
    console = Console(lambda prompt, shown: solve(shown, prompt, list(exercises)))
    result = run_play(Settings(data_dir=tmp_path), gold, console, sections=course)

    assert (result.kind, result.xp) == (PlayKind.LESSON, 20)  # five right first time
    assert "Lesson: L" in console.text
    assert "Teaching text." in console.text
    assert console.text.count("Correct.") == 5
    assert "Once more:" not in console.text


def test_a_wrong_sql_answer_shows_the_gold_query(tmp_path, gold):
    sql = SqlExercise(type="sql", id="e1", prompt="Count assets", explain="because", concepts=("x",),
                      gold_sql="SELECT count(*) AS n FROM dim_asset")
    course = [Section(id="s", order=1, title="s", blurb="", units=(Unit(id="u", title="u", lessons=(
        Lesson(id="s-l1", title="L", teach=("t",), exercises=(sql,)),)),))]
    console = always("DROP TABLE dim_asset")
    result = run_play(Settings(data_dir=tmp_path), gold, console, sections=course)
    assert result.xp == 15  # one first-try mistake
    assert "SELECT count(*) AS n FROM dim_asset" in console.text
    assert gold.has_table("dim_asset")


def test_a_live_question_appears_when_the_run_tables_exist_and_is_skipped_otherwise(tmp_path, real_gold):


    live_course = load_curriculum()[2:3]  # supply, whose first lesson has no live exercise; use lesson 2
    lesson = live_course[0].units[0].lessons[1]
    section = Section(id="s", order=1, title="s", blurb="", units=(Unit(id="u", title="u", lessons=(lesson,)),))

    without = always("1")
    run_play(Settings(data_dir=tmp_path / "a"), real_gold, without, sections=[section])
    assert "lowest expected cost over the weather scenarios" not in without.text

    real_gold.execute(
        "CREATE TABLE IF NOT EXISTS runs (run_id VARCHAR, graph VARCHAR, variables_json VARCHAR,"
        " started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, status VARCHAR)"
    )
    add_run(real_gold, "r1", datetime(2026, 2, 1, tzinfo=UTC), peak=5, strategy="optimised", model="gbm", offer="O3",
            derates={"A": (0.2, "flood"), "B": (0.1, "none")})
    with_run = always("1")
    run_play(Settings(data_dir=tmp_path / "b"), real_gold, with_run, sections=[section])
    assert "lowest expected cost over the weather scenarios" in with_run.text


# --- the whole shipped course -----------------------------------------------------------------------


def test_the_whole_course_can_be_played_and_graded_end_to_end(tmp_path, gold):
    """A bot that knows every right answer finishes all seven sections, passing each checkpoint."""
    settings = Settings(data_dir=tmp_path)
    sections = load_curriculum()
    catalogue = [e for e in all_exercises(sections) if e.type != "live"]
    day = DAY_ONE
    kinds: list[PlayKind] = []

    def finished() -> bool:
        return len(load_progress(progress_path(settings), day).passed_checkpoints) == len(sections)

    for _ in range(60):
        # Two sessions a day: the warm-up opens each new day, then the next lesson or checkpoint.
        for _ in range(2):
            console = Console(lambda prompt, shown: solve(shown, prompt, catalogue))
            result = play(settings, gold, console.ask, console.show, day)
            kinds.append(result.kind)
            assert result.passed
            if finished():
                break
        if finished():
            break
        day += timedelta(days=1)
    else:
        raise AssertionError("the course did not finish in 60 days")

    progress = load_progress(progress_path(settings), day)
    assert progress.passed_checkpoints == tuple(s.id for s in sections)
    assert len(progress.lessons) == 21
    assert kinds.count(PlayKind.LESSON) == 21
    assert kinds.count(PlayKind.CHECKPOINT) == 7
    assert PlayKind.WARMUP in kinds
    assert progress.xp > 600
