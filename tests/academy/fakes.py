"""Small hand-built courses for the engine tests, so they do not depend on the real curriculum."""

from __future__ import annotations

from citygate.academy.curriculum import ChoiceExercise, Lesson, Section, Unit


def choice(exercise_id: str, concept: str = "c") -> ChoiceExercise:
    return ChoiceExercise(
        type="choice", id=exercise_id, prompt="p", explain="e", concepts=(concept,), options=("a", "b"), answer=0
    )


def fake_section(section_id: str, order: int) -> Section:
    """Two units, three lessons, five exercises each with its own concept tag."""

    def lesson(n: int) -> Lesson:
        exercises = tuple(choice(f"{section_id}-l{n}-e{e}", f"{section_id}-c{e}") for e in range(1, 6))
        return Lesson(id=f"{section_id}-l{n}", title=f"L{n}", teach=("t",), exercises=exercises)

    units = (
        Unit(id=f"{section_id}-u1", title="u1", lessons=(lesson(1), lesson(2))),
        Unit(id=f"{section_id}-u2", title="u2", lessons=(lesson(3),)),
    )
    return Section(id=section_id, order=order, title=section_id, blurb="", units=units)


SECTIONS = [fake_section("a", 1), fake_section("b", 2)]
