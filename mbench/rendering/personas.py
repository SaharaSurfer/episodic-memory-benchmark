from mbench.core.records.seeds import Label, fork_stream
from mbench.packs.spec import Draw, LoadedPack, Persona, Speaker


def session_personas(
    pack: LoadedPack, scenario_seed: int, session: int
) -> dict[str, Persona]:
    """Each speaker's persona in the session, by the speaker's id."""

    return {
        speaker.id: _drawn_persona(speaker, scenario_seed, session)
        for speaker in pack.speakers.values()
    }


def _drawn_persona(
    speaker: Speaker, scenario_seed: int, session: int
) -> Persona:
    """The speaker's persona: one uniform choice from its pool."""

    # A stream of its own per speaker, so a pool's size never shifts
    # another speaker's draw; one drawn per scenario leaves the session out,
    # so it draws the same persona in every session.
    labels: tuple[Label, ...] = ("persona", speaker.id)
    if speaker.draw is Draw.PER_SESSION:
        labels = (*labels, session)

    return fork_stream(scenario_seed, *labels).choice(speaker.personas)
