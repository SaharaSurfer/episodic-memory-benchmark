from mbench.packs.spec import LoadedEventStep, LoadedIntentStep


def loaded_event_step(step: LoadedIntentStep) -> LoadedEventStep:
    """The loaded step, which the test knows is an event step."""

    assert isinstance(step, LoadedEventStep)

    return step
