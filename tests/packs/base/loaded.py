from mbench.packs.spec import LoadedInitStep, LoadedIntentStep, LoadedMutateStep


def loaded_init_step(step: LoadedIntentStep) -> LoadedInitStep:
    """The loaded step, which the test knows is an INIT step."""

    assert isinstance(step, LoadedInitStep)

    return step


def loaded_mutate_step(step: LoadedIntentStep) -> LoadedMutateStep:
    """The loaded step, which the test knows is a MUTATE step."""

    assert isinstance(step, LoadedMutateStep)

    return step
