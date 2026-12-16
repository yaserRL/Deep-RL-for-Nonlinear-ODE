from gymnasium.envs.registration import make, pprint_registry, register, registry, spec


# Classic
# ----------------------------------------

register(
    id="SNLSOpt-v0",
    entry_point="rl4ode.envs.snls.SNLSOptEnv                                                                                                            ",
)
