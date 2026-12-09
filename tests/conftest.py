"""Shared test setup: every test runs in double precision."""

import jax

jax.config.update("jax_enable_x64", True)
