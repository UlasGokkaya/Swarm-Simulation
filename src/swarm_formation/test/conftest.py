"""Pytest configuration for swarm_formation unit tests."""

# Launch tests (*.launch.py) are executed via `launch_test` directly because
# launch_testing's pytest hook fails on two-dot filenames under newer colcon-core.
collect_ignore_glob = ["*.launch.py"]
