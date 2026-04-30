"""Future hardware extension points for Baybot.

Baybot Brain v0 is simulation-only. Hardware support is intentionally kept out
of dependencies so beginners can run the learning loop on a normal computer.

RoboClaw support may be added in a future hardware version, but v0 must not
import RoboClaw, install hardware drivers, or require a motor controller.
"""

from __future__ import annotations


class MotorControllerInterface:
    """Common shape for simulated or real motor controllers."""

    def set_motor_speeds(self, left_speed: float, right_speed: float) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


class SimulatedMotorController(MotorControllerInterface):
    """Placeholder adapter for future continuous wheel-speed simulation."""

    def __init__(self, robot) -> None:
        self.robot = robot

    def set_motor_speeds(self, left_speed: float, right_speed: float) -> None:
        # TODO: future continuous differential-drive simulation.
        pass

    def stop(self) -> None:
        pass


class RoboClawMotorController(MotorControllerInterface):
    """
    Future hardware adapter.

    Intended for physical Baybot motor control using RoboClaw-compatible
    hardware/libraries. Not implemented in v0 because v0 is simulation-only.
    A future adapter should implement MotorControllerInterface.
    """

    pass
