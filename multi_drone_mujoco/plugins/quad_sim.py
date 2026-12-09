"""Simulate the high_perf_drone quad: initial state + constant command + duration -> trajectory.

State  x = [pos(3, world), quat(4, wxyz), vel(3, world), omega(3, body)]  (13,)
Command (held constant for `duration`): rotor thrusts [T1, T2, T3, T4] [N]
"""
import numpy as np
import mujoco

from multi_drone_mujoco.envs.base_aviary import BaseAviary
from multi_drone_mujoco.utils.enums import DroneModel, Physics


class QuadSim:
    def __init__(self, sim_freq: int = 500, clip: bool = True):
        self.env = BaseAviary(drone_model=DroneModel.HIGH_PERF_DRONE, physics=Physics.MJC,
                              sim_freq=sim_freq, ctrl_freq=sim_freq,
                              initial_xyzs=np.array([[0, 0, 1.0]]))
        self.env.reset()
        self.dt = self.env.SIM_TIMESTEP
        self.clip = clip

    def _to_rpm(self, command):
        e = self.env
        c = np.asarray(command, float)
        if self.clip:
            c = np.clip(c, 0.0, e.KF * e.MAX_RPM ** 2)
        return np.sqrt(np.maximum(c, 0.0) / e.KF)

    def set_state(self, x):
        x = np.asarray(x, float)
        e = self.env
        q = x[3:7] / np.linalg.norm(x[3:7])
        e.data.qpos[0:3], e.data.qpos[3:7] = x[0:3], q
        e.data.qvel[0:3], e.data.qvel[3:6] = x[7:10], x[10:13]  # free joint: body-frame omega
        mujoco.mj_forward(e.model, e.data)
        e._updateAndStoreKinematicInformation()

    def get_state(self):
        d = self.env.data
        return np.concatenate([d.qpos[0:3], d.qpos[3:7], d.qvel[0:3], d.qvel[3:6]])

    def run(self, x0, command, duration, return_traj=False):
        """Return final state (13,), or (times, states) if return_traj."""
        e = self.env
        rpm = self._to_rpm(command)
        self.set_state(x0)
        n = int(round(duration / self.dt))
        traj = [self.get_state()]
        for _ in range(n):
            e._physics(rpm, 0)
            mujoco.mj_step(e.model, e.data)
            e.data.xfrc_applied[:] = 0
            traj.append(self.get_state())
        if return_traj:
            return np.arange(n + 1) * self.dt, np.array(traj)
        return traj[-1]


def simulate(x0, command, duration, sim_freq=500, return_traj=False):
    """One-shot helper around QuadSim."""
    return QuadSim(sim_freq).run(x0, command, duration, return_traj)
