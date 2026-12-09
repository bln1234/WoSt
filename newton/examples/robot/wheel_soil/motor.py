# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""DC motor electrical model and synchronous MATLAB thermal connection."""

import json
import math
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np


class Motor:
    """Equivalent 48 V DC motor and 50:1 gearbox; illustrative parameters.

    The voltage command includes a current limiter. Back EMF, winding
    inductance, temperature-dependent copper resistance and mechanical loss
    torques are included. This is not a calibrated Polaris motor model.
    """

    def __init__(self, target_rpm=35.0):
        self.target = target_rpm * 2 * math.pi / 60
        self.current = 0.0
        self.temperature = np.full(5, 293.15)
        self.heat = np.zeros(5)
        self.energy_heat = np.zeros(5)
        self.energy_bus = 0.0
        self.voltage = 0.0
        self.power_bus = 0.0
        self.torque = 0.0
        self.gear = 50.0
        self.kt = 0.14
        self.resistance = 0.35

    def step(self, omega, time, dt):
        motor_speed = omega * self.gear
        self.resistance = 0.35 * (1 + 0.00393 * (self.temperature[0] - 293.15))
        # Soft-start wheel speed demand after the 0.5 s settling interval.
        demand = self.target * np.clip((time - 0.5) / 1.0, 0, 1)
        requested_current = float(np.clip(45 * (demand - omega), -80, 80)) if time >= 0.5 else 0.0
        emf = self.kt * motor_speed
        self.voltage = float(np.clip(emf + self.resistance * requested_current, -48, 48))
        decay = math.exp(-self.resistance * dt / 0.003)
        old = self.current
        equilibrium = (self.voltage - emf) / self.resistance
        self.current = equilibrium + (old - equilibrium) * decay
        # Exact step averages for the constant-voltage/R/back-EMF RL solution.
        a = old - equilibrium
        average_i = equilibrium + a * (1 - decay) * 0.003 / (self.resistance * dt)
        average_i2 = equilibrium**2 + 2 * equilibrium * a * (1 - decay) * 0.003 / (self.resistance * dt)
        average_i2 += a * a * (1 - decay * decay) * 0.003 / (2 * self.resistance * dt)
        torque_em = self.kt * average_i * self.gear
        torque_iron = 0.00004 * motor_speed * self.gear
        torque_bearing = 0.15 * math.tanh(omega / 0.1)
        # Dissipative gearbox torque: valid in motoring and regenerative quadrants.
        torque_gear = 0.12 * abs(torque_em) * math.tanh(omega / 0.1)
        self.torque = torque_em - torque_iron - torque_bearing - torque_gear
        copper = self.resistance * max(average_i2, 0)
        iron = torque_iron * omega
        gearbox = (torque_bearing + torque_gear) * omega
        driver = 0.015 * max(average_i2, 0) + 0.5 if time >= 0.5 else 0.0
        self.heat = np.array([copper, iron, 0.0, gearbox, driver])
        self.power_bus = self.voltage * average_i + driver
        self.energy_bus += self.power_bus * dt
        self.energy_heat += self.heat * dt
        return self.torque


class ThermalMatlab:
    """Own a MATLAB process and exchange newline JSON on localhost.

    No Python thermal fallback: a failed MATLAB connection aborts the run.
    """

    def __init__(
        self,
        folder,
        output,
        executable=None,
        environment="vacuum",
        radiator_temperature=293.15,
        *,
        server_function="wheel_soil_server",
        motor_count=1,
    ):
        self.motor_count = motor_count
        self.process = None
        self.connection = None
        self.stream = None
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(180)
        port = self.listener.getsockname()[1]
        executable = executable or shutil.which("matlab") or r"D:\MATLAB\R2025a\bin\matlab.exe"
        if not Path(executable).is_file():
            self.listener.close()
            raise FileNotFoundError("MATLAB executable not found; pass --matlab-executable PATH")

        def quote(value):
            return str(value).replace("'", "''")

        batch = (
            f"addpath('{quote(folder)}'); {server_function}({port}, "
            f"'{quote(output)}', '{environment}', {radiator_temperature});"
        )
        self.log = open(Path(output) / "matlab_console.log", "w", encoding="utf-8")
        self.process = subprocess.Popen([executable, "-batch", batch], stdout=self.log, stderr=subprocess.STDOUT)
        try:
            print("Waiting for MATLAB thermal server (first startup can take a minute)...", flush=True)
            self.connection, _ = self.listener.accept()
            self.connection.settimeout(60)
            self.stream = self.connection.makefile("rwb")
            hello = json.loads(self.stream.readline())
            if hello.get("status") != "ready":
                raise RuntimeError(f"MATLAB handshake failed: {hello}")
        except BaseException:
            self.close(force=True)
            raise
        finally:
            self.listener.close()

    def step(self, dt, heat):
        message = json.dumps({"dt": dt, "heat": np.asarray(heat, dtype=float).ravel().tolist()}) + "\n"
        self.stream.write(message.encode())
        self.stream.flush()
        line = self.stream.readline()
        if not line:
            raise RuntimeError("MATLAB disconnected; see matlab_console.log")
        response = json.loads(line)
        if "temperature" not in response:
            raise RuntimeError(f"MATLAB thermal error: {response}")
        shape = (5,) if self.motor_count == 1 else (self.motor_count, 5)
        values = np.asarray(response["temperature"], dtype=float).reshape(shape)
        if not np.isfinite(values).all():
            raise RuntimeError("MATLAB returned a nonfinite temperature")
        self.last_response = response
        return values

    def close(self, force=False):
        error = None
        try:
            if self.stream and not force:
                self.stream.write(b'{"stop":true}\n')
                self.stream.flush()
                response = self.stream.readline()
                if not response or json.loads(response).get("status") != "saved":
                    raise RuntimeError("MATLAB did not confirm saving its results")
        except Exception as exc:
            error = exc
            force = True
        finally:
            if self.stream:
                self.stream.close()
                self.stream = None
            if self.connection:
                self.connection.close()
                self.connection = None
            if self.process:
                if force and self.process.poll() is None:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                if self.process.returncode and not force:
                    error = RuntimeError("MATLAB exited with an error; see matlab_console.log")
            self.log.close()
        if error:
            raise error
