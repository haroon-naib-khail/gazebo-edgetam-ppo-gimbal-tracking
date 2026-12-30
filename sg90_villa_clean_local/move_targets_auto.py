#!/usr/bin/env python3
"""Animate 5 balloons and 2 toy quadcopters in the existing Gazebo villa world.

Auto-started by run_villa.sh after running install_auto_targets.py.
Does NOT publish any camera yaw or pitch command.
"""
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

import json
import math
import pathlib
import time

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean

SERVICE = '/world/gimbal_world/set_pose_vector'
RATE_HZ = 12.0
STATUS_FILE = pathlib.Path(__file__).with_name('target_positions.json')

# (x, y, z, phase) measured in metres in villa_world.sdf's frame.
# All balloons move well above the lawn and with a visibly larger travel range.
BALLOONS = {
    'balloon_red':    (-5.50, 15.20, 3.55, 0.0),
    'balloon_blue':   (-2.90, 13.80, 3.80, 1.25),
    'balloon_yellow': ( 0.00, 14.40, 3.60, 2.40),
    'balloon_green':  ( 3.10, 15.00, 3.95, 3.80),
    'balloon_purple': ( 5.80, 13.70, 3.70, 5.05),
}


def poses_at(t):
    out = {}
    for i, (name, (x, y, z, phase)) in enumerate(BALLOONS.items()):
        # Different speeds / phases so targets cross and change altitude independently.
        w = 0.31 + i * 0.031
        px = x + 1.25 * math.sin(w*t + phase) + 0.55 * math.sin(0.64*t + phase*.65)
        py = y + 1.15 * math.cos((w + .055)*t + phase*.89)
        pz = z + 1.15 * math.sin((.47 + .027*i)*t + phase*.75)
        # Keep balloons safely above the grass even at the bottom of their cycles.
        pz = max(2.05, min(5.3, pz))
        out[name] = (px, py, pz, 0.0)

    # Smooth flight patterns in the courtyard. These are visual target props,
    # not a physical flight / motor dynamics simulation.
    a = .37*t
    x1 = -2.65 + 2.8*math.cos(a)
    y1 = 11.7 + 1.65*math.sin(a)
    z1 = 4.05 + 1.00*math.sin(.53*t + .5)
    vx1 = -2.8*.37*math.sin(a)
    vy1 = 1.65*.37*math.cos(a)
    out['quadcopter_orange'] = (x1, y1, z1, math.atan2(vy1,vx1))

    b = -.28*t + 1.9
    x2 = 3.5 + 2.35*math.cos(b)
    y2 = 13.0 + 1.9*math.sin(b)
    z2 = 3.15 + .85*math.sin(.61*t + 1.3)
    vx2 = -2.35*(-.28)*math.sin(b)
    vy2 = 1.9*(-.28)*math.cos(b)
    out['quadcopter_cyan'] = (x2, y2, z2, math.atan2(vy2,vx2))
    return out


def pose_request(positions):
    req = Pose_V()
    for name, (x, y, z, yaw) in positions.items():
        pose = req.pose.add()
        pose.name = name
        pose.position.x, pose.position.y, pose.position.z = x, y, z
        pose.orientation.z = math.sin(yaw/2)
        pose.orientation.w = math.cos(yaw/2)
    return req


def publish_state(positions, now):
    payload = {
        'timestamp': time.time(),
        'sim_motion_seconds': round(now, 3),
        'targets': {k: {'x': round(v[0], 3), 'y': round(v[1], 3),
                        'z': round(v[2], 3), 'yaw': round(v[3], 3)}
                    for k,v in positions.items()},
    }
    temporary = STATUS_FILE.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(STATUS_FILE)


def main():
    node = Node()
    print('[Targets] Waiting for Gazebo gimbal_world ...', flush=True)
    # Delay until the service and all target models are loaded.
    initial = pose_request(poses_at(0.0))
    for attempt in range(90):
        try:
            ok, answer = node.request(SERVICE, initial, Pose_V, Boolean, 700)
            if ok and answer.data:
                break
        except Exception:
            pass
        time.sleep(0.8)
    else:
        raise SystemExit('[Targets] Could not connect to set_pose_vector. '
                         'Check that villa_world.sdf loads all seven target models.')

    print('[Targets] 5 balloons + 2 quadcopters moving automatically at 12 Hz.', flush=True)
    start = time.monotonic()
    next_tick = start
    last_status = start
    failures = 0
    try:
        while True:
            now = time.monotonic()
            t = now - start
            positions = poses_at(t)
            try:
                ok, answer = node.request(SERVICE, pose_request(positions),
                                          Pose_V, Boolean, 650)
                delivered = ok and answer.data
            except Exception:
                delivered = False
            if delivered:
                failures = 0
            else:
                failures += 1
                if failures >= 12:
                    raise RuntimeError('[Targets] Gazebo stopped accepting pose updates')
            if now - last_status >= .5:
                publish_state(positions, t)
                last_status = now
            next_tick += 1.0/RATE_HZ
            time.sleep(max(0, next_tick-time.monotonic()))
            if next_tick < time.monotonic()-.5:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print('[Targets] Stopped.', flush=True)


if __name__ == '__main__':
    main()
