"""ROS2 controller for the Inspire RH56F1 hands mounted on OpenArm.

Duck-typed device contract expected by ``CaptureSession``:
``start(save_path)`` / ``stop()`` / ``end()`` / ``move(action)`` / ``get_data()``
/ ``is_error()`` -- the same shape as
``paradex/io/robot_controller/inspire_f1_state_receiver.py``.

Topics
------
Command : ``/{left,right}_hand/position_controller/commands``
          (``std_msgs/Float64MultiArray``), **6 values ordered**
          ``[thumb_1, thumb_2, index_1, middle_1, ring_1, little_1]``.
State   : ``/{left,right}_hand/joint_states`` (``sensor_msgs/JointState``),
          reordered by ``msg.name``, never by index.

The pre-existing standalone publisher
``paradex/io/robot_controller/openarm_f1_xsens_standalone.py:191-205`` uses the
**other** namespace, ``/{left,right}/position_controller/commands`` (no
``_hand``), and reverses a ``[little, ring, middle, index, thumb_1, thumb_2]``
retargetor output into the published order (its inline comment claims the output
starts with ``thumb_1`` while the code actually emits ``thumb_2`` first -- the
comment is wrong).  Both the topic template and the input ordering are therefore
constructor arguments here; the default is the ``_hand`` namespace and the
canonical ``[thumb_1, thumb_2, index, middle, ring, little]`` order.  **Confirm
the real driver namespace on the rig before a first run** and pass
``command_topic_template="/{side}/position_controller/commands"`` if it turns out
to be the flat one.

``rclpy`` is imported lazily and only from :class:`RclpyBackend`, so this module
imports, runs and is testable on a machine without ROS.  Inject
:class:`FakeRosBackend` (or any object with the same four methods) to exercise it
offline.
"""

import os
import time
from threading import Event, Lock, Thread
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from paradex.retargetor.openarm_hand import (
    ACTUATED_JOINTS,
    COMMAND_ORDER,
    JOINT_LIMITS,
    LEGACY_XSENS_ORDER,  # re-exported: the legacy input ordering, see the docstring
    MAX_JOINT_VELOCITY,
    MODEL_JOINTS,
    command_from_q6,
    contract_rh56f1,
    expand_rh56f1,
    model_joint_names,
)

DEFAULT_COMMAND_TOPIC_TEMPLATE = "/{side}_hand/position_controller/commands"
DEFAULT_JOINT_STATE_TOPIC_TEMPLATE = "/{side}_hand/joint_states"
# The namespace used by openarm_f1_xsens_standalone.py; keep it reachable.
FLAT_COMMAND_TOPIC_TEMPLATE = "/{side}/position_controller/commands"
FLAT_JOINT_STATE_TOPIC_TEMPLATE = "/{side}/joint_states"


class RosBackend:
    """Minimal ROS surface this controller needs.

    Any object implementing these four methods can be injected.  Keeping the
    surface this small is what makes the unit testable without ROS installed.
    """

    def start(self, node_name):
        raise NotImplementedError

    def create_command_publisher(self, topic):
        """Return ``publish(values: Sequence[float]) -> None``."""
        raise NotImplementedError

    def create_joint_state_subscription(self, topic, callback):
        """``callback(names: Sequence[str], positions: Sequence[float])``."""
        raise NotImplementedError

    def shutdown(self):
        raise NotImplementedError


class RclpyBackend(RosBackend):
    """Real backend.  ``rclpy`` is imported inside :meth:`start`, never at import."""

    def __init__(self, qos=50):
        self.qos = int(qos)
        self.node = None
        self._rclpy = None
        self._float_msg = None
        self._joint_state_msg = None
        self._executor = None
        self._spin_thread = None
        self._owns_rclpy = False
        self._error = Event()

    def start(self, node_name):
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Float64MultiArray
        except ImportError as exc:
            raise RuntimeError(
                "OpenArm hand control requires ROS 2 and the openarm workspace. "
                "Source the ROS 2 setup.bash first, or inject a FakeRosBackend."
            ) from exc

        self._rclpy = rclpy
        self._float_msg = Float64MultiArray
        self._joint_state_msg = JointState
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        self.node = Node(node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._spin_thread = Thread(target=self._spin, daemon=True)
        self._spin_thread.start()

    def _spin(self):
        try:
            self._executor.spin()
        except Exception as exc:  # pragma: no cover - requires ROS
            print(f"[openarm_hand] executor spin failed: {exc}")
            self._error.set()

    def create_command_publisher(self, topic):
        publisher = self.node.create_publisher(self._float_msg, topic, self.qos)
        message_type = self._float_msg

        def publish(values):
            msg = message_type()
            msg.data = [float(value) for value in values]
            publisher.publish(msg)

        return publish

    def create_joint_state_subscription(self, topic, callback):
        def _on_message(msg):
            callback(list(msg.name), list(msg.position))

        return self.node.create_subscription(
            self._joint_state_msg, topic, _on_message, self.qos
        )

    def is_error(self):
        return self._error.is_set()

    def shutdown(self):
        if self._executor is not None:
            try:
                self._executor.remove_node(self.node)
            except Exception:
                pass
            self._executor.shutdown()
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)
            self._spin_thread = None
        if self._owns_rclpy and self._rclpy is not None:
            self._rclpy.shutdown()
            self._owns_rclpy = False


class FakeRosBackend(RosBackend):
    """In-process backend for tests and offline replay.

    Published messages are stored per topic as objects with a ``.data`` list, so
    assertions read exactly like they would against ``Float64MultiArray``.
    """

    def __init__(self):
        self.node_name = None
        self.published: Dict[str, List[SimpleNamespace]] = {}
        self.subscriptions: Dict[str, list] = {}
        self.started = False
        self.shutdown_called = False

    def start(self, node_name):
        self.node_name = node_name
        self.started = True

    def create_command_publisher(self, topic):
        self.published.setdefault(topic, [])

        def publish(values):
            self.published[topic].append(
                SimpleNamespace(data=[float(value) for value in values])
            )

        return publish

    def create_joint_state_subscription(self, topic, callback):
        self.subscriptions.setdefault(topic, []).append(callback)
        return callback

    def feed_joint_state(self, topic, names, positions):
        for callback in self.subscriptions.get(topic, []):
            callback(list(names), list(positions))

    def last_message(self, topic):
        messages = self.published.get(topic, [])
        return messages[-1] if messages else None

    def shutdown(self):
        self.shutdown_called = True


class OpenArmHandController:
    """Publish RH56F1 commands and log the hand joint states."""

    def __init__(
        self,
        hand_side="both",
        command_topic_template=DEFAULT_COMMAND_TOPIC_TEMPLATE,
        joint_state_topic_template=DEFAULT_JOINT_STATE_TOPIC_TEMPLATE,
        rate_hz=50.0,
        input_order=COMMAND_ORDER,
        output_order=COMMAND_ORDER,
        max_joint_velocity=MAX_JOINT_VELOCITY,
        backend=None,
        node_name="openarm_hand_controller",
        auto_start=True,
    ):
        self.hand_sides = self._parse_hand_sides(hand_side)
        self.command_topic_template = str(command_topic_template)
        self.joint_state_topic_template = str(joint_state_topic_template)
        self.rate_hz = float(rate_hz)
        if not np.isfinite(self.rate_hz) or self.rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be positive, got {rate_hz}")
        self.input_order = tuple(input_order)
        self.output_order = tuple(output_order)
        if sorted(self.input_order) != sorted(ACTUATED_JOINTS):
            raise ValueError(f"input_order must be a permutation of {ACTUATED_JOINTS}")
        if sorted(self.output_order) != sorted(ACTUATED_JOINTS):
            raise ValueError(f"output_order must be a permutation of {ACTUATED_JOINTS}")
        self.max_joint_velocity = float(max_joint_velocity)
        if not np.isfinite(self.max_joint_velocity) or self.max_joint_velocity <= 0.0:
            # A negative value inverts np.clip's bounds (a_min > a_max), which
            # makes every joint step *away* from its target and straight out of
            # range.  Reject it rather than trusting the clamp.
            raise ValueError(
                f"max_joint_velocity must be positive and finite, got {max_joint_velocity}"
            )

        self.backend = FakeRosBackend() if backend is None else backend
        self.node_name = str(node_name)

        self.lock = Lock()
        self.save_event = Event()
        self.error_event = Event()
        self.exit_event = Event()

        self.save_path = None
        self.data = None
        self.velocity_clamp_count = 0
        self.limit_clamp_count = 0

        self.command_topics = {
            side: self.command_topic_template.format(side=side)
            for side in self.hand_sides
        }
        self.joint_state_topics = {
            side: self.joint_state_topic_template.format(side=side)
            for side in self.hand_sides
        }
        self.model_joint_index = {
            side: {
                name: index
                for index, name in enumerate(model_joint_names(side))
            }
            for side in self.hand_sides
        }

        self.setpoint = {
            side: np.zeros(len(ACTUATED_JOINTS), dtype=np.float64)
            for side in self.hand_sides
        }
        self.published_command = {
            side: np.zeros(len(ACTUATED_JOINTS), dtype=np.float64)
            for side in self.hand_sides
        }
        self.latest = {
            side: {
                "qpos": None,
                "position": None,
                "time": None,
                "command_time": None,
                "state_time": None,
            }
            for side in self.hand_sides
        }
        self._warned_missing = {side: False for side in self.hand_sides}

        self.publishers = {}
        self.publish_thread = None
        self.started = False
        if auto_start:
            self.connect()

    # -- setup ---------------------------------------------------------------

    def _parse_hand_sides(self, hand_side):
        normalized = str(hand_side).strip().lower()
        if normalized == "both":
            return ["left", "right"]
        if normalized in ("left", "right"):
            return [normalized]
        raise ValueError("hand_side must be 'left', 'right', or 'both'")

    def connect(self):
        if self.started:
            return
        # end() sets exit_event; without clearing it here a reconnect would come
        # back with a publish thread that returns on its first iteration.
        self.exit_event.clear()
        self.error_event.clear()
        self.backend.start(self.node_name)
        for side in self.hand_sides:
            self.publishers[side] = self.backend.create_command_publisher(
                self.command_topics[side]
            )
            self.backend.create_joint_state_subscription(
                self.joint_state_topics[side],
                lambda names, positions, s=side: self._joint_state_cb(
                    s, names, positions
                ),
            )
        self.started = True
        self.publish_thread = Thread(target=self._publish_loop, daemon=True)
        self.publish_thread.start()
        print(
            "[openarm_hand] publishing "
            + ", ".join(self.command_topics[s] for s in self.hand_sides)
            + " | subscribing "
            + ", ".join(self.joint_state_topics[s] for s in self.hand_sides)
        )

    # -- ROS callbacks -------------------------------------------------------

    def _joint_state_cb(self, side, names, positions):
        index_of = self.model_joint_index[side]
        qpos = np.full(len(MODEL_JOINTS), np.nan, dtype=np.float64)
        seen = 0
        for name, position in zip(names, positions):
            index = index_of.get(str(name))
            if index is None:
                continue
            qpos[index] = float(position)
            seen += 1
        if seen == 0:
            return
        if seen < len(MODEL_JOINTS) and not self._warned_missing[side]:
            self._warned_missing[side] = True
            print(
                f"[openarm_hand] {side}: joint_states carried {seen}/"
                f"{len(MODEL_JOINTS)} hand joints; the rest stay NaN"
            )
        now = time.time()
        with self.lock:
            self.latest[side]["qpos"] = qpos
            self.latest[side]["state_time"] = now
            self.latest[side]["time"] = now
            if self.save_event.is_set() and self.data is not None:
                self.data[f"{side}_qpos"].append(qpos.copy())
                self.data[f"{side}_qpos_time"].append(now)

    # -- command path --------------------------------------------------------

    def _normalize_action(self, action):
        values = np.asarray(action, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError("action contains non-finite values")
        if values.shape[0] == len(MODEL_JOINTS):
            # A 12-vector can only have come from expand_rh56f1(), so it is
            # already in MODEL_JOINTS order.  input_order describes the *6*-value
            # form and must not be applied to it.
            return contract_rh56f1(values)
        if values.shape[0] != len(ACTUATED_JOINTS):
            raise ValueError(
                f"action must have {len(ACTUATED_JOINTS)} or {len(MODEL_JOINTS)} "
                f"values, got {values.shape[0]}"
            )
        return command_from_q6(
            values, input_order=self.input_order, output_order=COMMAND_ORDER
        )

    def move(self, action, side=None):
        """Store a setpoint and return immediately; the thread does the publishing."""
        if side is not None:
            if side not in self.setpoint:
                raise ValueError(f"unknown side: {side}")
            targets = {side: self._normalize_action(action)}
        else:
            array = np.asarray(action, dtype=np.float64)
            if array.ndim == 2:
                # One row per hand, in self.hand_sides order.  Never silently
                # flatten: a (2, 6) passed to a single-sided controller would
                # otherwise be misread as one 12-joint model command.
                if array.shape[0] != len(self.hand_sides):
                    raise ValueError(
                        f"a 2-D action needs one row per hand "
                        f"({len(self.hand_sides)}: {self.hand_sides}), "
                        f"got shape {array.shape}"
                    )
                targets = {
                    name: self._normalize_action(array[index])
                    for index, name in enumerate(self.hand_sides)
                }
            elif array.ndim != 1:
                raise ValueError(f"action must be 1-D or 2-D, got {array.ndim}-D")
            elif (
                len(self.hand_sides) == 2
                and array.shape[0] == len(MODEL_JOINTS)
            ):
                # Genuinely ambiguous on a two-hand controller: 12 values could be
                # one hand's model pose (to broadcast) or left6 ++ right6.  The
                # natural bimanual call np.concatenate([left6, right6]) hits this,
                # and guessing wrong silently drives both hands from a scrambled
                # mixture of the two commands.
                raise ValueError(
                    f"a flat {len(MODEL_JOINTS)}-vector is ambiguous for "
                    f"hand_side='both': pass a (2, 6) array (one row per hand, "
                    f"order {self.hand_sides}), or use side= to target one hand"
                )
            else:
                command = self._normalize_action(array)
                targets = {name: command.copy() for name in self.hand_sides}

        with self.lock:
            for name, command in targets.items():
                self.setpoint[name] = command

    def _rate_limit(self, previous, target, dt):
        """Clamp the per-tick step to ``max_joint_velocity``; count the clamps."""
        if dt <= 0.0:
            return previous.copy(), 0
        max_step = self.max_joint_velocity * dt
        delta = target - previous
        clamped = np.clip(delta, -max_step, max_step)
        count = int(np.count_nonzero(np.abs(delta) > max_step + 1e-12))
        return previous + clamped, count

    def _clamp_to_joint_limits(self, command):
        """Last line of defence before the driver.

        The retargetor clips, but ``move()`` is public and anything reaching this
        point goes straight out on the wire, so never publish out-of-range.
        """
        out = command.copy()
        hits = 0
        for index, name in enumerate(COMMAND_ORDER):
            lower, upper = JOINT_LIMITS[name]
            value = out[index]
            if not np.isfinite(value):
                value = lower
                hits += 1
            elif value < lower or value > upper:
                hits += 1
            out[index] = min(max(value, lower), upper)
        return out, hits

    def publish_once(self, dt=None):
        """One rate-limited, limit-clamped publish tick.  Tests drive it directly."""
        step = 1.0 / self.rate_hz if dt is None else float(dt)
        with self.lock:
            targets = {side: self.setpoint[side].copy() for side in self.hand_sides}
            previous = {
                side: self.published_command[side].copy() for side in self.hand_sides
            }
        for side in self.hand_sides:
            command, clamps = self._rate_limit(previous[side], targets[side], step)
            command, limit_hits = self._clamp_to_joint_limits(command)
            values = command_from_q6(
                command, input_order=COMMAND_ORDER, output_order=self.output_order
            )
            publisher = self.publishers.get(side)
            if publisher is None:
                continue
            publisher([float(value) for value in values])
            now = time.time()
            with self.lock:
                self.published_command[side] = command
                self.velocity_clamp_count += clamps
                self.limit_clamp_count += limit_hits
                self.latest[side]["position"] = command.copy()
                self.latest[side]["command_time"] = now
                # Unconditionally: a watchdog reading `time` must see the device
                # is alive even when joint_states never arrives.
                self.latest[side]["time"] = now
                if self.save_event.is_set() and self.data is not None:
                    self.data[f"{side}_command"].append(command.copy())
                    self.data[f"{side}_command_time"].append(now)

    def _publish_loop(self):
        period = 1.0 / self.rate_hz
        next_tick = time.perf_counter()
        last = next_tick
        while not self.exit_event.is_set():
            now = time.perf_counter()
            try:
                self.publish_once(dt=max(now - last, 1e-6))
            except Exception as exc:
                print(f"[openarm_hand] publish failed: {exc}")
                self.error_event.set()
                return
            last = now
            next_tick += period
            sleep_for = next_tick - time.perf_counter()
            if sleep_for < 0.0:
                # We fell behind; resync instead of accumulating debt.
                next_tick = time.perf_counter()
                sleep_for = 0.0
            self.exit_event.wait(sleep_for)

    # -- CaptureSession contract --------------------------------------------

    def start(self, save_path):
        self.save_path = str(save_path)
        os.makedirs(self.save_path, exist_ok=True)
        with self.lock:
            self.data = {}
            for side in self.hand_sides:
                self.data[f"{side}_qpos"] = []
                self.data[f"{side}_qpos_time"] = []
                self.data[f"{side}_command"] = []
                self.data[f"{side}_command_time"] = []
            self.save_event.set()
        print(f"[openarm_hand] started logging -> {self.save_path}")

    def stop(self):
        with self.lock:
            data = self.data
            save_path = self.save_path
            self.data = None
            self.save_path = None
            self.save_event.clear()

        if data is None or save_path is None:
            return

        os.makedirs(save_path, exist_ok=True)
        for name, values in data.items():
            np.save(os.path.join(save_path, f"{name}.npy"), np.array(values))
        first = self.hand_sides[0]
        print(
            f"[openarm_hand] saved {len(data.get(f'{first}_qpos', []))} "
            f"joint-state frames to {save_path}"
        )

    def end(self):
        self.exit_event.set()
        if self.publish_thread is not None:
            self.publish_thread.join(timeout=2.0)
            self.publish_thread = None
        try:
            self.backend.shutdown()
        except Exception as exc:
            print(f"[openarm_hand] backend shutdown failed: {exc}")
        self.started = False

    def get_data(self, side=None):
        target = self.hand_sides[0] if side is None else side
        if target not in self.latest:
            raise ValueError(f"unknown side: {target}")
        with self.lock:
            qpos = self.latest[target]["qpos"]
            position = self.latest[target]["position"]
            last_time = self.latest[target]["time"]
            return {
                "qpos": None if qpos is None else qpos.copy(),
                "position": None if position is None else position.copy(),
                "time": time.time() if last_time is None else last_time,
                # Split out so a staleness check can tell "we are still
                # commanding" from "the hand is still reporting back".
                "command_time": self.latest[target]["command_time"],
                "state_time": self.latest[target]["state_time"],
            }

    def is_error(self):
        if self.error_event.is_set():
            return True
        backend_is_error = getattr(self.backend, "is_error", None)
        if callable(backend_is_error) and backend_is_error():
            return True
        return False

    # -- helpers -------------------------------------------------------------

    def get_qpos(self, side=None):
        """Last published command expanded to the 12 model joints."""
        target = self.hand_sides[0] if side is None else side
        with self.lock:
            return expand_rh56f1(self.published_command[target])

    def joint_names(self, side=None):
        target = self.hand_sides[0] if side is None else side
        return model_joint_names(target)


def main():  # pragma: no cover - requires ROS
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-side", default="both", choices=["left", "right", "both"])
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument(
        "--command-topic-template", default=DEFAULT_COMMAND_TOPIC_TEMPLATE
    )
    parser.add_argument(
        "--joint-state-topic-template", default=DEFAULT_JOINT_STATE_TOPIC_TEMPLATE
    )
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()

    controller = OpenArmHandController(
        hand_side=args.hand_side,
        rate_hz=args.rate_hz,
        command_topic_template=args.command_topic_template,
        joint_state_topic_template=args.joint_state_topic_template,
        backend=RclpyBackend(),
    )
    if args.save_dir:
        controller.start(args.save_dir)
    try:
        while not controller.is_error():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        controller.end()


if __name__ == "__main__":  # pragma: no cover
    main()
