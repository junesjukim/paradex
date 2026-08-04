"""Tests for the five-camera OpenArm teleop rig manager.

Everything here runs against plain fake backends, so the whole rig is
exercisable on a machine with no cameras attached.
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import threading
import time
import unittest

import numpy as np

from paradex.io.camera_system.teleop_rig import (
    HostClockModel,
    RigBackendUnavailable,
    SimulatedCameraBackend,
    TeleopCameraRig,
    TeleopRigError,
    align_episode,
    default_rig_config_path,
    format_alignment_report,
    load_rig_config,
)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class FakeBackend:
    """Minimal backend honouring the contract, with instrumented lifecycle."""

    def __init__(
        self,
        role,
        journal,
        fail_on_start=False,
        ready_after=0,
        frame_times=None,
        frame_ids=None,
        stop_delay=0.0,
        error_after_frames=None,
    ):
        self.role = role
        self.journal = journal
        self.fail_on_start = fail_on_start
        self.ready_after = ready_after
        self.frame_times = frame_times
        self.frame_ids = frame_ids
        self.stop_delay = stop_delay
        self.error_after_frames = error_after_frames

        self.save_path = None
        self.started = False
        self.stopped = False
        self.ended = False
        self._frame_id = 0
        self._error = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def start(self, save_path):
        self.journal.append(("start", self.role))
        if self.fail_on_start:
            raise RuntimeError("fake refuses to arm")
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        self.started = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        # Arming is concurrent, so entry order != completion order. The rig
        # documents teardown as the reverse of *completion* order, so that is
        # what the journal has to record.
        self.journal.append(("armed", self.role))

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                self._frame_id += 1
                if (
                    self.error_after_frames is not None
                    and self._frame_id >= self.error_after_frames
                ):
                    self._error = True
                    return
            self._stop.wait(0.002)

    def stop(self):
        self.journal.append(("stop", self.role))
        if self.stop_delay:
            time.sleep(self.stop_delay)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.stopped = True
        if self.save_path is not None:
            times = self.frame_times
            if times is None:
                times = np.arange(self._frame_id, dtype=float) / 30.0 + 1000.0
            ids = self.frame_ids
            if ids is None:
                ids = np.arange(1, len(times) + 1, dtype=np.int64)
            np.save(os.path.join(self.save_path, "timestamp.npy"), np.asarray(times, dtype=float))
            np.save(os.path.join(self.save_path, "frame_id.npy"), np.asarray(ids, dtype=np.int64))

    def end(self):
        self.journal.append(("end", self.role))
        if self.started and not self.stopped:
            self.stop()
        self.ended = True

    def get_data(self):
        with self._lock:
            frame_id = self._frame_id
        if frame_id < self.ready_after:
            frame_id = 0
        return {"frame_id": frame_id, "timestamp": time.time()}

    def is_error(self):
        return self._error


class NeverStreamsBackend(FakeBackend):
    """Arms fine, never delivers a frame - the barrier must catch it."""

    def get_data(self):
        return {"frame_id": 0, "timestamp": 0.0}


def tiny_config(roles=("a", "b", "c"), host="local", **overrides):
    cameras = {}
    for index, role in enumerate(roles):
        cameras[role] = {
            "name": role,
            "param": {
                "role": role,
                "type": "zed" if host == "local" else "d405",
                "serial": "SN{}".format(index),
                "host": host,
                "resolution": [64, 48],
                "fps": 30,
                "depth": False,
                "enabled": True,
            },
        }
    config = {
        "rig_name": "test_rig",
        "failure_policy": "strict",
        "start_barrier_timeout": 2.0,
        "stop_timeout": 2.0,
        "min_ready_frames": 1,
        "stall_timeout": 0.3,
        "watchdog_interval": 0.02,
        "hosts": {
            "local": {"name": "local", "param": {"kind": "local"}},
            "nuc": {
                "name": "nuc",
                "param": {"kind": "remote", "ip": "203.0.113.9", "command_port": 1, "clock_port": 2},
            },
        },
        "cameras": cameras,
    }
    config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# config + contract
# ---------------------------------------------------------------------------

class RigConfigTests(unittest.TestCase):
    def test_packaged_config_declares_the_five_known_cameras(self):
        config = load_rig_config(default_rig_config_path())
        self.assertEqual(
            sorted(config.cameras),
            ["ego", "scene_left", "scene_right", "wrist_left", "wrist_right"],
        )
        serials = {role: spec.serial for role, spec in config.cameras.items()}
        self.assertEqual(serials["ego"], "15200224")
        self.assertEqual(serials["scene_left"], "36150681")
        self.assertEqual(serials["scene_right"], "38895052")
        # The D405 serials are only knowable on the NUC.
        self.assertTrue(config.cameras["wrist_left"].is_placeholder)
        self.assertTrue(config.cameras["wrist_right"].is_placeholder)
        self.assertEqual(config.cameras["wrist_left"].host, "nuc")
        self.assertEqual(config.cameras["wrist_right"].host, "nuc")
        self.assertEqual(config.failure_policy, "strict")

    def test_config_uses_the_paradex1_name_param_shape(self):
        with open(default_rig_config_path()) as handle:
            raw = json.load(handle)
        for section in ("hosts", "cameras"):
            for key, entry in raw[section].items():
                self.assertIn("name", entry, "{}.{} lacks a name".format(section, key))
                self.assertIn("param", entry, "{}.{} lacks a param".format(section, key))
                self.assertIsInstance(entry["param"], dict)

    def test_bad_failure_policy_is_rejected(self):
        with self.assertRaises(TeleopRigError):
            TeleopCameraRig(tiny_config(), failure_policy="whatever")

    def test_unknown_host_is_rejected(self):
        config = tiny_config(roles=("a",))
        config["cameras"]["a"]["param"]["host"] = "mars"
        with self.assertRaises(TeleopRigError):
            load_rig_config(config)


class DeviceContractTests(unittest.TestCase):
    def test_rig_exposes_the_paradex_device_contract(self):
        rig = TeleopCameraRig(tiny_config(), simulated=True)
        for name in ("start", "stop", "end", "get_data", "is_error", "validate", "snapshot", "stats"):
            self.assertTrue(callable(getattr(rig, name, None)), "missing {}()".format(name))

        start = inspect.signature(rig.start)
        self.assertEqual(list(start.parameters)[0], "save_path")
        # Callable as start(save_path) with nothing else supplied.
        self.assertTrue(
            all(
                p.default is not inspect.Parameter.empty
                for name, p in start.parameters.items()
                if name != "save_path"
            )
        )
        for name in ("stop", "end", "get_data", "is_error", "stats"):
            method = getattr(rig, name)
            self.assertTrue(
                all(
                    p.default is not inspect.Parameter.empty
                    for p in inspect.signature(method).parameters.values()
                ),
                "{}() must be callable with no arguments".format(name),
            )
        self.assertIn("timeout", inspect.signature(rig.validate).parameters)
        self.assertIn("path", inspect.signature(rig.snapshot).parameters)

    def test_simulated_backend_satisfies_the_backend_contract(self):
        backend = SimulatedCameraBackend("x", fps=200, produce_images=False)
        for name in ("start", "stop", "end", "get_data", "is_error"):
            self.assertTrue(callable(getattr(backend, name, None)))
        with tempfile.TemporaryDirectory() as tmp:
            backend.start(tmp)
            time.sleep(0.2)
            backend.stop()
            backend.end()
            for filename in ("timestamp.npy", "frame_id.npy", "monotonic.npy"):
                self.assertTrue(os.path.exists(os.path.join(tmp, filename)), filename)


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------

class LifecycleTests(unittest.TestCase):
    def _rig(self, journal, factories, **kwargs):
        def factory(spec, host):
            return factories[spec.role]

        return TeleopCameraRig(
            tiny_config(roles=tuple(sorted(factories))), backend_factory=factory, **kwargs
        )

    def test_all_cameras_are_armed_in_parallel(self):
        """A serial arm would take 5x hold_s; a parallel one takes ~hold_s."""
        hold_s = 0.25
        roles = ("a", "b", "c", "d", "e")
        barrier = threading.Barrier(len(roles), timeout=5.0)
        overlapped = {"ok": False}

        class ConcurrentBackend(FakeBackend):
            def start(self, save_path):
                super().start(save_path)
                try:
                    barrier.wait()
                    overlapped["ok"] = True
                except threading.BrokenBarrierError:
                    pass

        journal = []
        backends = {role: ConcurrentBackend(role, journal) for role in roles}
        rig = self._rig(journal, backends)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.monotonic()
            rig.start(os.path.join(tmp, "ep"))
            elapsed = time.monotonic() - t0
            rig.end()
        # The barrier only releases if all five start() calls are in flight together.
        self.assertTrue(overlapped["ok"], "arming was not concurrent")
        self.assertLess(elapsed, len(roles) * hold_s)

    def test_start_blocks_until_every_camera_is_streaming(self):
        roles = ("a", "b", "c")
        journal = []
        backends = {role: FakeBackend(role, journal, ready_after=20) for role in roles}
        rig = self._rig(journal, backends)
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            # The barrier held: every camera has already produced frames.
            for role in roles:
                self.assertGreater(rig.get_data()[role]["frame_id"], 0, role)
            rig.end()

    def test_barrier_catches_a_camera_that_arms_but_never_streams(self):
        journal = []
        backends = {
            "a": FakeBackend("a", journal),
            "b": NeverStreamsBackend("b", journal),
        }
        config = tiny_config(roles=("a", "b"))
        config["start_barrier_timeout"] = 0.3
        rig = TeleopCameraRig(
            config, backend_factory=lambda spec, host: backends[spec.role]
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError) as ctx:
                rig.start(os.path.join(tmp, "ep"))
            self.assertIn("b", str(ctx.exception))
            rig.end()
        # And the healthy camera was not left recording.
        self.assertTrue(backends["a"].stopped)

    def test_teardown_is_reverse_order_and_complete_when_one_camera_fails(self):
        journal = []
        backends = {
            "a": FakeBackend("a", journal),
            "b": FakeBackend("b", journal),
            "c": FakeBackend("c", journal, fail_on_start=True),
            "d": FakeBackend("d", journal),
        }
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b", "c", "d")),
            backend_factory=lambda spec, host: backends[spec.role],
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError):
                rig.start(os.path.join(tmp, "ep"))

        # Every camera that armed was stopped AND released - no leaked recorder.
        for role in ("a", "b", "d"):
            self.assertTrue(backends[role].stopped, "{} was not stopped".format(role))
            self.assertTrue(backends[role].ended, "{} was not released".format(role))
        self.assertFalse(backends["c"].started)

        arm_order = [role for verb, role in journal if verb == "armed"]
        stop_order = [role for verb, role in journal if verb == "stop"]
        self.assertEqual(sorted(arm_order), ["a", "b", "d"])
        self.assertEqual(stop_order, list(reversed(arm_order)))

        # No recorder threads survive a half-started rig.
        alive = [t.name for t in threading.enumerate() if t.name.startswith("rig-")]
        self.assertEqual(alive, [])

    def test_a_hung_backend_cannot_block_its_neighbours_teardown(self):
        journal = []
        backends = {
            "a": FakeBackend("a", journal),
            "b": FakeBackend("b", journal, stop_delay=5.0),
            "c": FakeBackend("c", journal),
        }
        config = tiny_config(roles=("a", "b", "c"))
        config["stop_timeout"] = 0.2
        rig = TeleopCameraRig(config, backend_factory=lambda spec, host: backends[spec.role])
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            t0 = time.monotonic()
            rig.stop()
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 3.0, "a hung stop() wedged the whole teardown")
        self.assertTrue(backends["a"].stopped)
        self.assertTrue(backends["c"].stopped)

    def test_end_is_idempotent_and_safe_after_a_failed_start(self):
        journal = []
        backends = {"a": FakeBackend("a", journal, fail_on_start=True)}
        rig = TeleopCameraRig(
            tiny_config(roles=("a",)), backend_factory=lambda spec, host: backends[spec.role]
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError):
                rig.start(os.path.join(tmp, "ep"))
            rig.end()
            rig.end()

    def test_repeated_episodes_leak_no_threads(self):
        """A rig that leaks a recorder per episode kills a long teleop session."""
        before = threading.active_count()
        for cycle in range(6):
            simulation = {r: {"produce_images": False} for r in "abc"}
            if cycle % 2 == 0:
                simulation["b"]["fail_on_start"] = True      # strict abort path
            else:
                simulation["c"]["fail_after_s"] = 0.03       # mid-run death path
            rig = TeleopCameraRig(
                tiny_config(roles=("a", "b", "c")),
                simulated=True,
                simulation=simulation,
                failure_policy="strict" if cycle % 2 == 0 else "best_effort",
            )
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    rig.start(os.path.join(tmp, "ep"))
                    time.sleep(0.08)
                    rig.stop()
                except TeleopRigError:
                    pass
                finally:
                    rig.end()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            leaked = [
                t.name for t in threading.enumerate()
                if t.name.startswith(("rig-", "sim-"))
            ]
            if not leaked:
                break
            time.sleep(0.05)
        self.assertEqual(leaked, [])
        self.assertLessEqual(threading.active_count(), before + 1)

    def test_double_start_is_refused(self):
        journal = []
        backends = {"a": FakeBackend("a", journal)}
        rig = TeleopCameraRig(
            tiny_config(roles=("a",)), backend_factory=lambda spec, host: backends[spec.role]
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            with self.assertRaises(TeleopRigError):
                rig.start(os.path.join(tmp, "ep2"))
            rig.end()


# ---------------------------------------------------------------------------
# failure policy
# ---------------------------------------------------------------------------

class FailurePolicyTests(unittest.TestCase):
    def _run(self, policy, tmp):
        journal = []
        backends = {
            "a": FakeBackend("a", journal),
            "b": FakeBackend("b", journal, fail_on_start=True),
            "c": FakeBackend("c", journal),
        }
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b", "c")),
            backend_factory=lambda spec, host: backends[spec.role],
            failure_policy=policy,
        )
        return rig, backends, os.path.join(tmp, "ep")

    def test_default_policy_is_strict(self):
        rig = TeleopCameraRig(tiny_config(), simulated=True)
        self.assertEqual(rig.failure_policy, "strict")
        self.assertEqual(load_rig_config(default_rig_config_path()).failure_policy, "strict")

    def test_strict_aborts_the_episode_and_records_the_missing_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig, backends, episode = self._run("strict", tmp)
            with self.assertRaises(TeleopRigError) as ctx:
                rig.start(episode)
            self.assertIn("b", str(ctx.exception))
            self.assertIn("best_effort", str(ctx.exception))

            # A forensic manifest is still written, and it names the casualty.
            with open(os.path.join(episode, "manifest.json")) as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["status"], "aborted")
            self.assertEqual(manifest["missing_cameras"], ["b"])
            self.assertEqual(manifest["cameras"]["b"]["status"], "failed_to_start")
            self.assertEqual(manifest["failure_policy"], "strict")
            # Nothing is left recording.
            self.assertTrue(backends["a"].ended and backends["c"].ended)
            rig.end()

    def test_best_effort_records_the_survivors_and_shouts_about_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            rig, backends, episode = self._run("best_effort", tmp)
            rig.start(episode)
            time.sleep(0.1)
            manifest = rig.stop()
            rig.end()

            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["missing_cameras"], ["b"])
            self.assertEqual(manifest["cameras"]["a"]["status"], "ok")
            self.assertEqual(manifest["cameras"]["c"]["status"], "ok")
            self.assertEqual(manifest["cameras"]["b"]["status"], "failed_to_start")
            self.assertEqual(manifest["expected_cameras"], ["a", "b", "c"])
            # The operator can never miss this after the fact.
            marker = os.path.join(manifest["episode_dir"], "INCOMPLETE_RIG")
            self.assertTrue(os.path.exists(marker))
            with open(marker) as handle:
                self.assertEqual(json.load(handle)["missing"], ["b"])
            self.assertTrue(rig.is_error())

    def test_a_complete_episode_is_marked_complete(self):
        journal = []
        backends = {r: FakeBackend(r, journal) for r in ("a", "b")}
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b")),
            backend_factory=lambda spec, host: backends[spec.role],
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.1)
            manifest = rig.stop()
            rig.end()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["missing_cameras"], [])
        self.assertFalse(os.path.exists(os.path.join(manifest["episode_dir"], "INCOMPLETE_RIG")))

    def test_mid_run_failure_is_detected_and_lands_in_the_manifest(self):
        journal = []
        backends = {
            "a": FakeBackend("a", journal),
            "b": FakeBackend("b", journal, error_after_frames=5),
        }
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b")),
            backend_factory=lambda spec, host: backends[spec.role],
            failure_policy="best_effort",
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.4)
            self.assertTrue(rig.is_error())
            manifest = rig.stop()
            rig.end()
        self.assertEqual(manifest["cameras"]["b"]["status"], "failed_mid_run")
        self.assertIn("b", manifest["missing_cameras"])
        self.assertTrue(manifest["cameras"]["b"]["stall_events"])


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------

class ManifestTests(unittest.TestCase):
    def test_manifest_matches_the_frames_actually_written(self):
        journal = []
        times = {
            "a": np.arange(100, dtype=float) / 30.0 + 5000.0,
            "b": np.arange(60, dtype=float) / 15.0 + 5000.0,
        }
        # 'b' drops frames 10 and 11: the ids skip, the timestamps do not.
        ids_b = np.arange(1, 61, dtype=np.int64)
        ids_b[10:] += 2
        backends = {
            "a": FakeBackend("a", journal, frame_times=times["a"]),
            "b": FakeBackend("b", journal, frame_times=times["b"], frame_ids=ids_b),
        }
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b")),
            backend_factory=lambda spec, host: backends[spec.role],
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            manifest = rig.stop()
            rig.end()

            for role, expected in times.items():
                entry = manifest["cameras"][role]
                on_disk = np.load(os.path.join(manifest["episode_dir"], entry["files"]["timestamp"]))
                self.assertEqual(entry["frame_count"], on_disk.size)
                self.assertEqual(entry["frame_count"], expected.size)
                self.assertAlmostEqual(entry["first_timestamp"], expected[0], places=6)
                self.assertAlmostEqual(entry["last_timestamp"], expected[-1], places=6)

        self.assertAlmostEqual(manifest["cameras"]["a"]["fps_measured"], 30.0, places=3)
        self.assertAlmostEqual(manifest["cameras"]["b"]["fps_measured"], 15.0, places=3)
        self.assertEqual(manifest["cameras"]["a"]["dropped_frames"], 0)
        self.assertEqual(manifest["cameras"]["b"]["dropped_frames"], 2)
        self.assertEqual(manifest["cameras"]["b"]["drop_method"], "frame_id_gaps")

    def test_manifest_carries_the_documented_schema(self):
        rig = TeleopCameraRig(tiny_config(roles=("a",)), simulated=True)
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.15)
            manifest = rig.stop()
            rig.end()
            for key in (
                "schema_version", "rig_name", "episode_dir", "status", "failure_policy",
                "simulated", "time_base", "hosts", "cameras", "expected_cameras",
                "missing_cameras", "start_barrier", "teardown_order", "warnings",
            ):
                self.assertIn(key, manifest)
            for key in (
                "role", "serial", "type", "host", "resolution", "fps_configured", "depth",
                "status", "frame_count", "first_timestamp", "last_timestamp",
                "interval_mean_s", "interval_std_s", "jitter_p95_s", "dropped_frames", "files",
            ):
                self.assertIn(key, manifest["cameras"]["a"])
            # It must be plain JSON on disk.
            with open(os.path.join(manifest["episode_dir"], "manifest.json")) as handle:
                self.assertEqual(json.load(handle)["rig_name"], "test_rig")

    def test_per_camera_directories_are_keyed_by_role_not_serial(self):
        rig = TeleopCameraRig(tiny_config(roles=("scene_left", "wrist_right")), simulated=True)
        with tempfile.TemporaryDirectory() as tmp:
            episode = os.path.join(tmp, "ep")
            rig.start(episode)
            time.sleep(0.1)
            rig.stop()
            rig.end()
            entries = sorted(
                d for d in os.listdir(episode) if os.path.isdir(os.path.join(episode, d))
            )
        self.assertIn("scene_left", entries)
        self.assertIn("wrist_right", entries)
        self.assertNotIn("SN0", entries)

    def test_a_camera_that_writes_nothing_is_flagged(self):
        journal = []
        backends = {"a": FakeBackend("a", journal, frame_times=np.zeros(0))}
        rig = TeleopCameraRig(
            tiny_config(roles=("a",)), backend_factory=lambda spec, host: backends[spec.role]
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            manifest = rig.stop()
            rig.end()
        self.assertEqual(manifest["cameras"]["a"]["status"], "no_frames")
        self.assertTrue(manifest["warnings"])


# ---------------------------------------------------------------------------
# clocks + alignment
# ---------------------------------------------------------------------------

class ClockModelTests(unittest.TestCase):
    def test_offset_interpolates_between_the_start_and_stop_samples(self):
        model = HostClockModel(
            {"status": "estimated", "offset_s": 1.0, "t_local": 0.0},
            {"status": "estimated", "offset_s": 2.0, "t_local": 100.0},
        )
        self.assertAlmostEqual(model.offset_at(0.0), 1.0)
        self.assertAlmostEqual(model.offset_at(50.0), 1.5)
        self.assertAlmostEqual(model.offset_at(100.0), 2.0)
        self.assertAlmostEqual(model.drift_ppm, 1e4)
        # to_common inverts t_remote = t_common + offset(t_common) exactly, so
        # 101.0 maps to 100/1.01 (where offset is 1.9901), not to 99.0.
        common = model.to_common(np.array([1.0, 101.0]))
        np.testing.assert_allclose(common, [0.0, 100.0 / 1.01])
        # Round-tripping is exact, which is the property that actually matters.
        np.testing.assert_allclose(common + model.offset_at(common), [1.0, 101.0])

    def test_an_unmeasured_clock_is_an_identity_and_says_so(self):
        model = HostClockModel(None, None)
        self.assertFalse(model.usable)
        np.testing.assert_allclose(model.to_common(np.array([5.0, 6.0])), [5.0, 6.0])

    def test_a_failed_estimate_explains_how_to_handle_it(self):
        from paradex.io.camera_system.teleop_rig import ClockOffsetEstimator, HostSpec

        host = HostSpec("nuc", {"kind": "remote", "ip": "203.0.113.9"})
        sample = ClockOffsetEstimator(host, rounds=1, timeout=0.1).estimate()
        self.assertEqual(sample["status"], "failed")
        self.assertIn("UNCORRECTED", sample["note"])
        self.assertIn("NTP", sample["note"])

    def test_a_local_host_needs_no_correction(self):
        from paradex.io.camera_system.teleop_rig import ClockOffsetEstimator, HostSpec

        sample = ClockOffsetEstimator(HostSpec("local", {"kind": "local"})).estimate()
        self.assertEqual(sample["status"], "not_applicable")
        self.assertEqual(sample["offset_s"], 0.0)


class AlignmentTests(unittest.TestCase):
    """The offline helper is what turns five free-running feeds into a dataset."""

    def _episode(self, tmp, tracks, host_of=None, clock=None):
        """Hand-build an episode directory + manifest without running a rig."""
        episode = os.path.join(tmp, "ep")
        cameras = {}
        for role, times in tracks.items():
            role_dir = os.path.join(episode, role)
            os.makedirs(role_dir, exist_ok=True)
            np.save(os.path.join(role_dir, "timestamp.npy"), np.asarray(times, dtype=float))
            cameras[role] = {
                "role": role,
                "host": (host_of or {}).get(role, "local"),
                "files": {"timestamp": os.path.join(role, "timestamp.npy")},
                "frame_count": len(times),
                "status": "ok",
            }
        manifest = {
            "schema_version": 1,
            "cameras": cameras,
            "missing_cameras": [],
            "hosts": {
                "local": {"name": "local", "kind": "local", "clock_offset": {"usable": False}},
                "nuc": {"name": "nuc", "kind": "remote", "clock_offset": clock or {"usable": False}},
            },
        }
        with open(os.path.join(episode, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        return episode

    def test_frames_are_mapped_onto_a_common_timeline_within_tolerance(self):
        base = np.arange(150, dtype=float) / 30.0 + 1000.0
        tracks = {
            "fast": base,
            # A 15 Hz camera offset by a third of a frame: still well inside 20 ms.
            "slow": np.arange(75, dtype=float) / 15.0 + 1000.0 + 0.005,
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = align_episode(self._episode(tmp, tracks), tolerance_s=0.020)

        self.assertEqual(result["reference_role"], "fast")
        self.assertEqual(result["timeline_ticks"], 150)
        self.assertEqual(result["cameras"]["fast"]["verdict"], "OK")
        self.assertLess(result["cameras"]["fast"]["residual_max_s"], 1e-9)
        # Half the reference ticks fall between the slow camera's frames.
        self.assertGreater(result["cameras"]["slow"]["matched"], 70)
        self.assertLess(result["cameras"]["slow"]["residual_max_s"], 0.020)
        self.assertEqual(result["index"].shape, (2, 150))
        # Every matched entry indexes a real frame of that camera.
        for row, role in enumerate(result["roles"]):
            index = result["index"][row]
            self.assertTrue(np.all(index[index >= 0] < len(tracks[role])))

    def test_index_and_timeline_are_written_as_npy(self):
        base = np.arange(30, dtype=float) / 30.0 + 1000.0
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(tmp, {"a": base, "b": base + 0.001})
            result = align_episode(episode, tolerance_s=0.020)
            index = np.load(os.path.join(episode, result["index_file"]))
            timeline = np.load(os.path.join(episode, result["timeline_file"]))
            with open(os.path.join(episode, "alignment", "report.json")) as handle:
                report = json.load(handle)
        self.assertEqual(index.shape, (2, 30))
        self.assertEqual(timeline.size, 30)
        self.assertEqual(report["reference_role"], result["reference_role"])

    def test_an_unmeasured_remote_clock_is_reported_not_hidden(self):
        """The silent-failure mode this whole module exists to prevent.

        A 250 ms clock skew is far bigger than a frame interval, so
        nearest-neighbour matching still finds a frame for every tick and the
        residuals stay tiny - while every pair is 7-8 frames wrong.  The skew is
        not recoverable from the timestamps, so the report must flag the *absence
        of a measurement* rather than pretend to infer the offset.
        """
        base = np.arange(150, dtype=float) / 30.0 + 1000.0
        skew = 0.250
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(
                tmp, {"scene": base, "wrist": base + skew}, host_of={"wrist": "nuc"}
            )
            result = align_episode(episode, tolerance_s=0.020)

        wrist = result["cameras"]["wrist"]
        self.assertFalse(wrist["clock_corrected"])
        self.assertTrue(wrist["needs_clock_correction"])
        # The residual and the coverage both look perfectly healthy - the trap.
        self.assertLess(wrist["residual_median_s"], 0.020)
        self.assertGreater(wrist["coverage"], 0.99)
        # ...so the verdict, not the numbers, is what protects the operator.
        self.assertIn("UNCORRECTED_CLOCK", wrist["flags"])
        self.assertIn("NOT recoverable", wrist["note"])
        report = format_alignment_report(result)
        self.assertIn("UNCORRECTED_CLOCK", report)
        self.assertIn("NONE", report)
        # A purely local camera is never accused of a clock problem.
        self.assertEqual(result["cameras"]["scene"]["verdict"], "OK")
        self.assertEqual(result["cameras"]["scene"]["flags"], [])
        self.assertFalse(result["cameras"]["scene"]["needs_clock_correction"])

    def test_a_measured_nuc_clock_skew_is_corrected_away(self):
        base = np.arange(150, dtype=float) / 30.0 + 1000.0
        skew = 0.250
        clock = {
            "start": {"status": "estimated", "offset_s": skew, "t_local": 1000.0},
            "stop": {"status": "estimated", "offset_s": skew, "t_local": 1005.0},
            "usable": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(
                tmp, {"scene": base, "wrist": base + skew}, host_of={"wrist": "nuc"}, clock=clock
            )
            result = align_episode(episode, tolerance_s=0.020)

        wrist = result["cameras"]["wrist"]
        self.assertTrue(wrist["clock_corrected"])
        # The measured offset puts the two recording windows back on top of
        # each other, which is only possible because the ZMQ estimate exists.
        self.assertLess(abs(wrist["start_offset_s"]), 1e-6)
        self.assertLess(abs(wrist["end_offset_s"]), 1e-6)
        self.assertEqual(wrist["verdict"], "OK")
        self.assertEqual(wrist["matched"], result["timeline_ticks"])

    def test_relative_clock_drift_is_removed_by_the_linear_model(self):
        base = np.arange(300, dtype=float) / 30.0 + 1000.0
        # The NUC clock runs 1000 ppm fast over the 10 s episode: +10 ms by the end.
        drifted = base + 0.100 + (base - base[0]) * 1e-3
        clock = {
            "start": {"status": "estimated", "offset_s": 0.100, "t_local": 1000.0},
            "stop": {"status": "estimated", "offset_s": 0.110, "t_local": 1010.0},
            "usable": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(
                tmp, {"scene": base, "wrist": drifted}, host_of={"wrist": "nuc"}, clock=clock
            )
            result = align_episode(episode, tolerance_s=0.020)
        wrist = result["cameras"]["wrist"]
        self.assertLess(abs(wrist["start_offset_s"]), 1e-6)
        self.assertLess(abs(wrist["end_offset_s"]), 1e-4)
        self.assertEqual(wrist["verdict"], "OK")

    def test_a_camera_that_dies_mid_episode_is_truncated_not_clock_blamed(self):
        base = np.arange(300, dtype=float) / 30.0 + 1000.0
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(tmp, {"scene": base, "dead": base[:120]})
            result = align_episode(episode, tolerance_s=0.020)
        dead = result["cameras"]["dead"]
        # A local camera that died is TRUNCATED and nothing else - in
        # particular it is never blamed on a clock.
        self.assertEqual(dead["flags"], ["TRUNCATED"])
        self.assertLess(dead["timeline_coverage"], 0.95)
        # Inside the window it did record, it was perfectly healthy.
        self.assertGreater(dead["coverage"], 0.99)
        self.assertIn("stopped early", dead["note"])

    def test_a_slower_camera_is_not_mistaken_for_a_dropping_one(self):
        # 15 Hz against a 60 Hz reference: frames are 66.7 ms apart, so a tick can
        # sit up to 33.3 ms from the nearest frame - beyond the 20 ms tolerance.
        fast = np.arange(300, dtype=float) / 60.0 + 1000.0
        slow = np.arange(75, dtype=float) / 15.0 + 1000.0
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(tmp, {"fast": fast, "slow": slow})
            result = align_episode(episode, tolerance_s=0.020)
        slow_entry = result["cameras"]["slow"]
        # It answers only ~3 of every 4 ticks at a fixed 20 ms tolerance...
        self.assertLess(slow_entry["match_ratio"], 0.95)
        # ...but that is its frame rate, not a fault.
        self.assertEqual(slow_entry["verdict"], "OK")
        self.assertGreater(slow_entry["coverage"], 0.99)

    def test_real_dropouts_are_reported_as_gaps(self):
        base = np.arange(300, dtype=float) / 30.0 + 1000.0
        # Punch a 1 s hole out of the middle of the second camera.
        holed = np.concatenate([base[:100], base[130:]])
        with tempfile.TemporaryDirectory() as tmp:
            episode = self._episode(tmp, {"good": base, "holed": holed})
            result = align_episode(episode, tolerance_s=0.020)
        holed_entry = result["cameras"]["holed"]
        self.assertEqual(holed_entry["flags"], ["GAPS"])
        self.assertLess(holed_entry["coverage"], 0.98)
        self.assertIn("dropped frames", holed_entry["note"])
        self.assertEqual(result["cameras"]["good"]["verdict"], "OK")

    def test_nearest_neighbour_matching_agrees_with_brute_force(self):
        """Property test for the core of the whole unit.

        ``align_episode`` matches with ``searchsorted`` on a *sorted* copy and
        then maps back through ``argsort``.  If that remapping were off, every
        episode would be silently paired with the wrong frames, so check it
        against an O(n*m) reference on random tracks - deliberately unsorted and
        with duplicate timestamps.
        """
        rng = np.random.default_rng(7)
        for trial in range(40):
            reference = np.sort(rng.uniform(0, 5, int(rng.integers(2, 40))))
            count = int(rng.integers(1, 40))
            camera = rng.uniform(-0.5, 5.5, count)
            if trial % 5 == 0:
                camera[: max(1, count // 3)] = camera[0]
            tolerance = float(rng.choice([0.005, 0.02, 0.1]))
            with tempfile.TemporaryDirectory() as tmp:
                episode = self._episode(tmp, {"ref": reference, "cam": camera})
                result = align_episode(
                    episode, tolerance_s=tolerance, reference_role="ref", write=False
                )
            np.testing.assert_allclose(result["timeline"], reference)
            index = result["index"][result["roles"].index("cam")]
            for tick_no, tick in enumerate(result["timeline"]):
                distance = np.abs(camera - tick)
                best = float(distance.min())
                chosen = index[tick_no]
                if best <= tolerance:
                    self.assertGreaterEqual(chosen, 0)
                    # Must index the ORIGINAL unsorted track, and be as near as
                    # the true nearest neighbour (ties are equally acceptable).
                    self.assertLessEqual(abs(camera[chosen] - tick), best + 1e-12)
                else:
                    self.assertEqual(chosen, -1)

    def test_alignment_survives_degenerate_tracks(self):
        for tracks in (
            {"a": [1.0], "b": [1.0, 2.0]},
            {"a": [1.0, 1.0, 1.0], "b": [1.0]},
            {"a": np.arange(5.0), "b": [99.0]},
        ):
            with tempfile.TemporaryDirectory() as tmp:
                episode = self._episode(
                    tmp, {k: np.asarray(v, dtype=float) for k, v in tracks.items()}
                )
                result = align_episode(episode, tolerance_s=0.02, write=False)
            for role in result["roles"]:
                self.assertIn("verdict", result["cameras"][role])

    def test_alignment_needs_a_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError):
                align_episode(tmp)

    def test_a_rig_episode_aligns_end_to_end(self):
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b")),
            simulated=True,
            simulation={
                "a": {"fps": 60, "produce_images": False},
                "b": {"fps": 30, "jitter_s": 0.001, "produce_images": False},
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            episode = os.path.join(tmp, "ep")
            rig.start(episode)
            time.sleep(0.6)
            rig.stop()
            rig.end()
            result = align_episode(episode, tolerance_s=0.020)
        self.assertEqual(result["reference_role"], "a")
        self.assertGreater(result["cameras"]["b"]["match_ratio"], 0.4)
        self.assertIn("resid_med", format_alignment_report(result))


# ---------------------------------------------------------------------------
# backend availability and the per-role adapters over units 10 / 11
# ---------------------------------------------------------------------------

class BackendAvailabilityTests(unittest.TestCase):
    def test_missing_zed_sdk_gives_an_actionable_error_not_an_importerror(self):
        """pyzed lives only in the 'zed' env, so this env must say so clearly."""
        rig = TeleopCameraRig(tiny_config(roles=("a",)))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError) as ctx:
                rig.start(os.path.join(tmp, "ep"))
            rig.end()
        message = str(ctx.exception)
        self.assertNotIn("Traceback", message)
        self.assertIn("zed_controller", message)
        self.assertIn("pyzed", message)
        self.assertIn("simulated=True", message)

    def test_a_d405_role_that_is_not_a_wrist_is_rejected_by_name(self):
        """The recorder only has left/right; a stray role must say which are valid."""
        config = tiny_config(roles=("w",), host="nuc")
        config["cameras"]["w"]["param"]["serial"] = "123456"
        rig = TeleopCameraRig(config)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError) as ctx:
                rig.start(os.path.join(tmp, "ep"))
            rig.end()
        message = str(ctx.exception)
        self.assertNotIn("Traceback", message)
        self.assertIn("'left', 'right'", message)


class RoleAdapterTests(unittest.TestCase):
    """The rig is per-role; both recorders are multi-camera. Cover the seam."""

    def test_rig_roles_map_onto_the_d405_recorder_roles(self):
        from paradex.io.camera_system.teleop_rig import d405_recorder_role

        self.assertEqual(d405_recorder_role("wrist_left"), "left")
        self.assertEqual(d405_recorder_role("wrist_right"), "right")
        self.assertEqual(d405_recorder_role("right"), "right")
        with self.assertRaises(TeleopRigError):
            d405_recorder_role("scene_left")

    def test_pixel_sizes_map_onto_zed_sdk_resolution_names(self):
        from paradex.io.camera_system.teleop_rig import zed_resolution_name

        self.assertEqual(zed_resolution_name((1280, 720)), "HD720")
        self.assertEqual(zed_resolution_name([1920, 1080]), "HD1080")
        with self.assertRaises(TeleopRigError) as ctx:
            zed_resolution_name((64, 48))
        self.assertIn("HD720=1280x720", str(ctx.exception))

    def test_every_configured_camera_resolves_through_the_adapters(self):
        """The shipped rig config must not contain a role/resolution the
        adapters reject — that would only surface at record time."""
        from paradex.io.camera_system.teleop_rig import (
            d405_recorder_role, zed_resolution_name,
        )

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(repo_root, "system", "paraoffice", "camera_rig.json")
        with open(path) as handle:
            cameras = json.load(handle)["cameras"]

        for role, entry in cameras.items():
            param = entry["param"]
            if param["type"] == "zed":
                zed_resolution_name(param["resolution"])
            else:
                d405_recorder_role(param.get("role", role))

    def test_frame_id_counts_frames_seen_not_the_sdk_frame_number(self):
        """A D405 whose SDK numbering starts at 900 must still clear a
        ``frame_id >= 2`` readiness barrier, and a repeated number must not
        advance the count — that repeat is exactly what a stall looks like."""
        from paradex.io.camera_system.teleop_rig import _RoleBackendAdapter

        class FakeRecorder:
            def __init__(self):
                self.numbers = [900, 901, 901, 902]
                self.index = -1

            def get_data(self):
                self.index = min(self.index + 1, len(self.numbers) - 1)
                return {"left": {"frame_number": self.numbers[self.index],
                                 "color": "IMG"}}

            def start(self, path):
                pass

            def is_error(self):
                return False

        adapter = _RoleBackendAdapter(
            FakeRecorder(), "left",
            marker_fields=("frame_number",), image_fields=("color",),
        )
        adapter.start("/tmp/unused")
        seen = [adapter.get_data()["frame_id"] for _ in range(4)]
        self.assertEqual(seen, [1, 2, 2, 3])
        self.assertEqual(adapter.get_data(include_image=True)["image"], "IMG")
        self.assertNotIn("image", adapter.get_data(include_image=False))

    def test_a_backend_import_failure_is_a_teleoprigerror_subclass(self):
        self.assertTrue(issubclass(RigBackendUnavailable, TeleopRigError))

    def test_a_placeholder_serial_refuses_to_record(self):
        config = tiny_config(roles=("w",), host="nuc")
        config["cameras"]["w"]["param"]["serial"] = "PLACEHOLDER_D405_LEFT"
        rig = TeleopCameraRig(config)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TeleopRigError) as ctx:
                rig.start(os.path.join(tmp, "ep"))
            rig.end()
        self.assertIn("placeholder", str(ctx.exception).lower())


# ---------------------------------------------------------------------------
# pre-flight
# ---------------------------------------------------------------------------

class PreflightTests(unittest.TestCase):
    def test_dry_run_preflight_reports_every_camera_ok(self):
        rig = TeleopCameraRig(default_rig_config_path(), simulated=True)
        report = rig.preflight()
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["cameras"]), 5)
        for entry in report["cameras"].values():
            self.assertEqual(entry["status"], "OK")

    def test_preflight_separates_an_unreachable_host_from_a_placeholder_serial(self):
        config = tiny_config(roles=("w",), host="nuc")
        report = TeleopCameraRig(config).preflight(timeout=0.05)
        entry = report["cameras"]["w"]
        self.assertEqual(entry["status"], "MISSING")
        self.assertIn("unreachable", entry["detail"])
        self.assertTrue(any("ping" in hint for hint in entry["hints"]))

        config["cameras"]["w"]["param"]["serial"] = "PLACEHOLDER_D405_LEFT"
        entry = TeleopCameraRig(config).preflight(timeout=0.05)["cameras"]["w"]
        # Both problems are surfaced; the placeholder does not mask the host.
        self.assertIn("unreachable", entry["detail"])
        self.assertIn("placeholder", entry["detail"])
        self.assertEqual(len(entry["hints"]), 2)

    def test_disabled_cameras_are_not_started(self):
        config = tiny_config(roles=("a", "b"))
        config["cameras"]["b"]["param"]["enabled"] = False
        rig = TeleopCameraRig(config, simulated=True)
        self.assertEqual(rig.roles, ["a"])
        with tempfile.TemporaryDirectory() as tmp:
            episode = os.path.join(tmp, "ep")
            rig.start(episode)
            time.sleep(0.1)
            manifest = rig.stop()
            rig.end()
        self.assertNotIn("b", manifest["cameras"])
        self.assertFalse(os.path.exists(os.path.join(episode, "b")))


class StatsAndSnapshotTests(unittest.TestCase):
    def test_stats_aggregates_every_backend(self):
        rig = TeleopCameraRig(
            tiny_config(roles=("a", "b")),
            simulated=True,
            simulation={r: {"produce_images": False} for r in ("a", "b")},
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.1)
            stats = rig.stats()
            rig.stop()
            rig.end()
        self.assertEqual(sorted(stats["active"]), ["a", "b"])
        self.assertEqual(stats["missing"], [])
        for role in ("a", "b"):
            self.assertEqual(stats["cameras"][role]["status"], "ok")
            self.assertGreater(stats["cameras"][role]["backend"]["frame_id"], 0)

    def test_contact_sheet_has_a_tile_per_camera_including_the_missing_one(self):
        import cv2

        journal = []
        roles = ("a", "b", "c", "d", "e")
        backends = {r: SimulatedCameraBackend(r, fps=60) for r in roles}
        backends["c"] = FakeBackend("c", journal, fail_on_start=True)
        rig = TeleopCameraRig(
            tiny_config(roles=roles),
            backend_factory=lambda spec, host: backends[spec.role],
            failure_policy="best_effort",
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.2)
            sheet_path = os.path.join(tmp, "sheet.png")
            rig.save_contact_sheet(sheet_path, cols=3, rows=2, tile_size=(160, 90), probe_s=0.1)
            rig.stop()
            rig.end()
            sheet = cv2.imread(sheet_path)
        self.assertEqual(sheet.shape, (180, 480, 3))

    def test_a_dead_camera_cannot_look_healthy_on_the_contact_sheet(self):
        """A camera holding up its last frame is the silent failure this catches."""
        import cv2

        roles = ("a", "b")
        backends = {
            "a": SimulatedCameraBackend("a", fps=60),
            # Produces frames, then dies while still holding a valid last image.
            "b": SimulatedCameraBackend("b", fps=60, fail_after_s=0.2),
        }
        rig = TeleopCameraRig(
            tiny_config(roles=roles),
            backend_factory=lambda spec, host: backends[spec.role],
            failure_policy="best_effort",
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.5)
            # 'b' is dead but still has an image to hand.
            self.assertIsNotNone(backends["b"].get_data().get("image"))
            liveness = rig.probe_liveness(probe_s=0.1)
            self.assertTrue(liveness["a"]["live"])
            self.assertFalse(liveness["b"]["live"])

            sheet_path = os.path.join(tmp, "sheet.png")
            rig.save_contact_sheet(sheet_path, cols=2, rows=1, tile_size=(160, 90), probe_s=0.1)
            rig.stop()
            rig.end()
            sheet = cv2.imread(sheet_path)
        self.assertEqual(sheet.shape, (90, 320, 3))
        # The dead tile is visibly dimmed, so the two tiles cannot look alike.
        live_tile, dead_tile = sheet[:, :160], sheet[:, 160:]
        self.assertLess(dead_tile.mean(), live_tile.mean())

    def test_snapshot_writes_one_png_per_live_camera(self):
        rig = TeleopCameraRig(tiny_config(roles=("a", "b")), simulated=True)
        with tempfile.TemporaryDirectory() as tmp:
            rig.start(os.path.join(tmp, "ep"))
            time.sleep(0.15)
            written = rig.snapshot(os.path.join(tmp, "snap"))
            rig.stop()
            rig.end()
            self.assertEqual(sorted(written), ["a", "b"])
            for role, path in written.items():
                self.assertIsNotNone(path, role)
                self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
