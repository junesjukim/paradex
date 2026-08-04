"""Tests for the Lichtblick operator GUI: layout JSON + episode-control bridge.

Two halves:

* ``TestLayout*`` validate ``tools/lichtblick/openarm_teleop_layout.json`` as a
  Lichtblick/Foxglove layout, and **cross-check every command string a button
  can emit against the bridge's command table** so the two cannot drift.
* ``TestBridge*`` drive the bridge over ``FakeRosBackend`` -- no ROS needed.
"""

import builtins
import json
import os
import re
import threading
import time

import pytest

from paradex.io.teleop.lichtblick_bridge import (
    CMD_TOPIC,
    KNOWN_COMMANDS,
    KNOWN_STATES,
    RESULT_COMMANDS,
    STATE_TOPIC,
    STATUS_TOPIC,
    STRING_MSG_TYPE,
    SUMMARY_TOPIC,
    TALLY_KEYS,
    EpisodeError,
    FakeRosBackend,
    LichtblickBridge,
    SimpleEpisodeHandler,
    build_summary,
    parse_command,
    validate_episode_name,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT_PATH = os.path.join(REPO_ROOT, "tools", "lichtblick", "openarm_teleop_layout.json")

# Panel types registered in Lichtblick 1.22.1.  A panel ID is "<Type>!<suffix>";
# an unknown type renders as an empty box, so this list is a hard gate.
#
# Transcribed from the built-in panel catalog shipped in the 1.22.1 image
# (packages/suite-base/src/panels/index.ts, recovered from the bundle source
# maps).  Note the names that do NOT match the panel's display title:
#   "Log" panel               -> type "RosOut"
#   "Map" panel               -> type "map"      (lowercase!)
#   "Variable slider" panel   -> type "GlobalVariableSliderPanel"
#   "User scripts" panel      -> type "NodePlayground"
KNOWN_PANEL_TYPES = {
    "3D",
    "CallService",
    "DiagnosticStatusPanel",
    "DiagnosticSummary",
    "Gauge",
    "GlobalVariableSliderPanel",
    "Image",
    "Indicator",
    "NodePlayground",
    "Parameters",
    "PieChart",
    "PlaybackPerformance",
    "Plot",
    "Publish",
    "RawMessages",
    "RawMessagesVirtual",
    "RosOut",
    "SourceInfo",
    "StateTransitions",
    "Tab",
    "Table",
    "Teleop",
    "TopicGraph",
    "map",
}

# Panel types the user explicitly did not want in this GUI
# ("no need of joint stats or additional logs").
BANNED_PANEL_TYPES = {"Plot", "RosOut", "DiagnosticSummary", "DiagnosticStatusPanel"}

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


# ---------------------------------------------------------------------------
# layout traversal helpers
# ---------------------------------------------------------------------------


def panel_type(panel_id):
    return panel_id.split("!", 1)[0]


def walk_layout_node(node, out):
    """Append every panel ID reachable from a layout node, in tree order."""
    if node is None:
        return
    if isinstance(node, str):
        out.append(node)
        return
    if not isinstance(node, dict):
        raise AssertionError("layout node must be a string or a split dict, got %r" % (node,))

    assert "first" in node and "second" in node, "split node needs 'first' and 'second': %r" % (node,)
    assert node.get("direction") in ("row", "column"), "bad split direction: %r" % (node,)
    if "splitPercentage" in node:
        assert 0 <= node["splitPercentage"] <= 100, "splitPercentage out of range: %r" % (node,)
    walk_layout_node(node["first"], out)
    walk_layout_node(node["second"], out)


def collect_panel_ids(layout):
    """Every panel ID referenced by the layout, including inside Tab panels.

    Returns a list (not a set) so duplicates stay visible.
    """
    found = []
    walk_layout_node(layout.get("layout"), found)

    config = layout.get("configById", {})
    queue = [pid for pid in found if panel_type(pid) == "Tab"]
    seen_tabs = set()
    while queue:
        tab_id = queue.pop()
        if tab_id in seen_tabs:
            continue
        seen_tabs.add(tab_id)
        tab_config = config.get(tab_id, {})
        for tab in tab_config.get("tabs", []):
            nested = []
            walk_layout_node(tab.get("layout"), nested)
            found.extend(nested)
            queue.extend(pid for pid in nested if panel_type(pid) == "Tab")
    return found


def publish_panels(layout):
    """``{panel_id: config}`` for every Publish panel in the layout."""
    return {
        pid: config
        for pid, config in layout.get("configById", {}).items()
        if panel_type(pid) == "Publish"
    }


def button_commands(layout):
    """``{panel_id: command_string}`` for every button that targets CMD_TOPIC."""
    commands = {}
    for pid, config in publish_panels(layout).items():
        if config.get("topicName") != CMD_TOPIC:
            continue
        payload = json.loads(config["value"])
        commands[pid] = payload["data"]
    return commands


def validate_layout(layout):
    """Return a list of problems with ``layout``.  Empty list == valid.

    This mirrors the granular tests below, but as one reusable function so the
    mutation tests in ``TestValidatorCatchesBreakage`` can prove the checks
    actually fire on a broken layout rather than passing vacuously.
    """
    problems = []
    try:
        referenced = collect_panel_ids(layout)
    except AssertionError as exc:
        return ["malformed layout tree: %s" % exc]

    config = layout.get("configById", {})
    for pid in sorted(set(referenced) - set(config)):
        problems.append("missing config: %s" % pid)
    for pid in sorted(set(config) - set(referenced)):
        problems.append("orphan config: %s" % pid)
    for pid in sorted({pid for pid in referenced if referenced.count(pid) > 1}):
        problems.append("duplicate panel: %s" % pid)
    for pid in sorted(set(referenced) | set(config)):
        if "!" not in pid or not pid.split("!", 1)[1]:
            problems.append("malformed panel id: %s" % pid)
        elif panel_type(pid) not in KNOWN_PANEL_TYPES:
            problems.append("unknown panel type: %s" % pid)
        elif panel_type(pid) in BANNED_PANEL_TYPES:
            problems.append("banned panel type: %s" % pid)

    for pid, panel in sorted(publish_panels(layout).items()):
        if panel.get("datatype") != STRING_MSG_TYPE:
            problems.append("bad datatype: %s" % pid)
            continue
        try:
            payload = json.loads(panel.get("value", ""))
        except (TypeError, ValueError) as exc:
            problems.append("unparseable value: %s (%s)" % (pid, exc))
            continue
        if not isinstance(payload, dict) or set(payload) != {"data"}:
            problems.append("payload does not match %s: %s" % (STRING_MSG_TYPE, pid))
            continue
        if not isinstance(payload["data"], str):
            problems.append("payload 'data' is not a string: %s" % pid)
            continue
        if panel.get("topicName") == CMD_TOPIC:
            parsed = parse_command(payload["data"])
            if parsed.error is not None:
                problems.append("bridge rejects %s command: %s" % (pid, parsed.error))
    return problems


@pytest.fixture(scope="module")
def layout():
    with open(LAYOUT_PATH) as handle:
        return json.load(handle)


@pytest.fixture
def mutable_layout():
    """A throwaway deep copy the mutation tests can vandalise."""
    with open(LAYOUT_PATH) as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# layout validation
# ---------------------------------------------------------------------------


class TestLayoutStructure:
    def test_layout_file_exists_and_parses(self):
        assert os.path.isfile(LAYOUT_PATH), "missing layout: %s" % LAYOUT_PATH
        with open(LAYOUT_PATH) as handle:
            data = json.load(handle)
        assert isinstance(data, dict)

    def test_top_level_keys(self, layout):
        for key in ("configById", "globalVariables", "userNodes", "playbackConfig", "layout"):
            assert key in layout, "layout is missing top-level key %r" % key

    def test_every_referenced_panel_has_a_config(self, layout):
        referenced = collect_panel_ids(layout)
        config = layout["configById"]
        missing = sorted({pid for pid in referenced if pid not in config})
        assert not missing, "panels referenced in the layout tree with no configById entry: %s" % missing

    def test_no_orphan_configs(self, layout):
        referenced = set(collect_panel_ids(layout))
        orphans = sorted(set(layout["configById"]) - referenced)
        assert not orphans, "configById entries not reachable from the layout tree: %s" % orphans

    def test_no_duplicate_panel_ids(self, layout):
        referenced = collect_panel_ids(layout)
        duplicates = sorted({pid for pid in referenced if referenced.count(pid) > 1})
        assert not duplicates, "panel IDs used more than once: %s" % duplicates

    def test_panel_types_are_known(self, layout):
        ids = set(collect_panel_ids(layout)) | set(layout["configById"])
        for pid in sorted(ids):
            assert "!" in pid, "panel ID %r has no '!' separator" % pid
            ptype = panel_type(pid)
            assert ptype in KNOWN_PANEL_TYPES, "unknown panel type %r in %r" % (ptype, pid)
            suffix = pid.split("!", 1)[1]
            assert suffix, "panel ID %r has an empty suffix" % pid

    def test_no_banned_panels(self, layout):
        """The user asked for no joint stats and no extra logs."""
        used = {panel_type(pid) for pid in collect_panel_ids(layout)}
        assert not (used & BANNED_PANEL_TYPES), "layout contains banned panel types: %s" % sorted(
            used & BANNED_PANEL_TYPES
        )

    def test_traversal_handles_tab_panels(self):
        """Tab contents live in the Tab's own config, not the root layout tree."""
        synthetic = {
            "configById": {
                "Tab!root": {
                    "activeTabIdx": 0,
                    "tabs": [
                        {"title": "A", "layout": "Indicator!inner_a"},
                        {
                            "title": "B",
                            "layout": {
                                "first": "RawMessages!inner_b",
                                "second": "Tab!nested",
                                "direction": "row",
                                "splitPercentage": 50,
                            },
                        },
                    ],
                },
                "Tab!nested": {"activeTabIdx": 0, "tabs": [{"title": "C", "layout": "Publish!deep"}]},
                "Indicator!inner_a": {},
                "RawMessages!inner_b": {},
                "Publish!deep": {},
            },
            "layout": "Tab!root",
        }
        assert sorted(collect_panel_ids(synthetic)) == [
            "Indicator!inner_a",
            "Publish!deep",
            "RawMessages!inner_b",
            "Tab!nested",
            "Tab!root",
        ]


class TestLayoutPanels:
    def test_scene_panel_shows_the_urdf(self, layout):
        scene = layout["configById"]["3D!openarm_scene"]
        layers = scene["layers"]
        urdf = [layer for layer in layers.values() if layer.get("layerId") == "foxglove.Urdf"]
        assert len(urdf) == 1, "expected exactly one URDF layer"
        assert urdf[0]["topic"] == "/robot_description"
        assert urdf[0]["sourceType"] == "topic"
        assert any(layer.get("layerId") == "foxglove.Grid" for layer in layers.values())

    def test_publish_values_are_valid_json_matching_the_datatype(self, layout):
        for pid, config in publish_panels(layout).items():
            assert config["datatype"] == STRING_MSG_TYPE, "%s: unexpected datatype %r" % (
                pid,
                config.get("datatype"),
            )
            payload = json.loads(config["value"])  # must itself be valid JSON
            assert isinstance(payload, dict), "%s: payload is not an object" % pid
            # std_msgs/msg/String has exactly one field, "data", and it is a string.
            assert set(payload) == {"data"}, "%s: %s payload fields %s" % (
                pid,
                STRING_MSG_TYPE,
                sorted(payload),
            )
            assert isinstance(payload["data"], str), "%s: 'data' must be a string" % pid

    def test_single_click_buttons_hide_the_json_editor(self, layout):
        commands = button_commands(layout)
        for pid, command in commands.items():
            advanced = layout["configById"][pid]["advancedView"]
            if command.startswith("set_name"):
                assert advanced is True, "%s must be editable (advancedView true)" % pid
            else:
                assert advanced is False, "%s must be a single button (advancedView false)" % pid

    def test_every_button_has_text_a_tooltip_and_a_colour(self, layout):
        for pid, config in publish_panels(layout).items():
            assert config.get("buttonText"), "%s has no buttonText" % pid
            assert config.get("buttonTooltip"), "%s has no buttonTooltip" % pid
            # buttonColor is fed to MUI's augmentColor(), which needs a real CSS colour.
            colour = config.get("buttonColor", "")
            assert HEX_COLOR.match(colour), "%s has a bad buttonColor %r" % (pid, colour)

    def test_button_texts_are_unique(self, layout):
        texts = [config["buttonText"] for config in publish_panels(layout).values()]
        assert len(texts) == len(set(texts)), "two buttons carry the same label: %s" % texts

    def test_indicator_rule_colours_are_hex(self, layout):
        indicator = layout["configById"]["Indicator!ep_state"]
        assert HEX_COLOR.match(indicator["fallbackColor"])
        for rule in indicator["rules"]:
            assert HEX_COLOR.match(rule["color"]), "bad rule colour: %r" % rule
            # getMatchingRule() compares a string value against rawValue verbatim.
            assert isinstance(rule["rawValue"], str)
            assert rule["operator"] in ("=", "<", "<=", ">", ">="), "bad operator: %r" % rule
            assert rule.get("label"), "rule %r has no label" % rule

    def test_indicator_watches_the_state_topic_with_known_states(self, layout):
        indicator = layout["configById"]["Indicator!ep_state"]
        assert indicator["path"].startswith(STATE_TOPIC + ".")
        assert indicator["style"] in ("bulb", "background")
        assert indicator.get("fallbackLabel"), "the indicator needs a 'no data' fallback label"
        rule_values = [rule["rawValue"] for rule in indicator["rules"]]
        assert set(rule_values) <= set(KNOWN_STATES), "indicator maps unknown states: %s" % sorted(
            set(rule_values) - set(KNOWN_STATES)
        )
        for state in ("idle", "recording", "paused"):
            assert state in rule_values, "indicator has no rule for state %r" % state
        assert len(rule_values) == len(set(rule_values)), "duplicate indicator rules"

    def test_raw_messages_shows_the_status_topic(self, layout):
        raw = layout["configById"]["RawMessages!ep_status"]
        assert raw["topicPath"].startswith(STATUS_TOPIC)


class TestLayoutMatchesBridge:
    """The layout and the bridge command table must never drift apart."""

    def test_every_button_command_is_handled_by_the_bridge(self, layout):
        commands = button_commands(layout)
        assert commands, "the layout has no buttons publishing to %s" % CMD_TOPIC
        for pid, command in commands.items():
            parsed = parse_command(command)
            assert parsed.error is None, "%s emits %r which the bridge rejects: %s" % (
                pid,
                command,
                parsed.error,
            )
            assert parsed.verb in KNOWN_COMMANDS

    def test_all_required_episode_commands_have_a_button(self, layout):
        verbs = {parse_command(cmd).verb for cmd in button_commands(layout).values()}
        required = {"start", "pause", "resume", "success", "fail", "discard", "set_name"}
        assert required <= verbs, "layout is missing buttons for: %s" % sorted(required - verbs)

    def test_no_duplicate_button_commands(self, layout):
        commands = list(button_commands(layout).values())
        assert len(commands) == len(set(commands)), "two buttons emit the same command: %s" % commands

    def test_episode_name_button_ships_the_placeholder(self, layout):
        """The shipped payload must be rejected until the operator edits it."""
        payload = json.loads(layout["configById"]["Publish!ep_name"]["value"])["data"]
        parsed = parse_command(payload)
        assert parsed.verb == "set_name"
        clean, error = validate_episode_name(parsed.arg)
        assert clean is None and error is not None
        assert "placeholder" in error

    def test_display_topics_match_the_bridge(self, layout):
        published = {STATUS_TOPIC, STATE_TOPIC, SUMMARY_TOPIC}
        indicator_topic = layout["configById"]["Indicator!ep_state"]["path"].split(".")[0]
        raw_topic = layout["configById"]["RawMessages!ep_status"]["topicPath"].split(".")[0]
        assert indicator_topic in published
        assert raw_topic in published


class TestValidatorCatchesBreakage:
    """Prove the layout checks are not vacuous: break the layout, expect a report.

    Every mutation is applied to a private deep copy; the repo file is never
    touched.
    """

    def test_the_real_layout_is_clean(self, layout):
        assert validate_layout(layout) == []

    def test_missing_config_is_caught(self, mutable_layout):
        del mutable_layout["configById"]["Publish!ep_start"]
        problems = validate_layout(mutable_layout)
        assert any("missing config: Publish!ep_start" in p for p in problems), problems

    def test_orphan_config_is_caught(self, mutable_layout):
        mutable_layout["configById"]["Indicator!not_placed"] = {}
        problems = validate_layout(mutable_layout)
        assert any("orphan config: Indicator!not_placed" in p for p in problems), problems

    def test_duplicate_panel_is_caught(self, mutable_layout):
        mutable_layout["layout"]["first"] = "Publish!ep_start"  # now used twice
        problems = validate_layout(mutable_layout)
        assert any("duplicate panel: Publish!ep_start" in p for p in problems), problems

    def test_unknown_panel_type_is_caught(self, mutable_layout):
        mutable_layout["configById"]["Bogus!x"] = mutable_layout["configById"].pop(
            "Indicator!ep_state"
        )
        mutable_layout["layout"]["second"]["second"]["first"] = "Bogus!x"
        problems = validate_layout(mutable_layout)
        assert any("unknown panel type: Bogus!x" in p for p in problems), problems

    def test_banned_panel_type_is_caught(self, mutable_layout):
        mutable_layout["configById"]["RosOut!log"] = {}
        mutable_layout["layout"]["first"] = {
            "first": "3D!openarm_scene",
            "second": "RosOut!log",
            "direction": "column",
            "splitPercentage": 50,
        }
        problems = validate_layout(mutable_layout)
        assert any("banned panel type: RosOut!log" in p for p in problems), problems

    def test_malformed_panel_id_is_caught(self, mutable_layout):
        mutable_layout["configById"]["NoBangHere"] = {}
        mutable_layout["layout"]["first"] = {
            "first": "3D!openarm_scene",
            "second": "NoBangHere",
            "direction": "column",
            "splitPercentage": 50,
        }
        problems = validate_layout(mutable_layout)
        assert any("malformed panel id: NoBangHere" in p for p in problems), problems

    def test_unparseable_publish_payload_is_caught(self, mutable_layout):
        mutable_layout["configById"]["Publish!ep_start"]["value"] = "{not json"
        problems = validate_layout(mutable_layout)
        assert any("unparseable value: Publish!ep_start" in p for p in problems), problems

    def test_payload_not_matching_the_datatype_is_caught(self, mutable_layout):
        # std_msgs/String has one field, "data"; a JointTrajectory-ish payload must fail
        mutable_layout["configById"]["Publish!ep_start"]["value"] = json.dumps(
            {"joint_names": ["a"], "points": []}
        )
        problems = validate_layout(mutable_layout)
        assert any("payload does not match" in p for p in problems), problems

    def test_non_string_data_field_is_caught(self, mutable_layout):
        mutable_layout["configById"]["Publish!ep_start"]["value"] = json.dumps({"data": 42})
        problems = validate_layout(mutable_layout)
        assert any("'data' is not a string" in p for p in problems), problems

    def test_a_command_the_bridge_does_not_handle_is_caught(self, mutable_layout):
        """The whole point of the cross-check: layout and bridge cannot drift."""
        mutable_layout["configById"]["Publish!ep_start"]["value"] = json.dumps(
            {"data": "begin_recording"}
        )
        problems = validate_layout(mutable_layout)
        assert any("bridge rejects Publish!ep_start command" in p for p in problems), problems

    def test_a_broken_split_node_is_caught(self, mutable_layout):
        mutable_layout["layout"]["direction"] = "diagonal"
        problems = validate_layout(mutable_layout)
        assert any("malformed layout tree" in p for p in problems), problems

    def test_a_panel_hidden_inside_a_tab_is_still_checked(self):
        """A broken panel buried in a Tab must not slip through."""
        broken = {
            "configById": {
                "Tab!root": {
                    "activeTabIdx": 0,
                    "tabs": [{"title": "A", "layout": "Bogus!hidden"}],
                }
            },
            "layout": "Tab!root",
        }
        problems = validate_layout(broken)
        assert any("missing config: Bogus!hidden" in p for p in problems), problems
        assert any("unknown panel type: Bogus!hidden" in p for p in problems), problems


# ---------------------------------------------------------------------------
# command parsing
# ---------------------------------------------------------------------------


class TestParseCommand:
    @pytest.mark.parametrize("payload", ["start", " start ", "START", "Start\n"])
    def test_verb_is_trimmed_and_case_insensitive(self, payload):
        parsed = parse_command(payload)
        assert parsed.error is None
        assert parsed.verb == "start"
        assert parsed.arg is None

    @pytest.mark.parametrize("verb", ["start", "pause", "resume", "success", "fail", "discard", "status"])
    def test_simple_commands(self, verb):
        parsed = parse_command(verb)
        assert (parsed.verb, parsed.arg, parsed.error) == (verb, None, None)

    @pytest.mark.parametrize(
        "payload,expected",
        [
            ("set_name:cup", "cup"),
            ("set_name: cup ", "cup"),
            ("set-name:cup", "cup"),
            ("SET_NAME:Cup_01", "Cup_01"),
            ("set_name:run:2", "run:2"),  # only the FIRST colon splits
        ],
    )
    def test_set_name(self, payload, expected):
        parsed = parse_command(payload)
        assert parsed.error is None
        assert parsed.verb == "set_name"
        assert parsed.arg == expected

    @pytest.mark.parametrize(
        "payload",
        ["", "   ", "\n", None, 42, b"start", "bogus", "stop", "start now", "start:extra", "set_name", "set_name:"],
    )
    def test_bad_payloads_are_rejected_not_raised(self, payload):
        parsed = parse_command(payload)
        assert parsed.error is not None, "expected %r to be rejected" % (payload,)
        assert parsed.verb is None

    @pytest.mark.parametrize("payload", ["start:", "pause: ", "status:"])
    def test_trailing_empty_argument_is_tolerated(self, payload):
        """A stray colon with nothing after it is harmless, not an error."""
        parsed = parse_command(payload)
        assert parsed.error is None
        assert parsed.arg is None

    def test_unknown_command_message_lists_the_alternatives(self):
        error = parse_command("bogus").error
        for verb in KNOWN_COMMANDS:
            assert verb in error


class TestValidateEpisodeName:
    @pytest.mark.parametrize("name", ["cup", " pick_cup ", "pick-cup-01", "run.2", "잡기_01"])
    def test_accepted(self, name):
        clean, error = validate_episode_name(name)
        assert error is None
        assert clean == name.strip()

    @pytest.mark.parametrize(
        "name",
        ["", "   ", "<type here>", "<>", "a/b", "a\\b", "a\nb", "a\tb", "..", ".", "x" * 129, None, 3],
    )
    def test_rejected(self, name):
        clean, error = validate_episode_name(name)
        assert clean is None
        assert error


# ---------------------------------------------------------------------------
# bridge
# ---------------------------------------------------------------------------


class RecordingHandler:
    """Records every protocol call; never raises."""

    def __init__(self, state="idle"):
        self.calls = []
        self.state = state
        self.name = ""
        self.status_calls = 0

    def start(self):
        self.calls.append(("start",))
        self.state = "recording"
        return "started"

    def pause(self):
        self.calls.append(("pause",))
        self.state = "paused"
        return "paused"

    def resume(self):
        self.calls.append(("resume",))
        self.state = "recording"
        return "resumed"

    def mark(self, result):
        self.calls.append(("mark", result))
        self.state = "idle"
        return "marked %s" % result

    def set_name(self, name):
        self.calls.append(("set_name", name))
        self.name = name
        return "named %s" % name

    def status(self):
        self.status_calls += 1
        return {
            "state": self.state,
            "episode_index": 3,
            "episode_name": self.name,
            "elapsed": 1.5,
            "tally": {"total": 2, "success": 1, "fail": 1, "discard": 0},
            "last_result": "fail",
        }


class ExplodingHandler(RecordingHandler):
    def start(self):
        raise RuntimeError("recorder is not armed")


class BadStatusHandler(RecordingHandler):
    def status(self):
        raise RuntimeError("no session")


def make_bridge(handler=None, backend=None, **kwargs):
    handler = handler if handler is not None else RecordingHandler()
    backend = backend if backend is not None else FakeRosBackend()
    kwargs.setdefault("status_rate_hz", 0.0)  # deterministic: no heartbeat
    kwargs.setdefault("verbose", False)
    return LichtblickBridge(handler, backend=backend, **kwargs), handler, backend


def send(bridge, backend, command):
    backend.inject(CMD_TOPIC, command)
    assert bridge.wait_idle(timeout=3.0), "command %r never drained" % command
    return backend.last_status()


class TestBridgeWiring:
    def test_start_subscribes_and_publishes(self):
        bridge, _, backend = make_bridge()
        with bridge:
            assert CMD_TOPIC in backend.subscriptions
            for topic in (STATUS_TOPIC, STATE_TOPIC, SUMMARY_TOPIC):
                assert backend.messages(topic), "nothing published on %s at start" % topic

    def test_stop_shuts_the_backend_down(self):
        bridge, _, backend = make_bridge()
        bridge.start()
        bridge.stop()
        assert backend.shutdown_called

    def test_start_is_idempotent(self):
        bridge, _, backend = make_bridge()
        with bridge:
            bridge.start()
            assert len(backend.subscriptions[CMD_TOPIC]) == 1

    def test_stop_is_idempotent(self):
        bridge, _, _ = make_bridge()
        bridge.start()
        bridge.stop()
        bridge.stop()  # must not raise

    def test_restarting_a_stopped_bridge_is_refused_loudly(self):
        """Silently re-subscribing on a torn-down node would deafen the buttons."""
        bridge, _, _ = make_bridge()
        bridge.start()
        bridge.stop()
        with pytest.raises(RuntimeError, match="already been stopped"):
            bridge.start()

    def test_stop_before_start_does_not_poison_the_bridge(self):
        bridge, _, backend = make_bridge()
        bridge.stop()
        bridge.start()  # never started, so stop() must not have latched
        assert CMD_TOPIC in backend.subscriptions
        bridge.stop()

    def test_publishing_after_stop_is_a_no_op(self):
        bridge, _, backend = make_bridge()
        bridge.start()
        bridge.stop()
        before = len(backend.messages(STATUS_TOPIC))
        bridge.publish_status()  # must not raise, must not publish
        assert len(backend.messages(STATUS_TOPIC)) == before

    def test_worker_survives_a_publisher_that_explodes(self):
        """A failing publish must not kill the worker and deafen every button."""

        class ExplodingBackend(FakeRosBackend):
            def __init__(self):
                super().__init__()
                self.explode = False

            def create_publisher(self, topic):
                inner = super().create_publisher(topic)

                def _publish(text):
                    if self.explode and topic == STATUS_TOPIC:
                        raise RuntimeError("publisher is gone")
                    inner(text)

                return _publish

        backend = ExplodingBackend()
        bridge, handler, _ = make_bridge(backend=backend)
        with bridge:
            backend.explode = True
            backend.inject(CMD_TOPIC, "start")
            assert bridge.wait_idle(timeout=3.0), "the worker thread died"
            backend.explode = False
            status = send(bridge, backend, "pause")
        assert handler.calls == [("start",), ("pause",)]
        assert status["state"] == "paused"

    def test_wait_idle_reports_false_when_nothing_drains(self):
        bridge, _, backend = make_bridge()
        # never started -> no worker thread, so the command can never drain
        bridge._on_command("start")
        assert bridge.wait_idle(timeout=0.1) is False


class TestBridgeCommands:
    @pytest.mark.parametrize(
        "command,expected_call",
        [
            ("start", ("start",)),
            ("pause", ("pause",)),
            ("resume", ("resume",)),
            ("success", ("mark", "success")),
            ("fail", ("mark", "fail")),
            ("discard", ("mark", "discard")),
            ("set_name:pick_cup", ("set_name", "pick_cup")),
        ],
    )
    def test_command_reaches_the_handler(self, command, expected_call):
        bridge, handler, backend = make_bridge()
        with bridge:
            send(bridge, backend, command)
        assert handler.calls == [expected_call]

    def test_result_commands_all_route_through_mark(self):
        bridge, handler, backend = make_bridge()
        with bridge:
            for result in RESULT_COMMANDS:
                send(bridge, backend, result)
        assert handler.calls == [("mark", result) for result in RESULT_COMMANDS]

    def test_status_command_is_a_pure_refresh(self):
        bridge, handler, backend = make_bridge()
        with bridge:
            before = bridge.seq
            status = send(bridge, backend, "status")
        assert handler.calls == []
        assert status["seq"] > before
        assert "refresh" in status["message"]

    @pytest.mark.parametrize("command", ["bogus", "", "start:extra", "set_name", "set_name:<type here>", "set_name:a/b"])
    def test_bad_command_is_reported_never_raised(self, command):
        bridge, handler, backend = make_bridge()
        with bridge:
            status = send(bridge, backend, command)
        assert handler.calls == [], "a rejected command must not reach the handler"
        assert status["message"].startswith("REJECTED"), status["message"]

    def test_handler_exception_becomes_a_message(self):
        bridge, handler, backend = make_bridge(handler=ExplodingHandler())
        with bridge:
            status = send(bridge, backend, "start")
        assert status["message"].startswith("REJECTED")
        assert "recorder is not armed" in status["message"]
        assert status["state"] == "idle", "a rejected command must not change the reported state"

    def test_bridge_survives_a_burst_of_bad_commands(self):
        bridge, handler, backend = make_bridge()
        with bridge:
            for command in ["", "???", "set_name", "resume now", "start", "start"]:
                backend.inject(CMD_TOPIC, command)
            assert bridge.wait_idle(timeout=3.0)
            status = backend.last_status()
        assert handler.calls == [("start",), ("start",)]
        assert status["state"] == "recording"


class TestBridgeStatus:
    def test_status_schema(self):
        bridge, _, backend = make_bridge()
        with bridge:
            status = send(bridge, backend, "start")
        expected = {
            "seq",
            "stamp",
            "state",
            "episode_index",
            "episode_name",
            "elapsed",
            "tally",
            "last_result",
            "message",
            "bridge_uptime",
        }
        assert set(status) == expected
        assert set(status["tally"]) == set(TALLY_KEYS)
        assert isinstance(status["seq"], int)
        assert isinstance(status["episode_index"], int)
        assert isinstance(status["episode_name"], str)
        assert isinstance(status["elapsed"], float)

    def test_seq_is_strictly_increasing(self):
        bridge, _, backend = make_bridge()
        with bridge:
            for command in ["status", "start", "pause", "resume", "success", "bogus"]:
                send(bridge, backend, command)
            seqs = [status["seq"] for status in backend.statuses()]
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))
        assert seqs[0] == 1

    def test_every_status_publish_updates_state_and_summary(self):
        bridge, _, backend = make_bridge()
        with bridge:
            send(bridge, backend, "start")
        counts = {topic: len(backend.messages(topic)) for topic in (STATUS_TOPIC, STATE_TOPIC, SUMMARY_TOPIC)}
        assert len(set(counts.values())) == 1, counts
        assert backend.last(STATE_TOPIC) == "recording"
        assert "RECORDING" in backend.last(SUMMARY_TOPIC)

    def test_status_topic_carries_parseable_json(self):
        bridge, _, backend = make_bridge()
        with bridge:
            send(bridge, backend, "start")
            for payload in backend.messages(STATUS_TOPIC):
                assert isinstance(json.loads(payload), dict)

    def test_handler_status_failure_surfaces_as_error_state(self):
        bridge, _, backend = make_bridge(handler=BadStatusHandler())
        with bridge:
            status = backend.last_status()
        assert status["state"] == "error"
        assert "handler.status() failed" in status["message"]
        assert status["tally"] == {key: 0 for key in TALLY_KEYS}

    def test_heartbeat_republishes_without_any_command(self):
        bridge, _, backend = make_bridge(status_rate_hz=25.0)
        with bridge:
            time.sleep(0.4)
            seqs = [status["seq"] for status in backend.statuses()]
        assert len(seqs) >= 3, "expected a heartbeat, got %d status messages" % len(seqs)
        assert seqs == sorted(seqs)

    def test_build_summary_is_readable(self):
        summary = build_summary(
            {
                "seq": 12,
                "state": "recording",
                "episode_index": 4,
                "episode_name": "pick_cup",
                "elapsed": 3.25,
                "tally": {"total": 3, "success": 2, "fail": 1, "discard": 0},
                "message": "episode 4 started",
            }
        )
        assert "RECORDING" in summary
        assert "ep 4 'pick_cup'" in summary
        assert "ok 2 / fail 1 / discard 0 (total 3)" in summary
        assert "seq 12" in summary

    def test_build_summary_handles_a_fresh_session(self):
        summary = build_summary({"seq": 1, "state": "idle", "episode_index": -1})
        assert "ep --" in summary
        assert "(unnamed)" in summary


class TestBridgeCallbackDiscipline:
    def test_ros_callback_does_no_file_io_and_no_handler_call(self, monkeypatch):
        """The executor thread must only parse and enqueue."""
        bridge, handler, backend = make_bridge()
        # deliberately NOT started: no worker thread runs, so only the callback body executes

        def _boom(*args, **kwargs):
            raise AssertionError("the command callback performed file I/O")

        monkeypatch.setattr(builtins, "open", _boom)
        bridge._on_command("start")
        bridge._on_command("garbage")
        monkeypatch.undo()

        assert handler.calls == [], "the handler must not be called on the ROS thread"
        assert handler.status_calls == 0
        assert backend.published == {}, "nothing may be published from the ROS thread"

    def test_ros_callback_returns_before_a_slow_handler_finishes(self):
        gate = threading.Event()

        class BlockingHandler(RecordingHandler):
            def start(self):
                gate.wait(timeout=5.0)
                return super().start()

        bridge, handler, backend = make_bridge(handler=BlockingHandler())
        with bridge:
            begin = time.perf_counter()
            backend.inject(CMD_TOPIC, "start")
            callback_seconds = time.perf_counter() - begin
            assert callback_seconds < 0.5, "callback blocked for %.3fs" % callback_seconds
            assert handler.calls == [], "handler finished before the gate opened"
            gate.set()
            assert bridge.wait_idle(timeout=5.0)
        assert handler.calls == [("start",)]


# ---------------------------------------------------------------------------
# reference handler
# ---------------------------------------------------------------------------


class TestSimpleEpisodeHandler:
    def test_full_session_tally_and_indices(self):
        bridge, handler, backend = make_bridge(handler=SimpleEpisodeHandler())
        with bridge:
            send(bridge, backend, "set_name:pick_cup")
            assert send(bridge, backend, "start")["episode_name"] == "pick_cup"
            assert send(bridge, backend, "pause")["state"] == "paused"
            assert send(bridge, backend, "resume")["state"] == "recording"
            assert send(bridge, backend, "success")["state"] == "idle"
            send(bridge, backend, "start")
            send(bridge, backend, "fail")
            send(bridge, backend, "start")
            status = send(bridge, backend, "discard")
        assert status["tally"] == {"total": 3, "success": 1, "fail": 1, "discard": 1}
        assert status["last_result"] == "discard"
        assert status["episode_index"] == 2
        assert status["episode_name"] == "episode_0002"

    @pytest.mark.parametrize(
        "command,fragment",
        [
            ("pause", "cannot pause while idle"),
            ("resume", "cannot resume while idle"),
            ("success", "no episode is open"),
            ("fail", "no episode is open"),
            ("discard", "no episode is open"),
        ],
    )
    def test_invalid_transition_from_idle_reports_clearly(self, command, fragment):
        bridge, _, backend = make_bridge(handler=SimpleEpisodeHandler())
        with bridge:
            status = send(bridge, backend, command)
        assert status["state"] == "idle"
        assert status["message"].startswith("REJECTED")
        assert fragment in status["message"]

    def test_double_start_is_refused(self):
        bridge, _, backend = make_bridge(handler=SimpleEpisodeHandler())
        with bridge:
            send(bridge, backend, "start")
            status = send(bridge, backend, "start")
        assert status["state"] == "recording"
        assert "cannot start while recording" in status["message"]
        assert status["episode_index"] == 0, "the refused start must not burn an episode index"

    def test_set_name_renames_a_running_episode(self):
        bridge, _, backend = make_bridge(handler=SimpleEpisodeHandler())
        with bridge:
            send(bridge, backend, "start")
            status = send(bridge, backend, "set_name:redo_01")
        assert status["episode_name"] == "redo_01"
        assert status["state"] == "recording"

    def test_elapsed_stops_while_paused(self):
        handler = SimpleEpisodeHandler()
        handler.start()
        time.sleep(0.05)
        handler.pause()
        paused_at = handler.status()["elapsed"]
        time.sleep(0.05)
        assert handler.status()["elapsed"] == pytest.approx(paused_at, abs=1e-6)
        handler.resume()
        time.sleep(0.05)
        assert handler.status()["elapsed"] > paused_at

    def test_mark_rejects_an_unknown_result(self):
        handler = SimpleEpisodeHandler()
        handler.start()
        with pytest.raises(EpisodeError):
            handler.mark("maybe")

    def test_start_index_and_prefix_are_configurable(self):
        handler = SimpleEpisodeHandler(start_index=7, name_prefix="demo")
        handler.start()
        status = handler.status()
        assert status["episode_index"] == 7
        assert status["episode_name"] == "demo_0007"

    def test_states_are_from_the_known_set(self):
        handler = SimpleEpisodeHandler()
        assert handler.status()["state"] in KNOWN_STATES
        handler.start()
        assert handler.status()["state"] in KNOWN_STATES
        handler.pause()
        assert handler.status()["state"] in KNOWN_STATES


class TestSelfTest:
    def test_self_test_passes(self, capsys):
        from paradex.io.teleop.lichtblick_bridge import run_self_test

        assert run_self_test() == 0
        assert "SELF-TEST OK" in capsys.readouterr().out
