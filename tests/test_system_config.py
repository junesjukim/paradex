"""Tests for the lazy, import-safe site-config loader in paradex.utils.system.

The point of these tests is that ``system/current`` is a gitignored symlink
that does not exist in a fresh clone, so importing paradex must not depend on
it, and every access pattern the ~40 existing importers rely on must keep
working against the lazy objects.
"""

import json
import os
import subprocess
import sys

import pytest

import paradex.utils.system as system
from paradex.utils.system import (
    SITE_ENV_VAR,
    SiteConfigError,
    SiteConfigKeyError,
    get_camera_config,
    get_camera_list,
    get_pc_ip,
    get_pc_list,
    list_sites,
    network_info,
    normalize_network_info,
    pc_info,
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED_SITES = ("paradex1", "paradex2", "robothome", "paraoffice")
# Discovered rather than hard-coded, so a profile added later is covered too.
DISCOVERED_SITES = tuple(list_sites())


@pytest.fixture(autouse=True)
def clean_site_cache(monkeypatch):
    """Every test starts from a known, un-cached, un-selected state."""
    monkeypatch.delenv(SITE_ENV_VAR, raising=False)
    system.reload_site_config()
    yield
    system.reload_site_config()


def write_profile(root, name, pc=None, network=None, camera=None):
    profile = root / name
    profile.mkdir(parents=True, exist_ok=True)
    if pc is None:
        pc = {"capture1": {"ip": "192.168.0.11", "cam_list": ["11111111"]}}
    (profile / "pc.json").write_text(json.dumps(pc))
    if network is not None:
        (profile / "network.json").write_text(json.dumps(network))
    if camera is not None:
        (profile / "camera.json").write_text(json.dumps(camera))
    return profile


def select(monkeypatch, profile):
    monkeypatch.setenv(SITE_ENV_VAR, str(profile))
    system.reload_site_config()


# --------------------------------------------------------------------------
# import safety
# --------------------------------------------------------------------------


def _run_python(snippet, env_overrides):
    env = dict(os.environ)
    env.pop(SITE_ENV_VAR, None)
    env["PYTHONPATH"] = REPO_ROOT
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", snippet], env=env, capture_output=True, text=True
    )


def test_importing_the_package_never_reads_site_config(tmp_path):
    """The headline guarantee: a fresh clone can import paradex.

    Pointed at an empty profile directory, so pc.json and network.json are
    provably unreadable no matter what system/current happens to be in this
    working tree -- a module-level json.load() could not survive this.
    """
    empty = tmp_path / "empty_profile"
    empty.mkdir()
    result = _run_python(
        "import paradex.utils.system as s\n"
        "import paradex.dataset_acqusition.capture\n"
        "import paradex.io.robot_controller\n"
        "import paradex.calibration.utils\n"
        "print('imports ok')\n",
        {SITE_ENV_VAR: str(empty)},
    )
    assert result.returncode == 0, result.stderr
    assert "imports ok" in result.stdout


def test_import_succeeds_with_no_profile_selected_at_all(tmp_path):
    result = _run_python(
        "import paradex.utils.system as s\n"
        "s.system_dir = %r\n"
        "s.current_link = %r\n"
        "try:\n"
        "    s.network_info['xsens']\n"
        "except s.SiteConfigError as error:\n"
        "    assert 'set_system.sh' in str(error), error\n"
        "    print('raised on use, not on import')\n"
        "else:\n"
        "    raise AssertionError('expected SiteConfigError')\n"
        % (str(tmp_path), str(tmp_path / "current")),
        {},
    )
    assert result.returncode == 0, result.stderr
    assert "raised on use, not on import" in result.stdout


def test_a_trailing_slash_on_the_site_name_is_tolerated():
    # PARADEX_SITE=paradex1/ is what shell tab-completion produces.
    result = _run_python(
        "from paradex.utils.system import get_pc_list; print(sorted(get_pc_list())[0])",
        {SITE_ENV_VAR: "paradex1/"},
    )
    assert result.returncode == 0, result.stderr
    assert "capture1" in result.stdout


def test_a_broken_system_current_symlink_is_named_in_the_error(
    monkeypatch, tmp_path
):
    link = tmp_path / "current"
    link.symlink_to("gone_away")
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(link))
    system.reload_site_config()

    with pytest.raises(SiteConfigError) as excinfo:
        get_pc_list()

    message = str(excinfo.value)
    assert "broken symlink" in message
    assert "gone_away" in message
    assert "script/set_system.sh" in message


def test_config_dir_is_a_plain_string_for_os_path_join():
    # paradex.image.aruco / paradex.calibration.utils do
    # os.path.join(config_dir, ...), which needs a real str.
    assert isinstance(system.config_dir, str)
    assert os.path.join(system.config_dir, "charuco_info.json").endswith(
        "charuco_info.json"
    )


# --------------------------------------------------------------------------
# actionable errors
# --------------------------------------------------------------------------


def test_using_config_without_a_profile_names_set_system_sh(monkeypatch, tmp_path):
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(tmp_path / "current"))
    write_profile(tmp_path, "sitea")
    system.reload_site_config()

    with pytest.raises(SiteConfigError) as excinfo:
        network_info["xsens"]

    message = str(excinfo.value)
    assert "script/set_system.sh" in message
    assert SITE_ENV_VAR in message
    assert "sitea" in message


def test_unknown_profile_name_is_reported_with_the_available_ones(monkeypatch):
    monkeypatch.setenv(SITE_ENV_VAR, "definitely_not_a_site")
    system.reload_site_config()

    with pytest.raises(SiteConfigError) as excinfo:
        get_pc_list()

    message = str(excinfo.value)
    assert "definitely_not_a_site" in message
    assert "script/set_system.sh" in message
    for site in SHIPPED_SITES:
        assert site in message


def test_missing_timestamp_key_gives_a_clear_message_not_a_bare_keyerror(
    monkeypatch, tmp_path
):
    profile = write_profile(
        tmp_path, "notimestamp", network={"xsens": 9763, "remote_camera": 5563}
    )
    select(monkeypatch, profile)

    with pytest.raises(KeyError) as excinfo:
        # This is exactly what dataset_acqusition/capture.py does.
        network_info["timestamp"]["param"]

    assert isinstance(excinfo.value, SiteConfigKeyError)
    message = str(excinfo.value)
    assert "timestamp" in message
    assert "network.json" in message
    assert "notimestamp" in message
    # The keys that *are* defined must be listed so the fix is obvious.
    assert "xsens" in message
    assert "script/set_system.sh" in message
    # A bare KeyError repr would be just "'timestamp'".
    assert message != "'timestamp'"


def test_missing_pc_entry_also_reports_the_defined_ones(monkeypatch, tmp_path):
    profile = write_profile(tmp_path, "onepc")
    select(monkeypatch, profile)

    with pytest.raises(SiteConfigKeyError) as excinfo:
        get_pc_ip("capture99")

    assert "capture99" in str(excinfo.value)
    assert "capture1" in str(excinfo.value)


def test_profile_without_network_json_reports_the_missing_file(monkeypatch, tmp_path):
    profile = write_profile(tmp_path, "nonetwork")
    select(monkeypatch, profile)

    with pytest.raises(SiteConfigError) as excinfo:
        list(network_info)

    assert "network.json" in str(excinfo.value)
    assert "script/set_system.sh" in str(excinfo.value)


def test_invalid_json_is_reported_with_the_path(monkeypatch, tmp_path):
    profile = write_profile(tmp_path, "badjson")
    (profile / "network.json").write_text("{not json")
    select(monkeypatch, profile)

    with pytest.raises(SiteConfigError) as excinfo:
        network_info["xsens"]

    assert "network.json" in str(excinfo.value)
    assert "not valid JSON" in str(excinfo.value)


# --------------------------------------------------------------------------
# PARADEX_SITE selection
# --------------------------------------------------------------------------


def test_paradex_site_env_var_selects_a_profile_without_a_symlink(
    monkeypatch, tmp_path
):
    profile = write_profile(
        tmp_path,
        "envsite",
        pc={"boxa": {"ip": "10.0.0.7", "cam_list": ["777"]}},
        network={"xsens": 1234},
    )
    select(monkeypatch, profile)

    assert get_pc_list() == ["boxa"]
    assert get_pc_ip("boxa") == "10.0.0.7"
    assert get_camera_list("boxa") == ["777"]
    assert network_info["xsens"]["param"]["port"] == 1234


def test_paradex_site_accepts_a_bare_profile_name(monkeypatch):
    monkeypatch.setenv(SITE_ENV_VAR, "paradex1")
    system.reload_site_config()

    assert system.active_site() == "paradex1"
    assert "capture12" in get_pc_list()


def test_switching_paradex_site_reloads_without_a_module_reload(
    monkeypatch, tmp_path
):
    first = write_profile(tmp_path, "one", pc={"a": {"ip": "1.1.1.1", "cam_list": []}})
    second = write_profile(tmp_path, "two", pc={"b": {"ip": "2.2.2.2", "cam_list": []}})

    select(monkeypatch, first)
    assert get_pc_list() == ["a"]

    monkeypatch.setenv(SITE_ENV_VAR, str(second))
    assert get_pc_list() == ["b"]


def test_system_current_symlink_still_selects_a_profile(monkeypatch, tmp_path):
    write_profile(tmp_path, "linked", pc={"z": {"ip": "9.9.9.9", "cam_list": []}})
    link = tmp_path / "current"
    link.symlink_to("linked")
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(link))
    system.reload_site_config()

    assert system.active_site() == "linked"
    assert get_pc_list() == ["z"]


def test_env_var_wins_over_the_symlink(monkeypatch, tmp_path):
    write_profile(tmp_path, "linked", pc={"z": {"ip": "9.9.9.9", "cam_list": []}})
    override = write_profile(
        tmp_path, "override", pc={"o": {"ip": "8.8.8.8", "cam_list": []}}
    )
    link = tmp_path / "current"
    link.symlink_to("linked")
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(link))
    select(monkeypatch, override)

    assert get_pc_list() == ["o"]


# --------------------------------------------------------------------------
# network.json schema normalisation
# --------------------------------------------------------------------------


def test_both_network_schema_forms_normalize_identically():
    flat = {
        "xsens": 9763,
        "metaquest": {"ip": "192.168.0.2", "port": 8088},
        "xarm": "192.168.1.196",
        "franka": "172.16.0.2",
        "signal_generator": "/dev/usbtmc1",
        "remote_camera": 5563,
    }
    nested = {
        "xsens": {"name": "xsens", "param": {"port": 9763}},
        "metaquest": {
            "name": "metaquest",
            "param": {"ip": "192.168.0.2", "port": 8088},
        },
        "xarm": {"name": "xarm", "param": {"ip": "192.168.1.196"}},
        "franka": {"name": "franka", "param": {"ip": "172.16.0.2"}},
        "signal_generator": {
            "name": "signal_generator",
            "param": {"addr": "/dev/usbtmc1"},
        },
        "remote_camera": 5563,
    }

    assert normalize_network_info(flat) == normalize_network_info(nested)


def test_normalization_leaves_bare_ports_alone():
    normalized = normalize_network_info({"remote_camera": 5563, "viser": 5572})

    assert normalized["remote_camera"] == 5563
    assert normalized["viser"] == 5572


def test_normalization_fills_in_a_missing_name_but_keeps_an_explicit_one():
    normalized = normalize_network_info(
        {
            "timestamp": {"param": {"cam_type": "aravis", "name": "22645026"}},
            "signal_generator": {"name": "UTG900", "param": {"addr": "/dev/usbtmc1"}},
        }
    )

    assert normalized["timestamp"]["name"] == "timestamp"
    assert normalized["signal_generator"]["name"] == "UTG900"
    assert normalized["timestamp"]["param"]["name"] == "22645026"


def test_normalization_does_not_mutate_the_parsed_json():
    raw = {"metaquest": {"ip": "192.168.0.2"}}
    normalize_network_info(raw)

    assert raw == {"metaquest": {"ip": "192.168.0.2"}}


def test_flat_profile_supports_the_nested_access_pattern(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path,
        "flat",
        network={"xsens": 9763, "signal_generator": "/dev/usbtmc1"},
    )
    select(monkeypatch, profile)

    assert network_info["xsens"]["param"] == {"port": 9763}
    assert network_info["signal_generator"]["param"] == {"addr": "/dev/usbtmc1"}


# --------------------------------------------------------------------------
# the lazy objects must behave like the dicts they replaced
# --------------------------------------------------------------------------


def _kwargs_probe(**kwargs):
    return kwargs


def test_double_star_unpacking_of_a_param_block(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path, "unpack", network={"signal_generator": "/dev/usbtmc1"}
    )
    select(monkeypatch, profile)

    # UTGE900(**network_info["signal_generator"]["param"])
    assert _kwargs_probe(**network_info["signal_generator"]["param"]) == {
        "addr": "/dev/usbtmc1"
    }


def test_double_star_unpacking_of_the_lazy_mapping_itself(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path, "unpackall", pc={"a": {"ip": "1.1.1.1", "cam_list": []}}
    )
    select(monkeypatch, profile)

    assert _kwargs_probe(**pc_info) == {"a": {"ip": "1.1.1.1", "cam_list": []}}


def test_merged_param_dict_and_dict_copy(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path, "merge", network={"xarm": {"name": "xarm", "param": {"ip": "1.2.3.4"}}}
    )
    select(monkeypatch, profile)

    # paradex/io/robot_controller/__init__.py
    merged = {**network_info["xarm"]["param"], "is_radian": True}
    assert merged == {"ip": "1.2.3.4", "is_radian": True}
    assert dict(network_info["xarm"]["param"]) == {"ip": "1.2.3.4"}


def test_contains_get_iteration_len_and_equality(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path,
        "mapping",
        pc={
            "a": {"ip": "1.1.1.1", "cam_list": ["1"]},
            "b": {"ip": "2.2.2.2", "cam_list": ["2"]},
        },
        network={"xsens": 9763, "remote_camera": 5563},
    )
    select(monkeypatch, profile)

    assert "a" in pc_info
    assert "zzz" not in pc_info
    assert pc_info.get("zzz") is None
    assert pc_info.get("zzz", "fallback") == "fallback"
    assert pc_info.get("a")["ip"] == "1.1.1.1"
    assert sorted(pc_info) == ["a", "b"]
    assert sorted(pc_info.keys()) == ["a", "b"]
    assert len(pc_info) == 2
    assert [name for name, _ in sorted(pc_info.items())] == ["a", "b"]
    assert sorted(entry["ip"] for entry in pc_info.values()) == ["1.1.1.1", "2.2.2.2"]
    assert dict(pc_info) == {
        "a": {"ip": "1.1.1.1", "cam_list": ["1"]},
        "b": {"ip": "2.2.2.2", "cam_list": ["2"]},
    }
    assert pc_info == dict(pc_info)

    # src/validate/camera_system/*.py uses the single-argument .get() and then
    # subscripts the result.
    assert network_info.get("xsens")["param"] == {"port": 9763}
    assert list(pc_info.keys()) == get_pc_list()


def test_repr_does_not_raise_without_a_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(tmp_path / "current"))
    system.reload_site_config()

    assert "unavailable" in repr(network_info)


# --------------------------------------------------------------------------
# camera.json
# --------------------------------------------------------------------------


def test_camera_config_reads_the_active_profile(monkeypatch, tmp_path):
    profile = write_profile(
        tmp_path, "cams", camera={"25305460": {"gain": 9.0, "exposure": 2500.0}}
    )
    select(monkeypatch, profile)

    assert get_camera_config()["25305460"]["gain"] == 9.0


def test_camera_config_is_empty_and_non_fatal_without_a_profile(monkeypatch, tmp_path):
    # paradex/io/camera_system/pyspin.py calls this at module import time, so
    # it must degrade instead of raising.
    monkeypatch.setattr(system, "system_dir", str(tmp_path))
    monkeypatch.setattr(system, "current_link", str(tmp_path / "current"))
    system.reload_site_config()

    assert get_camera_config() == {}


def test_camera_config_is_empty_when_the_profile_ships_none(monkeypatch, tmp_path):
    profile = write_profile(tmp_path, "nocams")
    select(monkeypatch, profile)

    assert get_camera_config() == {}


# --------------------------------------------------------------------------
# the profiles that actually ship in this repo
# --------------------------------------------------------------------------


def test_all_four_documented_profiles_are_present():
    assert set(SHIPPED_SITES) <= set(DISCOVERED_SITES)


@pytest.mark.parametrize("site", DISCOVERED_SITES)
def test_every_shipped_profile_loads(monkeypatch, site):
    monkeypatch.setenv(SITE_ENV_VAR, site)
    system.reload_site_config()

    assert site in list_sites()
    assert len(get_pc_list()) >= 1
    for pc in get_pc_list():
        assert isinstance(get_pc_ip(pc), str)
        assert isinstance(get_camera_list(pc), list)
    assert isinstance(get_camera_config(), dict)


@pytest.mark.parametrize("site", DISCOVERED_SITES)
def test_every_shipped_profile_exposes_xsens_style_params(monkeypatch, site):
    monkeypatch.setenv(SITE_ENV_VAR, site)
    system.reload_site_config()

    for key in network_info:
        entry = network_info[key]
        if isinstance(entry, dict):
            assert "param" in entry, f"{site}: {key} did not normalise"
            assert isinstance(entry["param"], dict)
            assert "name" in entry


@pytest.mark.parametrize("site", ("paradex1", "paradex2", "robothome"))
def test_legacy_profiles_expose_xsens_port_uniformly(monkeypatch, site):
    monkeypatch.setenv(SITE_ENV_VAR, site)
    system.reload_site_config()

    assert network_info["xsens"]["param"] == {"port": 9763}


def test_paraoffice_profile_describes_the_openarm_lab(monkeypatch):
    monkeypatch.setenv(SITE_ENV_VAR, "paraoffice")
    system.reload_site_config()

    assert network_info["openarm"]["param"]["ip"] == "10.10.0.1"
    assert network_info["openarm"]["param"]["ros_domain_id"] == 200
    assert network_info["foxglove_bridge"]["param"]["port"] == 8765
    assert network_info["lichtblick"]["param"]["port"] == 8081
    assert (
        network_info["vive"]["topics"]["right_hand"]
        == "/vive_trackers/right_hand/pose"
    )
    assert network_info["manus"]["topics"]["glove_0"] == "/manus_glove_0"
    assert (
        network_info["openarm"]["topics"]["arm_trajectory"]
        == "/openarm/arm_controller/joint_trajectory"
    )
    assert network_info["remote_camera"] == 5563
    assert network_info["preview"] == 5484
    # Unknown values are explicit placeholders, never invented.
    assert network_info["timestamp"]["param"]["name"] is None
    assert network_info["signal_generator"]["param"]["addr"] is None


def test_paraoffice_camera_config_covers_the_usb3_zed_cameras(monkeypatch):
    monkeypatch.setenv(SITE_ENV_VAR, "paraoffice")
    system.reload_site_config()

    camera_config = get_camera_config()
    assert "15200224" in camera_config
    assert "36150681" in camera_config
    # The USB-2 ZED is SDK-invisible and must not be claimed as available.
    assert "38895052" not in camera_config


def test_set_system_sh_lists_profiles_and_rejects_unknown_ones():
    script = os.path.join(REPO_ROOT, "script", "set_system.sh")

    listed = subprocess.run(
        ["bash", script], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert listed.returncode == 0
    for site in SHIPPED_SITES:
        assert site in listed.stdout

    rejected = subprocess.run(
        ["bash", script, "not_a_site"], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert rejected.returncode != 0
    assert "not_a_site" in rejected.stderr
    assert "paraoffice" in rejected.stderr
