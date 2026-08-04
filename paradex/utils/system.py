"""Active-site (system) configuration.

Every lab is described by a *site profile* directory under ``system/``
(``system/paradex1``, ``system/paraoffice``, ...) holding ``pc.json``,
``network.json`` and optionally ``camera.json`` / ``charuco_info.json``.

The active profile is resolved, in order:

1. the ``PARADEX_SITE`` environment variable - either a profile name
   (``PARADEX_SITE=paraoffice``) or a path to a profile directory, and
2. the ``system/current`` symlink, created by ``script/set_system.sh``.

``system/current`` is gitignored, so it does not exist in a fresh clone.
This module therefore loads **lazily**: importing it never touches the
filesystem, and ``pc_info`` / ``network_info`` behave like the plain dicts
they used to be but read their JSON the first time a value is asked for.
When no profile is selected the error names ``script/set_system.sh`` and
lists the profiles that are available.

``network.json`` exists in two schema generations, and both are accepted:

    "xsens": {"name": "xsens", "param": {"port": 9763}}   # current
    "xsens": 9763                                          # legacy flat

Both normalise to the first form, so ``network_info["xsens"]["param"]``
works on every profile.
"""

import json
import os
from collections.abc import Mapping

SITE_ENV_VAR = "PARADEX_SITE"

system_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "system")
)
current_link = os.path.join(system_dir, "current")

# Directory names under system/ that are not site profiles.
_NON_PROFILE_NAMES = {"current"}

# Legacy flat network.json entries store a bare scalar instead of a
# {"name": ..., "param": {...}} block. Map the scalar onto the keyword the
# corresponding constructor expects. Only entries we have evidence for are
# listed - anything else is passed through untouched rather than guessed.
_FLAT_SCALAR_PARAM_KEY = {
    "xsens": "port",
    "signal_generator": "addr",
    "xarm": "ip",
    "franka": "ip",
}


class SiteConfigError(FileNotFoundError):
    """The active site profile is missing, unselected or unreadable."""


class SiteConfigKeyError(KeyError):
    """A site profile does not define a requested entry."""

    def __str__(self):
        return self.args[0] if self.args else ""


def list_sites() -> list:
    """Return the site profile names available under ``system/``."""
    if not os.path.isdir(system_dir):
        return []
    names = []
    for name in sorted(os.listdir(system_dir)):
        if name.startswith(".") or name in _NON_PROFILE_NAMES:
            continue
        if os.path.isdir(os.path.join(system_dir, name)):
            names.append(name)
    return names


def _available_text() -> str:
    sites = list_sites()
    if not sites:
        return f"no site profiles found in {system_dir}"
    return f"available sites in {system_dir}: {', '.join(sites)}"


def _how_to_select() -> str:
    return (
        "  select one persistently:  bash script/set_system.sh <site>\n"
        f"  or for a single run:      {SITE_ENV_VAR}=<site> python ...\n"
        f"  ({_available_text()})"
    )


def _site_dir_for(name: str) -> str:
    """Resolve a ``PARADEX_SITE`` value to a directory.

    The value is either a profile name (``paraoffice``) or a path to a
    profile directory. A trailing slash, which shell tab-completion adds
    to ``PARADEX_SITE=paraoffice/``, must not turn a name into a path.
    """
    candidate = name.rstrip(os.sep) or name
    if os.path.isabs(candidate) or os.sep in candidate:
        return os.path.abspath(candidate)
    return os.path.join(system_dir, candidate)


def _resolve_site(required: bool = True):
    """Return ``(site_name, site_dir)`` for the active profile.

    ``(None, None)`` is returned when nothing is selected and
    ``required`` is False.
    """
    env_value = os.environ.get(SITE_ENV_VAR, "").strip()
    if env_value:
        site_dir = _site_dir_for(env_value)
        if not os.path.isdir(site_dir):
            raise SiteConfigError(
                f"{SITE_ENV_VAR}={env_value!r} but {site_dir} is not a directory.\n"
                f"{_how_to_select()}"
            )
        return os.path.basename(os.path.normpath(site_dir)), site_dir

    if os.path.isdir(current_link):
        resolved = os.path.realpath(current_link)
        return os.path.basename(resolved), resolved

    if not required:
        return None, None

    if os.path.islink(current_link):
        # A symlink that points at a profile which was renamed or removed.
        reason = (
            f"{current_link} is a broken symlink "
            f"(it points at {os.readlink(current_link)!r})"
        )
    elif os.path.lexists(current_link):
        reason = f"{current_link} exists but is not a directory"
    else:
        reason = f"{current_link} does not exist"
    raise SiteConfigError(
        f"No paradex site configuration is active: {reason} "
        f"and {SITE_ENV_VAR} is unset.\n"
        f"{_how_to_select()}"
    )


def get_config_dir() -> str:
    """Directory of the active site profile. Raises if none is selected."""
    return _resolve_site(required=True)[1]


def active_site():
    """Name of the active site profile, or ``None`` if none is selected."""
    try:
        return _resolve_site(required=False)[0]
    except SiteConfigError:
        return None


def _normalize_network_entry(key, value):
    """Bring one ``network.json`` entry into ``{"name", "param"}`` form."""
    if isinstance(value, dict):
        if "param" in value:
            entry = dict(value)
            entry.setdefault("name", key)
            return entry
        # Legacy flat dict: the whole dict was the parameter block.
        return {"name": key, "param": dict(value)}

    param_key = _FLAT_SCALAR_PARAM_KEY.get(key)
    if param_key is None:
        # Bare ZMQ port numbers and unknown scalars: leave them exactly as
        # written rather than inventing a parameter name for them.
        return value
    return {"name": key, "param": {param_key: value}}


def normalize_network_info(raw: dict) -> dict:
    """Normalize a whole parsed ``network.json`` (both schema generations)."""
    return {key: _normalize_network_entry(key, value) for key, value in raw.items()}


# Cache keyed by the *resolved* profile directory, so switching
# PARADEX_SITE (or re-pointing system/current) picks the new profile up
# without a reload.
_config_cache = {}


def reload_site_config():
    """Drop cached site JSON. Mostly useful for tests."""
    _config_cache.clear()


def _load_site_file(filename, normalize=None):
    """Return ``(data, site_name, path)`` for one file of the active profile."""
    site_name, site_dir = _resolve_site(required=True)
    cache_key = (site_dir, filename)
    cached = _config_cache.get(cache_key)
    if cached is not None:
        return cached

    path = os.path.join(site_dir, filename)
    if not os.path.exists(path):
        raise SiteConfigError(
            f"Site {site_name!r} has no {filename} (looked for {path}).\n"
            f"{_how_to_select()}"
        )
    try:
        with open(path, "r") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as error:
        raise SiteConfigError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise SiteConfigError(
            f"{path} must contain a JSON object, got {type(data).__name__}."
        )
    if normalize is not None:
        data = normalize(data)

    entry = (data, site_name, path)
    _config_cache[cache_key] = entry
    return entry


class _LazySiteConfig(Mapping):
    """Dict-like view of one site JSON file, loaded on first use.

    Supports everything the plain ``dict`` supported at this import path:
    subscripting, ``in``, ``.get()``, ``.keys()/.items()/.values()``,
    iteration, ``len()``, ``dict(...)``, equality against a dict and
    ``**`` unpacking.
    """

    __slots__ = ("_filename", "_normalize")

    def __init__(self, filename, normalize=None):
        self._filename = filename
        self._normalize = normalize

    def _load(self):
        return _load_site_file(self._filename, self._normalize)

    @property
    def data(self) -> dict:
        """The parsed (and normalized) contents as a plain dict."""
        return dict(self._load()[0])

    def __getitem__(self, key):
        data, site_name, path = self._load()
        if key not in data:
            defined = ", ".join(str(name) for name in data) or "(none)"
            raise SiteConfigKeyError(
                f"{key!r} is not defined in {path} (site {site_name!r}).\n"
                f"  defined entries: {defined}\n"
                f"  add it to that file, or switch profiles with: "
                f"bash script/set_system.sh <site>\n"
                f"  ({_available_text()})"
            )
        return data[key]

    def __iter__(self):
        return iter(self._load()[0])

    def __len__(self):
        return len(self._load()[0])

    def __repr__(self):
        try:
            return repr(self._load()[0])
        except SiteConfigError as error:
            return f"<{type(self).__name__} {self._filename} unavailable: {error}>"


pc_info = _LazySiteConfig("pc.json")
network_info = _LazySiteConfig("network.json", normalize=normalize_network_info)

# Resolved once at import for callers that do `from ... import config_dir` and
# then os.path.join() onto it. Falls back to the legacy system/current path so
# that importing this module can never fail; use get_config_dir() when you want
# the error instead.
try:
    config_dir = get_config_dir()
except SiteConfigError:
    config_dir = current_link

pc_name = os.path.basename(os.path.expanduser("~"))

_camera_config_warned = set()


def get_pc_ip(pc_name: str) -> str:
    return pc_info[pc_name]["ip"]


def get_camera_list(pc_name: str = pc_name) -> list:
    return pc_info[pc_name]["cam_list"]


def get_pc_list() -> list:
    return list(pc_info.keys())


def get_camera_config() -> dict:
    """Per-serial gain/exposure overrides, or ``{}`` when there are none.

    Camera overrides are optional (paradex1 ships none), so a missing
    profile or a missing camera.json degrades to an empty table with a
    warning instead of raising - this keeps modules that read it at import
    time loadable.
    """
    try:
        site_name, site_dir = _resolve_site(required=False)
    except SiteConfigError as error:
        print(f"[Warning] {error}")
        return {}
    if site_dir is None:
        if "__unset__" not in _camera_config_warned:
            _camera_config_warned.add("__unset__")
            print(
                "[Warning] No paradex site is active; using empty camera config.\n"
                f"{_how_to_select()}"
            )
        return {}
    cam_config_path = os.path.join(site_dir, "camera.json")
    if not os.path.exists(cam_config_path):
        return {}
    with open(cam_config_path, "r") as handle:
        return json.load(handle)
