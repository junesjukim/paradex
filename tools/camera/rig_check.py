#!/usr/bin/env python3
"""Pre-flight check for the five-camera OpenArm teleop rig.

Run this before every teleop session.  It reads
``system/paraoffice/camera_rig.json``, enumerates what is actually present, and
prints a per-camera OK/MISSING table with an actionable message for each problem
(a ZED on a USB 2.0 port, a NUC that is up but has no D405 agent, a serial that
is still a placeholder, ...).

    python tools/camera/rig_check.py            # real enumeration
    python tools/camera/rig_check.py --dry-run  # simulated backends, no hardware
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from paradex.io.camera_system.teleop_rig import (  # noqa: E402
    TeleopCameraRig,
    TeleopRigError,
    default_rig_config_path,
)


STATUS_ORDER = {"OK": 0, "DEGRADED": 1, "UNKNOWN": 2, "DISABLED": 3, "MISSING": 4}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify that all five teleop cameras are present and usable."
    )
    parser.add_argument(
        "--config",
        default=default_rig_config_path(),
        help="Path to camera_rig.json (default: system/paraoffice/camera_rig.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use simulated backends instead of touching hardware.",
    )
    parser.add_argument(
        "--zed-python",
        default=None,
        help="Interpreter that has pyzed (overrides hosts.local.param.zed_python).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help="Per-probe network timeout in seconds (default: 1.0)",
    )
    parser.add_argument("--json", action="store_true", help="Emit the raw report as JSON.")
    return parser.parse_args()


def build_rig(args):
    rig = TeleopCameraRig(args.config, simulated=args.dry_run)
    if args.zed_python:
        rig.config.hosts["local"].zed_python = args.zed_python
    return rig


def print_table(report):
    rows = []
    for role, entry in report["cameras"].items():
        rows.append(
            (
                STATUS_ORDER.get(entry["status"], 9),
                role,
                entry["status"],
                entry["type"],
                entry["serial"],
                entry["host"],
                "{}x{}@{:g}".format(entry["resolution"][0], entry["resolution"][1], entry["fps_configured"]),
                entry.get("detail", ""),
            )
        )
    rows.sort(key=lambda r: (r[0], r[1]))

    header = "{:<13} {:<9} {:<6} {:<22} {:<6} {:<14} {}".format(
        "ROLE", "STATUS", "TYPE", "SERIAL", "HOST", "MODE", "DETAIL"
    )
    print(header)
    print("-" * min(len(header) + 40, 150))
    for _, role, status, cam_type, serial, host, mode, detail in rows:
        print(
            "{:<13} {:<9} {:<6} {:<22} {:<6} {:<14} {}".format(
                role, status, cam_type, serial, host, mode, detail
            )
        )


def print_hints(report):
    printed = False
    for role, entry in report["cameras"].items():
        for hint in entry.get("hints", []):
            if not printed:
                print("\nACTION REQUIRED")
                print("-" * 60)
                printed = True
            print("  [{}] {}".format(role, hint))
    return printed


def print_context(report):
    zed = report.get("zed_sdk") or {}
    if not zed.get("skipped"):
        if zed.get("available"):
            serials = ", ".join(sorted(str(d.get("serial")) for d in zed.get("devices", []))) or "none"
            print("\nZED SDK ({}): {}".format(zed.get("via"), serials))
        else:
            print("\nZED SDK: unavailable - {}".format(zed.get("error")))
    usb = report.get("usb") or {}
    if usb.get("available"):
        parts = []
        for serial, entry in sorted(usb.get("serials", {}).items()):
            speed = entry.get("link_speed_mbps")
            link = entry.get("link_class", "unknown")
            parts.append(
                "{} ({}, {})".format(
                    serial,
                    entry.get("model") or "?",
                    "{} @ {} Mbps".format(link, speed) if speed else link,
                )
            )
        print("USB Stereolabs devices: {}".format("; ".join(parts) or "none"))
    for name, probe in (report.get("hosts") or {}).items():
        if probe.get("status") == "local":
            continue
        print(
            "Host {} ({}): {} [agent:{} clock:{}]".format(
                name,
                probe.get("ip"),
                probe.get("status"),
                "up" if probe.get("agent", {}).get("reachable") else "down",
                "up" if probe.get("clock", {}).get("reachable") else "down",
            )
        )


def main():
    args = parse_args()
    try:
        rig = build_rig(args)
        report = rig.preflight(timeout=args.timeout)
    except TeleopRigError as exc:
        print("rig_check: {}".format(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["ok"] else 1

    print("=" * 78)
    print(
        "PARADEX TELEOP RIG PRE-FLIGHT  |  {}{}".format(
            report["rig_name"], "  (DRY RUN)" if report["simulated"] else ""
        )
    )
    print("config: {}".format(report["config_source"]))
    print("failure policy: {}".format(report["failure_policy"]))
    print("=" * 78)
    print_table(report)
    print_context(report)
    print_hints(report)

    total = len(report["cameras"])
    ok = sum(1 for c in report["cameras"].values() if c["status"] in ("OK", "DEGRADED"))
    print("\n{}/{} cameras usable.".format(ok, total))
    if report["ok"]:
        print("RIG READY.")
        return 0
    print("RIG NOT READY - fix the items above before starting a teleop session.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
