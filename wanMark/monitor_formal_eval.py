from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import parse, request


DEFAULT_ATTACKS = {
    "spatial": ["no_attack", "crf30", "crf35", "gaussian_std5", "gaussian_sigma1"],
    "temporal": ["full_frame_shuffle", "insert_count40", "delete_count28", "frame_average2"],
}


@dataclass
class FileStamp:
    path: str
    mtime_utc: str
    epoch: float


def _fmt_ts(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _latest_file_under(root: Path) -> FileStamp | None:
    if not root.exists():
        return None
    latest: Path | None = None
    latest_ts: float | None = None
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            ts = p.stat().st_mtime
        except OSError:
            continue
        if latest_ts is None or ts > latest_ts:
            latest = p
            latest_ts = ts
    if latest is None or latest_ts is None:
        return None
    return FileStamp(path=str(latest), mtime_utc=_fmt_ts(latest_ts) or "", epoch=latest_ts)


def _count_children_with_file(root: Path, pattern: str) -> int:
    if not root.exists():
        return 0
    return sum(1 for _ in root.glob(f"*/{pattern}"))


def _tail_lines(path: Path, limit: int = 40) -> list[str]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    return lines[-limit:]


def _safe_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_state_file(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return _safe_read_json(path) or {}


def _find_matching_processes(experiment_name: str) -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,etime,cmd"],
            text=True,
        )
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        if experiment_name not in line:
            continue
        if "grep" in line or "monitor_formal_eval.py" in line:
            continue
        parts = line.strip().split(maxsplit=2)
        if len(parts) < 3:
            continue
        rows.append(
            {
                "pid": parts[0],
                "etime": parts[1],
                "cmd": parts[2],
            }
        )
    return rows


def _gpu_snapshot() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3:
            continue
        rows.append(
            {
                "pid": parts[0],
                "process_name": parts[1],
                "used_memory": parts[2],
            }
        )
    return rows


def _attack_status(attack_root: Path, expected_samples: int) -> dict[str, Any]:
    exists = attack_root.exists()
    reports = _count_children_with_file(attack_root, "extract_report.json") if exists else 0
    videos = _count_children_with_file(attack_root, "video.mp4") if exists else 0
    raws = _count_children_with_file(attack_root, "video_attacked_raw.mp4") if exists else 0
    summary_path = attack_root / "summary.json"
    summary = _safe_read_json(summary_path) if summary_path.exists() else None
    latest = _latest_file_under(attack_root) if exists else None

    return {
        "exists": exists,
        "expected_samples": expected_samples,
        "prepared_video_count": videos,
        "prepared_raw_video_count": raws,
        "extract_report_count": reports,
        "summary_path": str(summary_path) if summary_path.exists() else None,
        "average_final_accuracy": None if summary is None else summary.get("average_final_accuracy"),
        "average_final_mean_confidence": None if summary is None else summary.get("average_final_mean_confidence"),
        "latest_file": None
        if latest is None
        else {
            "path": latest.path,
            "mtime_utc": latest.mtime_utc,
        },
    }


def _detect_terminal_state(status: dict[str, Any]) -> tuple[str, str]:
    if status.get("is_running"):
        return "running", "process_alive"

    if status.get("formal_summary_path"):
        return "success", "formal_summary_present"

    if status.get("overall_summary_path"):
        return "success", "overall_summary_present"

    watermarked_summary_path = status.get("watermarked_suite_summary_path")
    if watermarked_summary_path:
        return "error", "watermarked_suite_finished_but_formal_summary_missing"

    return "error", "process_missing_and_no_completion_summary"


def _build_terminal_notification_text(status: dict[str, Any]) -> tuple[str, str]:
    experiment_name = status["experiment_name"]
    terminal_state = status["terminal_state"]
    reason = status["terminal_reason"]
    latest = status.get("latest_file") or {}
    latest_path = latest.get("path")
    latest_time = latest.get("mtime_utc")

    title = f"[WanMark] {experiment_name} {terminal_state.upper()}"
    lines = [
        f"experiment_name: {experiment_name}",
        f"terminal_state: {terminal_state}",
        f"terminal_reason: {reason}",
        f"generated_at_utc: {status.get('generated_at_utc')}",
    ]
    if latest_path:
        lines.append(f"latest_file_time: {latest_time}")
        lines.append(f"latest_file_path: {latest_path}")

    for summary_key in ("formal_summary_path", "overall_summary_path", "watermarked_suite_summary_path"):
        if status.get(summary_key):
            lines.append(f"{summary_key}: {status.get(summary_key)}")

    for group in ("spatial", "temporal"):
        lines.append(f"{group}:")
        for attack, info in status[group].items():
            if not info["exists"]:
                continue
            lines.append(
                f"  {attack}: reports={info['extract_report_count']}/{info['expected_samples']} "
                f"avg_final_accuracy={info['average_final_accuracy']} "
                f"avg_final_conf={info['average_final_mean_confidence']}"
            )

    if status.get("log_tail"):
        lines.append("log_tail:")
        for line in status["log_tail"][-20:]:
            lines.append(f"  {line}")

    return title, "\n".join(lines)


def _post_webhook(
    *,
    url: str,
    fmt: str,
    title: str,
    text: str,
    status: dict[str, Any],
    timeout_seconds: int,
) -> tuple[bool, str]:
    try:
        if fmt == "generic_json":
            data = json.dumps(
                {
                    "title": title,
                    "text": text,
                    "terminal_state": status.get("terminal_state"),
                    "terminal_reason": status.get("terminal_reason"),
                    "status": status,
                }
            ).encode("utf-8")
            req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        elif fmt == "serverchan":
            data = parse.urlencode({"title": title, "desp": text}).encode("utf-8")
            req = request.Request(url, data=data)
        elif fmt == "dingtalk":
            data = json.dumps({"msgtype": "text", "text": {"content": f"{title}\n{text}"}}).encode("utf-8")
            req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        elif fmt == "feishu":
            data = json.dumps({"msg_type": "text", "content": {"text": f"{title}\n{text}"}}).encode("utf-8")
            req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        else:
            return False, f"unsupported webhook format: {fmt}"

        with request.urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read(512).decode("utf-8", errors="replace")
            return True, f"http_status={getattr(resp, 'status', 'unknown')} body={body}"
    except Exception as exc:
        return False, repr(exc)


def _run_shutdown_command(command: str, dry_run: bool) -> tuple[bool, str]:
    if dry_run:
        return True, f"dry_run: {command}"
    try:
        completed = subprocess.run(
            command,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return True, completed.stdout[-500:] if completed.stdout else "ok"
    except subprocess.CalledProcessError as exc:
        output = exc.stdout if exc.stdout else str(exc)
        return False, output[-500:]


def build_status(
    *,
    experiment_root: Path,
    experiment_name: str,
    log_path: Path | None,
    num_samples: int,
    reduced_attack_sample_attacks: list[str],
    reduced_attack_sample_count: int | None,
) -> dict[str, Any]:
    processes = _find_matching_processes(experiment_name)
    gpu_rows = _gpu_snapshot()
    latest = _latest_file_under(experiment_root)

    status: dict[str, Any] = {
        "experiment_name": experiment_name,
        "experiment_root": str(experiment_root),
        "exists": experiment_root.exists(),
        "is_running": bool(processes),
        "processes": processes,
        "gpu_processes": gpu_rows,
        "latest_file": None
        if latest is None
        else {
            "path": latest.path,
            "mtime_utc": latest.mtime_utc,
        },
        "spatial": {},
        "temporal": {},
    }

    for group in ("spatial", "temporal"):
        group_root = experiment_root / "watermarked_suite" / group
        for attack in DEFAULT_ATTACKS[group]:
            expected = (
                reduced_attack_sample_count
                if reduced_attack_sample_count is not None and attack in reduced_attack_sample_attacks
                else num_samples
            )
            status[group][attack] = _attack_status(group_root / attack, expected)

    overall_path = experiment_root / "overall_summary.json"
    formal_summary_path = experiment_root / "formal_summary.json"
    watermarked_suite_summary_path = experiment_root / "watermarked_suite" / "overall_summary.json"
    if overall_path.exists():
        status["overall_summary_path"] = str(overall_path)
        status["overall_summary"] = _safe_read_json(overall_path)
    else:
        status["overall_summary_path"] = None
        status["overall_summary"] = None

    if formal_summary_path.exists():
        status["formal_summary_path"] = str(formal_summary_path)
        status["formal_summary"] = _safe_read_json(formal_summary_path)
    else:
        status["formal_summary_path"] = None
        status["formal_summary"] = None

    if watermarked_suite_summary_path.exists():
        status["watermarked_suite_summary_path"] = str(watermarked_suite_summary_path)
        status["watermarked_suite_summary"] = _safe_read_json(watermarked_suite_summary_path)
    else:
        status["watermarked_suite_summary_path"] = None
        status["watermarked_suite_summary"] = None

    if log_path is not None:
        status["log_path"] = str(log_path)
        status["log_tail"] = _tail_lines(log_path, limit=40)
        if log_path.exists():
            ts = log_path.stat().st_mtime
            status["log_mtime_utc"] = _fmt_ts(ts)
        else:
            status["log_mtime_utc"] = None

    status["generated_at_utc"] = _fmt_ts(time.time())
    terminal_state, terminal_reason = _detect_terminal_state(status)
    status["terminal_state"] = terminal_state
    status["terminal_reason"] = terminal_reason
    return status


def render_text(status: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"experiment_name: {status['experiment_name']}")
    lines.append(f"is_running: {status['is_running']}")
    lines.append(f"terminal_state: {status['terminal_state']}")
    lines.append(f"terminal_reason: {status['terminal_reason']}")
    lines.append(f"generated_at_utc: {status['generated_at_utc']}")
    latest = status.get("latest_file")
    if latest:
        lines.append(f"latest_file_time: {latest['mtime_utc']}")
        lines.append(f"latest_file_path: {latest['path']}")
    if status.get("log_path"):
        lines.append(f"log_path: {status['log_path']}")
        lines.append(f"log_mtime_utc: {status.get('log_mtime_utc')}")

    if status.get("processes"):
        lines.append("processes:")
        for item in status["processes"]:
            lines.append(f"  pid={item['pid']} etime={item['etime']} cmd={item['cmd']}")

    for group in ("spatial", "temporal"):
        lines.append(f"{group}:")
        for attack, info in status[group].items():
            if not info["exists"]:
                lines.append(f"  {attack}: missing")
                continue
            lines.append(
                f"  {attack}: reports={info['extract_report_count']}/{info['expected_samples']} "
                f"videos={info['prepared_video_count']} avg_final_accuracy={info['average_final_accuracy']} "
                f"avg_final_conf={info['average_final_mean_confidence']}"
            )
            if info.get("latest_file"):
                lines.append(
                    f"    latest={info['latest_file']['mtime_utc']} {info['latest_file']['path']}"
                )

    if status.get("log_tail"):
        lines.append("log_tail:")
        for line in status["log_tail"][-20:]:
            lines.append(f"  {line}")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor Wan formal evaluation progress.")
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--experiment-name", required=True, type=str)
    parser.add_argument("--log-path", default=None, type=Path)
    parser.add_argument("--num-samples", default=80, type=int)
    parser.add_argument("--reduced-attack-sample-attacks", nargs="*", default=[])
    parser.add_argument("--reduced-attack-sample-count", default=None, type=int)
    parser.add_argument("--status-json", default=None, type=Path)
    parser.add_argument("--status-text", default=None, type=Path)
    parser.add_argument("--watch-interval-seconds", default=None, type=int)
    parser.add_argument("--terminal-state-file", default=None, type=Path)
    parser.add_argument(
        "--notify-webhook-format",
        default="generic_json",
        choices=["generic_json", "serverchan", "dingtalk", "feishu"],
        type=str,
    )
    parser.add_argument("--notify-webhook-url", default=None, type=str)
    parser.add_argument("--notify-timeout-seconds", default=15, type=int)
    parser.add_argument("--shutdown-on-terminal", action="store_true")
    parser.add_argument("--shutdown-command", default="/usr/sbin/poweroff", type=str)
    parser.add_argument("--shutdown-delay-seconds", default=30, type=int)
    parser.add_argument("--dry-run-terminal-actions", action="store_true")
    return parser.parse_args()


def write_status_outputs(status: dict[str, Any], status_json: Path | None, status_text: Path | None) -> None:
    if status_json is not None:
        status_json.parent.mkdir(parents=True, exist_ok=True)
        status_json.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if status_text is not None:
        status_text.parent.mkdir(parents=True, exist_ok=True)
        status_text.write_text(render_text(status), encoding="utf-8")


def run_once(args: argparse.Namespace) -> dict[str, Any]:
    return build_status(
        experiment_root=args.experiment_root,
        experiment_name=args.experiment_name,
        log_path=args.log_path,
        num_samples=args.num_samples,
        reduced_attack_sample_attacks=list(args.reduced_attack_sample_attacks),
        reduced_attack_sample_count=args.reduced_attack_sample_count,
    )


def _handle_terminal_actions(args: argparse.Namespace, status: dict[str, Any]) -> None:
    state_file = args.terminal_state_file
    stored = _load_state_file(state_file)
    if stored.get("handled_terminal_state") == status.get("terminal_state") and stored.get("experiment_name") == status.get("experiment_name"):
        return

    title, text = _build_terminal_notification_text(status)
    action_result: dict[str, Any] = {
        "experiment_name": status.get("experiment_name"),
        "handled_terminal_state": status.get("terminal_state"),
        "handled_terminal_reason": status.get("terminal_reason"),
        "handled_at_utc": _fmt_ts(time.time()),
    }

    if args.notify_webhook_url:
        ok, detail = _post_webhook(
            url=args.notify_webhook_url,
            fmt=args.notify_webhook_format,
            title=title,
            text=text,
            status=status,
            timeout_seconds=max(1, int(args.notify_timeout_seconds)),
        )
        action_result["notification"] = {
            "attempted": True,
            "ok": ok,
            "detail": detail,
            "format": args.notify_webhook_format,
            "url": args.notify_webhook_url,
        }
    else:
        action_result["notification"] = {
            "attempted": False,
            "ok": None,
            "detail": "notify_webhook_url not configured",
        }

    if state_file is not None:
        _safe_write_json(state_file, action_result)

    if args.shutdown_on_terminal:
        delay_seconds = max(0, int(args.shutdown_delay_seconds))
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        ok, detail = _run_shutdown_command(args.shutdown_command, args.dry_run_terminal_actions)
        action_result["shutdown"] = {
            "attempted": True,
            "ok": ok,
            "detail": detail,
            "command": args.shutdown_command,
            "delay_seconds": delay_seconds,
            "dry_run": bool(args.dry_run_terminal_actions),
        }
        if state_file is not None:
            _safe_write_json(state_file, action_result)


def main() -> None:
    args = parse_args()

    if args.terminal_state_file is None:
        args.terminal_state_file = args.experiment_root / "monitor_terminal_state.json"

    if args.watch_interval_seconds is None:
        status = run_once(args)
        write_status_outputs(status, args.status_json, args.status_text)
        print(render_text(status), end="")
        return

    while True:
        status = run_once(args)
        write_status_outputs(status, args.status_json, args.status_text)
        print(render_text(status), end="")
        if not status.get("is_running", False):
            _handle_terminal_actions(args, status)
            break
        time.sleep(max(1, int(args.watch_interval_seconds)))


if __name__ == "__main__":
    main()
