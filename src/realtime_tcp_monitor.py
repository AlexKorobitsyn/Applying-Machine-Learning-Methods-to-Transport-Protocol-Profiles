from __future__ import annotations
import argparse
import csv
import datetime as dt
import os
import socket
from pathlib import Path
from typing import Any
from src.net_measurement import load_targets, resolve_system

DEFAULT_OUTPUT = Path("outputs/tcp_reset_events.csv")
def get_ipv4_loc() -> set[str]:
    addrs = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for it in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            addrs.add(it[4][0])
    except OSError:
        pass
    try:
        prob = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        prob.connect(("8.8.8.8", 80))
        addrs.add(prob.getsockname()[0])
        prob.close()
    except OSError:
        pass
    return addrs

def build_ip_to_domain_map(targets_path: Path | None) -> dict[str, str]:
    if targets_path is None or not targets_path.exists():
        return {}
    maping: dict[str, str] = {}
    for domain in load_targets(targets_path):
        addresses, _ = resolve_system(domain)
        for address in addresses:
            maping[address] = domain
    return maping

def tcp_flags_for_text(flags: Any) -> str:
    return str(flags)
def class_event(row: dict[str, str]) -> str:
    flags = row["flags"]
    direct = row["direction"]
    remote_port = row["remote_port"]
    if "R" in flags and direct == "inbound" and remote_port in {"443", "80"}:
        return (
            "входящий RST со стороны удаленного HTTP/HTTPS-узла; "
            "возможен серверный сброс, NAT/прокси или фильтрующее устройство"
        )
    if "R" in flags and direct == "outbound":
        return "RST отправлен локальной машиной или локальным стеком TCP"
    if "F" in flags:
        return "обычное закрытие TCP через FIN, не обязательно блокировка"
    return "TCP-событие требует ручной интерпретации"

def packet_to_row(packet: Any, local_ips: set[str], ip_to_domain: dict[str, str]) -> dict:
    from scapy.layers.inet import IP, TCP
    ip = packet[IP]
    tcp = packet[TCP]
    flags = tcp_flags_for_text(tcp.flags)
    if ip.src in local_ips:
        direction = "outbound"
        local_ip, remote_ip = ip.src, ip.dst
        local_port, remote_port = tcp.sport, tcp.dport
    elif ip.dst in local_ips:
        direction = "inbound"
        local_ip, remote_ip = ip.dst, ip.src
        local_port, remote_port = tcp.dport, tcp.sport
    else:
        direction = "unknown"
        local_ip, remote_ip = ip.dst, ip.src
        local_port, remote_port = tcp.dport, tcp.sport
    row = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "direction": direction,
        "local_ip": str(local_ip),
        "local_port": str(local_port),
        "remote_ip": str(remote_ip),
        "remote_port": str(remote_port),
        "domain_hint": ip_to_domain.get(str(remote_ip), ""),
        "flags": flags,
        "seq": str(tcp.seq),
        "ack": str(tcp.ack),
        "ttl": str(ip.ttl),
        "window": str(tcp.window),
    }
    row["interpretation"] = class_event(row)
    return row

def monitor_tcp_events(
    output_path: Path,
    duration: int,
    interface: str | None = None,
    targets_path: Path | None = None,
    ports: str = "80,443",
) -> None:
    try:
        from scapy.all import sniff
        from scapy.layers.inet import IP, TCP
    except ImportError as error:
        sudo_user = os.environ.get("SUDO_USER")
        user_site_hint = ""
        if sudo_user:
            user_site_hint = (
                "\nСкрипт запущен через sudo, а Scapy установлен только "
                f"для юзера {sudo_user}. Запусти так\n"
                "  sudo PYTHONPATH=$(python3 -m site --user-site) "
                "python3 -m src.realtime_tcp_monitor --duration 90 "
                "--output outputs/tcp_reset_events.csv"
            )
        raise RuntimeError(
            "Scapy не найден в Python, который сейчас выполняет скрипт. "
            f"{user_site_hint}"
        ) from error
    local_ips = get_ipv4_loc()
    ip_to_domain = build_ip_to_domain_map(targets_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "direction",
        "local_ip",
        "local_port",
        "remote_ip",
        "remote_port",
        "domain_hint",
        "flags",
        "seq",
        "ack",
        "ttl",
        "window",
        "interpretation",
    ]
    port_parts = [part.strip() for part in ports.split(",") if part.strip()]
    if not all(part.isdigit() for part in port_parts):
        raise ValueError("Порты через запятую, например 80,443")
    port_filter = " or ".join(f"port {part}" for part in port_parts)
    bpf_filter = (
        "tcp and (tcp[tcpflags] & (tcp-rst|tcp-fin) != 0) "
        f"and ({port_filter})"
    )
    print("Локальные IPv4", ", ".join(sorted(local_ips)))
    print("BPF-фильтр", bpf_filter)
    print(f"Слушаем {duration} сек. В другой вкладке запускайте сетевые проверки.")
    with output_path.open("w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()
        def handle_packet(packet: Any) -> None:
            if not packet.haslayer(IP) or not packet.haslayer(TCP):
                return
            row = packet_to_row(packet, local_ips, ip_to_domain)
            writer.writerow(row)
            out_file.flush()
            print(
                f"{row['timestamp_utc']} {row['direction']} "
                f"{row['remote_ip']} {row['remote_port']} flags={row['flags']} "
                f"{row['domain_hint']} | {row['interpretation']}"
            )
        sniff(
            filter=bpf_filter,
            iface=interface,
            prn=handle_packet,
            store=False,
            timeout=duration,
        )
    print(f"События сохранены {output_path}")

def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--interface", default=None, help="Интерфейс, (пример)eth0.")
    parser.add_argument(
        "--targets", type=Path, default=root / "data" / "measurement_targ.txt"
    )
    parser.add_argument("--output", type=Path, default=root / DEFAULT_OUTPUT)
    parser.add_argument(
        "--ports",
        default="80,443",
        help="Список портов через запятую, например '80,443'.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    monitor_tcp_events(
        output_path=args.output,
        duration=args.duration,
        interface=args.interface,
        targets_path=args.targets,
        ports=args.ports,
    )
