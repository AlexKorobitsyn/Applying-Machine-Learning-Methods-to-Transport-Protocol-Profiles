from __future__ import annotations
import argparse
import csv
import datetime as dt
import shutil
import socket
import ssl
import subprocess
import time
from pathlib import Path

DEFAULT_TIMEOUT = 6.0
PUBLIC_RESOLVERS = ("1.1.1.1", "8.8.8.8")

def load_targets(path: Path) -> list[str]:
    targets = []
    for line in path.read_text(encoding="utf-8").splitlines():
        domain = line.strip()
        if domain and not domain.startswith("#"):
            targets.append(domain)
    if len(targets) > 30:
        raise ValueError("Для учебного эксперимента разрешено не более 30 доменов.")
    return targets

def get_network_context() -> dict[str, str]:
    resolvers = ""
    resolv_conf = Path("/etc/resolv.conf")
    if resolv_conf.exists():
        resolvers = ",".join(
            line.split(maxsplit=1)[1]
            for line in resolv_conf.read_text(encoding="utf-8").splitlines()
            if line.startswith("nameserver ") and len(line.split(maxsplit=1)) == 2
        )
    def_route = ""
    if shutil.which("ip"):
        route = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        def_route = route.stdout.strip()
    return {
        "measured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "system_resolvers": resolvers,
        "default_route": def_route,
    }

def resolve_system(domain: str) -> tuple[list[str], str]:
    try:
        answers = socket.getaddrinfo(domain, 443, type=socket.SOCK_STREAM)
        addresses = sorted({answer[4][0] for answer in answers if "." in answer[4][0]})
        return addresses, ""
    except OSError as error:
        return [], str(error)

def resolve_with_dig(domain: str, resolver: str) -> tuple[list[str], str]:
    if not shutil.which("dig"):
        return [], "dig не установлен"
    command = [
        "dig",
        f"@{resolver}",
        "+time=2",
        "+tries=1",
        "+short",
        domain,
        "A",
    ]
    try:
        res = subprocess.run(
            command, capture_output=True, text=True, timeout=4, check=False
        )
        addresses = sorted(
            line.strip()
            for line in res.stdout.splitlines()
            if line.strip() and line.strip()[0].isdigit()
        )
        return addresses, res.stderr.strip()
    except subprocess.TimeoutExpired:
        return [], "тайм-аут DNS-запроса"

def measure_tcp_tls(domain: str, timeout: float) -> dict[str, str | float | bool]:
    res: dict[str, str | float | bool] = {
        "tcp_ok": False,
        "tcp_seconds": "",
        "tls_ok": False,
        "tls_seconds": "",
        "tls_version": "",
        "peer_common_name": "",
        "connection_error": "",
    }
    st = time.monotonic()
    try:
        raw_socket = socket.create_connection((domain, 443), timeout=timeout)
        res["tcp_ok"] = True
        res["tcp_seconds"] = round(time.monotonic() - st, 4)
    except OSError as error:
        res["connection_error"] = str(error)
        return res
    tls_started = time.monotonic()
    try:
        context = ssl.create_default_context()
        with raw_socket:
            with context.wrap_socket(raw_socket, server_hostname=domain) as tls_socket:
                res["tls_ok"] = True
                res["tls_seconds"] = round(time.monotonic() - tls_started, 4)
                res["tls_version"] = tls_socket.version() or ""
                certificate = tls_socket.getpeercert()
                common_names = [
                    value
                    for group in certificate.get("subject", ())
                    for key, value in group
                    if key == "commonName"
                ]
                res["peer_common_name"] = ",".join(common_names)
    except (OSError, ssl.SSLError) as error:
        raw_socket.close()
        res["connection_error"] = str(error)
    return res

def measure_https_head(domain: str, timeout: float) -> tuple[str, str]:
    if not shutil.which("curl"):
        return "", "curl не установлен"
    command = [
        "curl",
        "-sS",
        "-I",
        "-o",
        "/dev/null",
        "--max-time",
        str(timeout),
        "-w",
        "%{http_code}",
        f"https://{domain}/",
    ]
    try:
        res = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout + 2, check=False
        )
        return res.stdout.strip(), res.stderr.strip()
    except subprocess.TimeoutExpired:
        return "", "тайм-аут HTTPS-запроса"

def interpret_result(row: dict[str, object]) -> str:
    obs: list[str] = []
    system = set(str(row["system_dns"]).split(",")) - {""}
    public = set(str(row["public_dns"]).split(",")) - {""}
    if system and public and system.isdisjoint(public):
        obs.append(
            "наборы ответов системного и публичных DNS не персекаются "
            "(возможен CDN или изменение ответа)"
        )
    if not system:
        return "Нет ответа системного DNS"
    if not row["tcp_ok"]:
        obs.append("TCP не установлен")
        return "; ".join(obs)
    if not row["tls_ok"]:
        obs.append("TCP работает, но TLS handshake не завершен")
        return "; ".join(obs)
    if row["https_code"] in ("", "000"):
        obs.append("TLS работает, но HTTPS не дал ответа")
        return "; ".join(obs)
    obs.append(f"HTTPS завершен с кодом {row['https_code']}")
    return "; ".join(obs)

def measure_domain(domain: str, timeout: float) -> dict[str, object]:
    system_addresses, system_error = resolve_system(domain)
    pub_addrs: set[str] = set()
    pub_errs: list[str] = []
    for resolver in PUBLIC_RESOLVERS:
        addresses, error = resolve_with_dig(domain, resolver)
        pub_addrs.update(addresses)
        if error:
            pub_errs.append(f"{resolver} {error}")
    row: dict[str, object] = {
        "domain": domain,
        "system_dns": ",".join(system_addresses),
        "public_dns": ",".join(sorted(pub_addrs)),
        "dns_error": "; ".join(filter(None, [system_error, *pub_errs])),
    }
    row.update(measure_tcp_tls(domain, timeout))
    https_code, https_error = measure_https_head(domain, timeout)
    row["https_code"] = https_code
    row["https_error"] = https_error
    row["interpretation"] = interpret_result(row)
    return row

def run_measurement(
    targets_path: Path,
    output_path: Path,
    timeout: float,
    repeats: int = 1,
    connection_label: str = "unknown",
) -> list[dict]:
    if not 1 <= repeats <= 10:
        raise ValueError("Кол-во повторов должно быть от 1 до 10.")
    targets = load_targets(targets_path)
    rows = []
    for attempt in range(1, repeats + 1):
        print(f"\nПовтор {attempt} из {repeats}")
        for domain in targets:
            print(f"Измеряем {domain} ...")
            row = {
                "connection_label": connection_label,
                "attempt": attempt,
                **get_network_context(),
                **measure_domain(domain, timeout),
            }
            rows.append(row)
            print(f"  {row['interpretation']}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nРез-ты сохранены {output_path}")
    return rows

def compare_measurements(
    first_csv: Path, second_csv: Path
) -> tuple["pd.DataFrame", list[str]]:
    import pandas as pd
    first = pd.read_csv(first_csv)
    second = pd.read_csv(second_csv)
    combined = pd.concat([first, second], ignore_index=True)
    if combined["connection_label"].nunique() < 2:
        raise ValueError("Для сравнения нужны разные connection_label.")
    for column in ["tcp_ok", "tls_ok"]:
        combined[column] = combined[column].astype(str).str.lower().eq("true")
    combined["https_ok"] = pd.to_numeric(
        combined["https_code"], errors="coerce"
    ).between(200, 399)
    def join_unique(values: object) -> str:
        return " | ".join(
            sorted(
                {
                    str(value)
                    for value in values
                    if pd.notna(value) and str(value).strip()
                }
            )
        )
    sumry = (
        combined.groupby(["connection_label", "domain"], as_index=False)
        .agg(
            attempts=("attempt", "count"),
            tcp_success=("tcp_ok", "mean"),
            tls_success=("tls_ok", "mean"),
            https_success=("https_ok", "mean"),
            median_tcp_seconds=("tcp_seconds", "median"),
            median_tls_seconds=("tls_seconds", "median"),
            system_dns=("system_dns", join_unique),
            public_dns=("public_dns", join_unique),
        )
        .sort_values(["domain", "connection_label"])
        .reset_index(drop=True)
    )
    labels = list(combined["connection_label"].drop_duplicates())
    first_label, second_label = labels[0], labels[1]
    msgs: list[str] = []
    for field, title in [
        ("system_resolvers", "системные DNS"),
        ("default_route", "маршрут по умолчанию"),
    ]:
        if field in combined.columns:
            first_values = set(
                combined.loc[combined["connection_label"] == first_label, field]
                .dropna()
                .astype(str)
            )
            second_values = set(
                combined.loc[combined["connection_label"] == second_label, field]
                .dropna()
                .astype(str)
            )
            if first_values and first_values == second_values:
                msgs.append(
                    f"Контекст значение «{title}» совпадает в обоих режимах; "
                    "проверь, что защищённый маршрут выключен"
                )
    for label in labels:
        control = sumry[
            (sumry["connection_label"] == label)
            & (sumry["domain"] == "example.com")
        ]
        if not control.empty and float(control.iloc[0]["https_success"]) < 0.67:
            msgs.append(
                f"{label} контрольный example.com нестабилен; выводы этого режима "
                "нельзя считать надежными"
            )
    for domain in sorted(combined["domain"].unique()):
        left = sumry[
            (sumry["connection_label"] == first_label) & (sumry["domain"] == domain)
        ].iloc[0]
        right = sumry[
            (sumry["connection_label"] == second_label)
            & (sumry["domain"] == domain)
        ].iloc[0]
        changes = []
        if left["system_dns"] != right["system_dns"]:
            changes.append("изменился системный DNS-ответ")
        for metric, title in [
            ("tcp_success", "TCP"),
            ("tls_success", "TLS"),
            ("https_success", "HTTPS"),
        ]:
            difference = float(right[metric]) - float(left[metric])
            if abs(difference) >= 0.34:
                direction = "выше" if difference > 0 else "ниже"
                changes.append(f"успешность {title} {direction} на {abs(difference):.0%}")
        if (
            float(left["https_success"]) <= 0.34
            and float(right["https_success"]) <= 0.34
            and abs(float(right["https_success"]) - float(left["https_success"])) < 0.34
        ):
            changes.append(
                "HTTPS одинаково нестабилен в обоих режимах; отличие нельзя "
                "связать только с отключением защищённого"
            )
        if changes:
            msgs.append(f"{domain} " + "; ".join(changes))
    return sumry, msgs

def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets", type=Path, default=root / "data" / "measurement_targ.txt"
    )
    parser.add_argument(
        "--output", type=Path, default=root / "outputs" / "network_measurement.csv"
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Кол-во повторов для отделения устойчивого эффекта от случайного тайм-аута.",
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Метка подключения, например protected или direct_route.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_args()
    run_measurement(
        arguments.targets,
        arguments.output,
        arguments.timeout,
        arguments.repeats,
        arguments.label,
    )
