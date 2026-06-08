from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_SEED = 42

TRANSPORT_FEATURES = [
    "duration",
    "packet_count",
    "avg_packet_size",
    "min_packet_size",
    "max_packet_size",
    "std_packet_size",
    "inter_arrival_time",
    "down_up_ratio",
    "burst_count",
    "total_bytes",
]

SERVICE_FEATURES = [
    "transport_protocol",
    "application_protocol",
    "dst_port",
    "sni_category",
    "asn_category",
    "cdn_category",
    "tls_sni_present",
    "tls_cert_category",
    "quic_initial_seen",
    "dns_category",
]

ALL_FEATURES = TRANSPORT_FEATURES + SERVICE_FEATURES

def _video_transport(rng: np.random.Generator, count: int) -> dict[str, np.ndarray]:
    duration = rng.lognormal(mean=3.55, sigma=0.45, size=count)
    pack_count = rng.poisson(lam=330, size=count) + 35
    avg_size = rng.normal(loc=1080, scale=130, size=count)
    total_bytes = pack_count * avg_size * rng.normal(1.0, 0.08, size=count)
    return {
        "duration": duration,
        "packet_count": pack_count,
        "avg_packet_size": avg_size,
        "min_packet_size": rng.normal(loc=64, scale=10, size=count),
        "max_packet_size": rng.normal(loc=1460, scale=35, size=count),
        "std_packet_size": rng.normal(loc=420, scale=60, size=count),
        "inter_arrival_time": duration / pack_count * rng.normal(1.0, 0.15, count),
        "down_up_ratio": rng.normal(loc=14, scale=4, size=count),
        "burst_count": rng.poisson(lam=28, size=count) + 3,
        "total_bytes": total_bytes,
    }

def _browsing_transport(rng: np.random.Generator, count: int) -> dict[str, np.ndarray]:
    duration = rng.lognormal(mean=1.3, sigma=0.6, size=count)
    pack_count = rng.poisson(lam=24, size=count) + 4
    avg_size = rng.normal(loc=480, scale=110, size=count)
    total_bytes = pack_count * avg_size * rng.normal(1.0, 0.12, size=count)
    return {
        "duration": duration,
        "packet_count": pack_count,
        "avg_packet_size": avg_size,
        "min_packet_size": rng.normal(loc=62, scale=12, size=count),
        "max_packet_size": rng.normal(loc=1220, scale=180, size=count),
        "std_packet_size": rng.normal(loc=300, scale=70, size=count),
        "inter_arrival_time": duration / pack_count * rng.normal(1.0, 0.2, count),
        "down_up_ratio": rng.normal(loc=2.2, scale=0.8, size=count),
        "burst_count": rng.poisson(lam=4, size=count) + 1,
        "total_bytes": total_bytes,
    }

def _make_service_frame(
    rng: np.random.Generator, service: str, count: int
) -> pd.DataFrame:
    if service == "Browsing":
        frame = pd.DataFrame(_browsing_transport(rng, count))
        frame["transport_protocol"] = "TCP"
        frame["application_protocol"] = rng.choice(["TLS", "HTTP2"], size=count, p=[0.9, 0.1])
        frame["dst_port"] = "443"
        frame["sni_category"] = rng.choice(["generic_web", "search", "news"], size=count)
        frame["asn_category"] = rng.choice(["mixed_cdn", "cloudflare", "yandex"], size=count)
        frame["cdn_category"] = rng.choice(["mixed", "cloudflare", "other"], size=count)
        frame["tls_sni_present"] = rng.choice([1, 0], size=count, p=[0.96, 0.04])
        frame["tls_cert_category"] = "generic_web"
        frame["quic_initial_seen"] = rng.choice([0, 1], size=count, p=[0.85, 0.15])
        frame["dns_category"] = "generic"
        frame["blocked"] = 0
    elif service == "ServiceA":
        frame = pd.DataFrame(_video_transport(rng, count))
        frame["transport_protocol"] = rng.choice(["TCP", "UDP"], size=count, p=[0.35, 0.65])
        frame["application_protocol"] = np.where(frame["transport_protocol"] == "UDP", "QUIC", "TLS")
        frame["dst_port"] = "443"
        frame["sni_category"] = rng.choice(
            ["service-a.example", "video-cdn-a.example", "static-a.example"], size=count, p=[0.25, 0.65, 0.10]
        )
        frame["asn_category"] = "global_asn"
        frame["cdn_category"] = "global_cdn"
        frame["tls_sni_present"] = rng.choice([1, 0], size=count, p=[0.93, 0.07])
        frame["tls_cert_category"] = rng.choice(["video-cdn-a.example", "global-cert.example"], size=count, p=[0.75, 0.25])
        frame["quic_initial_seen"] = np.where(frame["application_protocol"] == "QUIC", 1, 0)
        frame["dns_category"] = "service_a_global"
        frame["blocked"] = 1
    elif service == "ServiceB":
        frame = pd.DataFrame(_video_transport(rng, count))
        frame["transport_protocol"] = rng.choice(["TCP", "UDP"], size=count, p=[0.55, 0.45])
        frame["application_protocol"] = np.where(frame["transport_protocol"] == "UDP", "QUIC", "TLS")
        frame["dst_port"] = "443"
        frame["sni_category"] = rng.choice(["service-b.example", "service_b_cdn"], size=count, p=[0.70, 0.30])
        frame["asn_category"] = rng.choice(["russian_cdn", "vk_cdn"], size=count, p=[0.75, 0.25])
        frame["cdn_category"] = rng.choice(["russian_cdn", "vk_cdn"], size=count, p=[0.75, 0.25])
        frame["tls_sni_present"] = rng.choice([1, 0], size=count, p=[0.94, 0.06])
        frame["tls_cert_category"] = "service-b.example"
        frame["quic_initial_seen"] = np.where(frame["application_protocol"] == "QUIC", 1, 0)
        frame["dns_category"] = "service_b"
        frame["blocked"] = 0
    else:
        raise ValueError(f"Неизвестный сервис {service}")
    frame["service"] = service
    for column in TRANSPORT_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(lower=0)
    frame["packet_count"] = frame["packet_count"].round().clip(lower=1)
    return frame

def generate_realistic_synthetic_dataset(
    samples_per_service: int = 1500, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.concat(
        [
            _make_service_frame(rng, "Browsing", samples_per_service),
            _make_service_frame(rng, "ServiceA", samples_per_service),
            _make_service_frame(rng, "ServiceB", samples_per_service),
        ],
        ignore_index=True,
    )
    return data.sample(frac=1.0, random_state=seed).reset_index(drop=True)

def build_classifier(features: list[str], categorical_features: list[str]) -> Pipeline:
    num_features = [feature for feature in features if feature not in categorical_features]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", num_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=14,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

def evaluate_model(
    data: pd.DataFrame, features: list[str], categorical: list[str], title: str
) -> dict[str, Any]:
    x = data[features]
    y = data["blocked"]
    services = data["service"]
    x_train, x_test, y_train, y_test, _, services_test = train_test_split(
        x, y, services, test_size=0.25, random_state=RANDOM_SEED, stratify=data["service"]
    )
    model = build_classifier(features, categorical)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = accuracy_score(y_test, preds)
    matrix = confusion_matrix(y_test, preds, labels=[0, 1])
    service_view = pd.DataFrame(
        {
            "service": services_test.to_numpy(),
            "true_blocked": y_test.to_numpy(),
            "predicted_blocked": preds,
        }
    )
    by_service = service_view.groupby("service").agg(
        samples=("service", "count"),
        predicted_block_rate=("predicted_blocked", "mean"),
        true_block_rate=("true_blocked", "mean"),
    )
    return {
        "title": title,
        "model": model,
        "accuracy": acc,
        "confusion_matrix": matrix,
        "classification_report": classification_report(y_test, preds, output_dict=True),
        "by_service": by_service,
    }

def plot_matrix(matrix: np.ndarray, title: str, output_path: Path) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["allowed", "blocked"],
        yticklabels=["allowed", "blocked"],
    )
    plt.title(title)
    plt.xlabel("Прогноз")
    plt.ylabel("Истинная метка")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()

def run_realistic_dpi_experiment(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parents[1]
    outputs = root / "outputs"
    data = generate_realistic_synthetic_dataset()
    data_path = root / "data" / "realistic_service_flows.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(data_path, index=False)
    trans_res = evaluate_model(
        data=data,
        features=TRANSPORT_FEATURES,
        categorical=[],
        title="Только транспортная статистика",
    )
    svc_res = evaluate_model(
        data=data,
        features=ALL_FEATURES,
        categorical=SERVICE_FEATURES,
        title="Транспорт + DNS/SNI/TLS/QUIC/CDN",
    )
    plot_matrix(
        trans_res["confusion_matrix"],
        "DPI только по транспортным признакам",
        outputs / "realistic_transport_only_matrix.png",
    )
    plot_matrix(
        svc_res["confusion_matrix"],
        "DPI с сервисными признаками",
        outputs / "realistic_service_aware_matrix.png",
    )
    sumry = pd.concat(
        [
            trans_res["by_service"].assign(model="transport_only"),
            svc_res["by_service"].assign(model="service_aware"),
        ]
    ).reset_index()
    sumry.to_csv(outputs / "realistic_dpi_summary.csv", index=False)
    joblib.dump(svc_res["model"], root / "realistic_dpi_model.pkl")
    print("\nТранспортная модель")
    print(f"Accuracy {trans_res['accuracy']:.3f}")
    print(trans_res["by_service"])
    print("\nСервисно-aware модель")
    print(f"Accuracy {svc_res['accuracy']:.3f}")
    print(svc_res["by_service"])
    print(
        "\nВывод ServiceA и ServiceB транспортно похожи. Для различения конкретного "
        "сервиса нужны DNS/SNI/TLS/QUIC/CDN-признаки, а не только объем и размер пакетов."
    )
    return {
        "data": data,
        "transport_result": trans_res,
        "service_result": svc_res,
        "summary": sumry,
    }

def _sample_like_column(
    rng: np.random.Generator, source: pd.DataFrame, column: str, count: int
) -> np.ndarray:
    dist = source[column].value_counts(normalize=True)
    return rng.choice(dist.index.to_numpy(), size=count, p=dist.to_numpy())

def generate_allowed_video_profiles_gmm(
    data: pd.DataFrame,
    count: int = 1000,
    allowed_service: str = "ServiceB",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    allowed = data[data["service"] == allowed_service].copy()
    if allowed.empty:
        raise ValueError(f"В данных нет разрешенного сервиса {allowed_service}")
    comps = min(5, max(1, len(allowed) // 200))
    gmm = GaussianMixture(
        n_components=comps,
        covariance_type="full",
        random_state=seed,
        reg_covar=1e-4,
    )
    gmm.fit(allowed[TRANSPORT_FEATURES])
    numeric, _ = gmm.sample(count)
    profiles = pd.DataFrame(numeric, columns=TRANSPORT_FEATURES)
    for column in TRANSPORT_FEATURES:
        profiles[column] = pd.to_numeric(profiles[column], errors="coerce").clip(lower=0)
    profiles["packet_count"] = profiles["packet_count"].round().clip(lower=1)
    profiles["burst_count"] = profiles["burst_count"].round().clip(lower=0)
    for column in SERVICE_FEATURES:
        profiles[column] = _sample_like_column(rng, allowed, column, count)
    profiles["service"] = "GeneratedAllowedVideo"
    profiles["blocked"] = 0
    return profiles[ALL_FEATURES + ["service", "blocked"]]

def generate_counterfactual_video_profiles(
    data: pd.DataFrame, count: int = 1000, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    service_a_like = _make_service_frame(rng, "ServiceA", count)[ALL_FEATURES + ["service", "blocked"]]
    allowed_identity = data[data["service"] == "ServiceB"].copy()
    counterfactual = service_a_like.copy()
    for column in SERVICE_FEATURES:
        counterfactual[column] = _sample_like_column(rng, allowed_identity, column, count)
    counterfactual["service"] = "CounterfactualVideoAllowedIdentity"
    counterfactual["blocked"] = 0
    return service_a_like, counterfactual

def score_gen_prof(
    model: Pipeline, profiles: pd.DataFrame, profile_name: str
) -> dict[str, float | int | str]:
    preds = model.predict(profiles[ALL_FEATURES])
    probs = model.predict_proba(profiles[ALL_FEATURES])[:, 1]
    return {
        "profile_name": profile_name,
        "samples": len(profiles),
        "allowed_rate": float(np.mean(preds == 0)),
        "blocked_rate": float(np.mean(preds == 1)),
        "mean_block_probability": float(np.mean(probs)),
    }

def run_generation_stress_test(
    project_dir: Path | None = None, count: int = 1000
) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parents[1]
    outputs = root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    data_path = root / "data" / "realistic_service_flows.csv"
    if data_path.exists():
        data = pd.read_csv(data_path)
    else:
        data = generate_realistic_synthetic_dataset()
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(data_path, index=False)
    svc_res = evaluate_model(
        data=data,
        features=ALL_FEATURES,
        categorical=SERVICE_FEATURES,
        title="Транспорт + DNS/SNI/TLS/QUIC/CDN",
    )
    model = svc_res["model"]
    service_a_like, counterfactual = generate_counterfactual_video_profiles(
        data, count=count, seed=RANDOM_SEED + 10
    )
    allowed_gmm = generate_allowed_video_profiles_gmm(
        data, count=count, allowed_service="ServiceB", seed=RANDOM_SEED + 20
    )
    service_a_like.to_csv(outputs / "generated_service_a_like_profiles.csv", index=False)
    counterfactual.to_csv(outputs / "generated_counterfactual_allowed_identity.csv", index=False)
    allowed_gmm.to_csv(outputs / "generated_allowed_video_gmm.csv", index=False)
    sumry = pd.DataFrame(
        [
            score_gen_prof(model, service_a_like, "service_a_like_baseline"),
            score_gen_prof(model, counterfactual, "counterfactual_allowed_identity"),
            score_gen_prof(model, allowed_gmm, "gmm_allowed_video_profiles"),
        ]
    )
    sumry.to_csv(outputs / "realistic_generation_stress_test.csv", index=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=sumry, x="profile_name", y="allowed_rate", color="#4c72b0")
    plt.title("Доля профилей, признанных разрешенными service-aware DPI")
    plt.xlabel("Тип синтетического профиля")
    plt.ylabel("Allowed rate")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outputs / "realistic_generation_stress_test.png", dpi=160)
    plt.close()
    print("\nStress-test генерации против service-aware DPI")
    print(sumry)
    print(
        "\nИнтерпретация baseline ServiceA-like профили должны блокироваться. "
        "GMM-профили разрешенного видео и counterfactual-профили показывают, "
        "какие группы синтетических признаков модель считает разрешенными. "
        "Это не является способом изменения реального сетевого трафика."
    )
    return {
        "model": model,
        "data": data,
        "service_a_like": service_a_like,
        "counterfactual": counterfactual,
        "allowed_gmm": allowed_gmm,
        "summary": sumry,
    }

if __name__ == "__main__":
    run_realistic_dpi_experiment()
