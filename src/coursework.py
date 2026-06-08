from __future__ import annotations
import argparse
import os
import random
from pathlib import Path
from typing import Any
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
LEGITIMATE_LABEL = "Browsing"
BLOCKED_LABEL = "ServiceA"
FEATURE_COLUMNS = [
    "duration",
    "packet_count",
    "avg_packet_size",
    "min_packet_size",
    "max_packet_size",
    "std_packet_size",
    "inter_arrival_time",
    "syn_ratio",
    "ack_ratio",
    "fin_ratio",
    "total_bytes",
]
LABEL_COLUMN = "label"
FEATURE_TITLES_RU = {
    "duration": "Длительность, с",
    "packet_count": "Число пакетов",
    "avg_packet_size": "Средний размер пакета, байт",
    "min_packet_size": "Мин размер пакета, байт",
    "max_packet_size": "Макс размер пакета, байт",
    "std_packet_size": "Стандартное отклонение размера, байт",
    "inter_arrival_time": "Межпакетный интервал, с",
    "syn_ratio": "Доля SYN",
    "ack_ratio": "Доля ACK",
    "fin_ratio": "Доля FIN",
    "total_bytes": "Объем в целм, байт",
}
def set_rand_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
def _make_class_sampl(
    rng: np.random.Generator, label: str, count: int
) -> pd.DataFrame:
    if label == LEGITIMATE_LABEL:
        duration = rng.lognormal(mean=1.25, sigma=0.55, size=count)
        pack_count = rng.poisson(lam=22, size=count) + 4
        avg_size = rng.normal(loc=470, scale=100, size=count)
        min_size = rng.normal(loc=62, scale=12, size=count)
        max_size = rng.normal(loc=1220, scale=150, size=count)
        std_size = rng.normal(loc=300, scale=65, size=count)
        ack_ratio = rng.normal(loc=0.58, scale=0.08, size=count)
    else:
        duration = rng.lognormal(mean=3.7, sigma=0.45, size=count)
        pack_count = rng.poisson(lam=360, size=count) + 40
        avg_size = rng.normal(loc=1080, scale=120, size=count)
        min_size = rng.normal(loc=66, scale=10, size=count)
        max_size = rng.normal(loc=1480, scale=25, size=count)
        std_size = rng.normal(loc=420, scale=60, size=count)
        ack_ratio = rng.normal(loc=0.82, scale=0.05, size=count)
    inter_arrival = duration / pack_count * rng.normal(1.0, 0.12, count)
    syn_ratio = 1.0 / pack_count * rng.normal(1.05, 0.15, count)
    fin_ratio = 1.0 / pack_count * rng.normal(0.95, 0.15, count)
    total_byte = pack_count * avg_size * rng.normal(1.0, 0.08, count)
    frame = pd.DataFrame(
        {
            "duration": duration,
            "packet_count": pack_count,
            "avg_packet_size": avg_size,
            "min_packet_size": min_size,
            "max_packet_size": max_size,
            "std_packet_size": std_size,
            "inter_arrival_time": inter_arrival,
            "syn_ratio": syn_ratio,
            "ack_ratio": ack_ratio,
            "fin_ratio": fin_ratio,
            "total_bytes": total_byte,
            LABEL_COLUMN: label,
        }
    )
    return make_prof_phys(frame)

def gen_synth_data(
    samples_per_class: int = 2000, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    browsing = _make_class_sampl(rng, LEGITIMATE_LABEL, samples_per_class)
    service_a = _make_class_sampl(rng, BLOCKED_LABEL, samples_per_class)
    return (
        pd.concat([browsing, service_a], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

def val_dataset(data: pd.DataFrame) -> pd.DataFrame:
    required = FEATURE_COLUMNS + [LABEL_COLUMN]
    miss = [column for column in required if column not in data.columns]
    if miss:
        raise ValueError(f"В CSV отсутствуют обязательные колонки {miss}")
    clean = data[required].copy()
    for col in FEATURE_COLUMNS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean[LABEL_COLUMN] = clean[LABEL_COLUMN].astype(str).str.strip()
    clean = clean.dropna().reset_index(drop=True)
    labels = set(clean[LABEL_COLUMN].unique())
    expected = {LEGITIMATE_LABEL, BLOCKED_LABEL}
    if not expected.issubset(labels):
        raise ValueError(
            f"Ошибка. Нужны {sorted(expected)}, но после очистки найдены {sorted(labels)}"
        )
    if len(clean) < 100:
        raise ValueError("Для демонстрации нужно больше 100 корректных строк.")
    return clean

def load_create_data(data_dir: Path) -> tuple[pd.DataFrame, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(data_dir.glob("*.csv"))
    errors: list[str] = []
    for csv_path in csv_files:
        try:
            data = val_dataset(pd.read_csv(csv_path))
            print(f"Загружен набор данных {csv_path} ({len(data)} строк)")
            return data, csv_path
        except (ValueError, pd.errors.ParserError) as error:
            errors.append(f"{csv_path.name} {error}")
    if errors:
        print("Подходящие CSV не найдены. Причины")
        for error in errors:
            print(f"  - {error}")
    data = gen_synth_data()
    out_path = data_dir / "synthetic_network_flows.csv"
    data.to_csv(out_path, index=False)
    print(f"Создан синтетический набор {out_path} ({len(data)} строк)")
    return data, out_path

def train_dpi_classifier(
    data: pd.DataFrame, model_path: Path
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    x = data[FEATURE_COLUMNS]
    y = data[LABEL_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = accuracy_score(y_test, preds)
    labels = [LEGITIMATE_LABEL, BLOCKED_LABEL]
    matrix = confusion_matrix(y_test, preds, labels=labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS}, model_path)
    print(f"\nAccuracy классификатора {acc:.3f}")
    print("Confusion matrix строки - истинный класс, столбцы - прогноз")
    print(pd.DataFrame(matrix, index=labels, columns=labels))
    print(f"Модель сохранена {model_path}")
    return model, {"accuracy": acc, "confusion_matrix": matrix}

def plot_confusion_matrix(matrix: np.ndarray, output_path: Path | None = None) -> None:
    labels = [LEGITIMATE_LABEL, BLOCKED_LABEL]
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Матрица ошибок упрощенного DPI")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истиный клас")
    plt.tight_layout()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=160)
    plt.close()

def prep_legit_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    legit = data.loc[data[LABEL_COLUMN] == LEGITIMATE_LABEL, FEATURE_COLUMNS].copy()
    scaler = StandardScaler()
    legit_scaled = scaler.fit_transform(legit).astype("float32")
    print(f"Для обучения VAE выбрано {len(legit)} легитимных.")
    return legit, scaler, legit_scaled

def make_vae(
    input_dim: int, latent_dim: int = 4, learning_rate: float = 0.001
) -> tuple[Any, Any, Any]:
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow не установлен."
        ) from error
    class Sampling(layers.Layer):
        def call(self, inputs: tuple[Any, Any]) -> Any:
            z_mean, z_log_var = inputs
            epsilon = tf.random.normal(shape=tf.shape(z_mean))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    encoder_input = keras.Input(shape=(input_dim,), name="encoder_input")
    hidden = layers.Dense(64, activation="relu", name="encoder_hidden")(encoder_input)
    z_mean = layers.Dense(latent_dim, name="z_mean")(hidden)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(hidden)
    z = Sampling(name="sampling")((z_mean, z_log_var))
    encoder = keras.Model(encoder_input, [z_mean, z_log_var, z], name="encoder")
    latent_input = keras.Input(shape=(latent_dim,), name="latent_input")
    decoded = layers.Dense(64, activation="relu", name="decoder_hidden")(latent_input)
    decoder_output = layers.Dense(input_dim, name="decoder_output")(decoded)
    decoder = keras.Model(latent_input, decoder_output, name="decoder")
    class VAE(keras.Model):
        def __init__(self, encoder_model: Any, decoder_model: Any) -> None:
            super().__init__()
            self.encoder = encoder_model
            self.decoder = decoder_model
            self.total_loss_tracker = keras.metrics.Mean(name="loss")
            self.reconstruction_loss_tracker = keras.metrics.Mean(name="mse")
            self.kl_loss_tracker = keras.metrics.Mean(name="kl")
        @property
        def metrics(self) -> list[Any]:
            return [
                self.total_loss_tracker,
                self.reconstruction_loss_tracker,
                self.kl_loss_tracker,
            ]
        def train_step(self, data: Any) -> dict[str, Any]:
            x = data[0] if isinstance(data, tuple) else data
            with tf.GradientTape() as tape:
                cur_mean, cur_log_var, cur_z = self.encoder(
                    x, training=True
                )
                reconst = self.decoder(cur_z, training=True)
                reconst_loss = tf.reduce_mean(
                    tf.reduce_sum(tf.square(x - reconst), axis=1)
                )
                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(
                        1 + cur_log_var
                        - tf.square(cur_mean)
                        - tf.exp(cur_log_var),
                        axis=1,
                    )
                )
                total_loss = reconst_loss + kl_loss
            grads = tape.gradient(total_loss, self.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
            self.total_loss_tracker.update_state(total_loss)
            self.reconstruction_loss_tracker.update_state(reconst_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            return {metric.name: metric.result() for metric in self.metrics}
        def call(self, inputs: Any) -> Any:
            _, _, current_z = self.encoder(inputs)
            return self.decoder(current_z)
    vae = VAE(encoder, decoder)
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate))
    return vae, encoder, decoder

def train_vae(
    legit_scaled: np.ndarray, epochs: int = 35, batch_size: int = 64
) -> tuple[Any, Any, Any, Any]:
    import tensorflow as tf
    tf.random.set_seed(RANDOM_SEED)
    vae, encoder, decoder = make_vae(input_dim=legit_scaled.shape[1])
    history = vae.fit(
        legit_scaled,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
    )
    return vae, encoder, decoder, history

def make_prof_phys(profiles: pd.DataFrame) -> pd.DataFrame:
    res = profiles.copy()
    positive_columns = [
        "duration",
        "packet_count",
        "avg_packet_size",
        "min_packet_size",
        "max_packet_size",
        "std_packet_size",
        "inter_arrival_time",
        "total_bytes",
    ]
    for column in positive_columns:
        if column in res:
            res[column] = res[column].clip(lower=0)
    for column in ["syn_ratio", "ack_ratio", "fin_ratio"]:
        if column in res:
            res[column] = res[column].clip(lower=0, upper=1)
    if "packet_count" in res:
        res["packet_count"] = res["packet_count"].clip(lower=1).round()
    return res

def gen_profiles(
    decoder: Any,
    scaler: StandardScaler,
    number: int = 1000,
    latent_dim: int = 4,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent_pts = rng.normal(size=(number, latent_dim)).astype("float32")
    gen_scaled = decoder.predict(latent_pts, verbose=0)
    gen = scaler.inverse_transform(gen_scaled)
    return make_prof_phys(pd.DataFrame(gen, columns=FEATURE_COLUMNS))

def calculate_masking_success(
    model: RandomForestClassifier, profiles: pd.DataFrame
) -> tuple[float, np.ndarray]:
    preds = model.predict(profiles[FEATURE_COLUMNS])
    suc_rate = float(np.mean(preds == LEGITIMATE_LABEL))
    return suc_rate, preds

def plot_pca_groups(
    real_data: pd.DataFrame, generated: pd.DataFrame, output_path: Path
) -> None:
    browsing = real_data[real_data[LABEL_COLUMN] == LEGITIMATE_LABEL].sample(
        n=min(1000, sum(real_data[LABEL_COLUMN] == LEGITIMATE_LABEL)),
        random_state=RANDOM_SEED,
    )
    service_a = real_data[real_data[LABEL_COLUMN] == BLOCKED_LABEL].sample(
        n=min(1000, sum(real_data[LABEL_COLUMN] == BLOCKED_LABEL)),
        random_state=RANDOM_SEED,
    )
    combined = pd.concat(
        [
            browsing[FEATURE_COLUMNS],
            service_a[FEATURE_COLUMNS],
            generated[FEATURE_COLUMNS],
        ],
        ignore_index=True,
    )
    group_names = (
        ["Реальный Browsing"] * len(browsing)
        + ["Реальный ServiceA"] * len(service_a)
        + ["Сгенерированные"] * len(generated)
    )
    combined_scaled = StandardScaler().fit_transform(combined)
    coords = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(
        combined_scaled
    )
    plot_data = pd.DataFrame(
        {"PCA 1": coords[:, 0], "PCA 2": coords[:, 1], "Группа": group_names}
    )
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=plot_data,
        x="PCA 1",
        y="PCA 2",
        hue="Группа",
        alpha=0.55,
        s=25,
    )
    plt.title("PCA реальные и сгенерированные транспортные профили")
    plt.xlabel("Первая")
    plt.ylabel("Вторая")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()

def plot_train_hist(history: Any, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    for metric, title in [("loss", "Общая ошибка"), ("mse", "MSE"), ("kl", "KL")]:
        if metric in history.history:
            plt.plot(history.history[metric], label=title)
    plt.title("Обучение автоэнкодера")
    plt.xlabel("Эпоха")
    plt.ylabel("Значение функции потерь")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()

def pred_w_vol(
    model: RandomForestClassifier, profiles: pd.DataFrame, threshold: float = 30000
) -> np.ndarray:
    preds = model.predict(profiles[FEATURE_COLUMNS])
    preds = preds.astype(object)
    preds[profiles["total_bytes"].to_numpy() > threshold] = BLOCKED_LABEL
    return preds

def run_thresh_exp(
    model: RandomForestClassifier,
    decoder: Any,
    scaler: StandardScaler,
    threshold: float = 30000,
) -> dict[str, float | int]:
    new_profiles = gen_profiles(decoder, scaler, number=1000, seed=RANDOM_SEED + 1)
    filtered = new_profiles[new_profiles["total_bytes"] <= threshold].copy()
    if filtered.empty:
        raise RuntimeError("После фильтрации не осталось профилей. Думаю это порог.")
    preds = pred_w_vol(model, filtered, threshold=threshold)
    suc_rate = float(np.mean(preds == LEGITIMATE_LABEL))
    kept_rate = len(filtered) / len(new_profiles)
    print(f"\nПороговый эксперимент total_bytes <= {threshold:.0f}")
    print(f"После фильтра осталось {len(filtered)} из {len(new_profiles)} профилей")
    print(f"Доля прошедших Random Forest и порог {suc_rate:.2%}")
    return {
        "generated": len(new_profiles),
        "kept": len(filtered),
        "kept_rate": kept_rate,
        "success_rate": suc_rate,
    }

def run_full_experiment(
    project_dir: Path | None = None, epochs: int = 35, skip_vae: bool = False
) -> dict[str, Any]:
    set_rand_seed()
    root = project_dir or Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    outs_dir = root / "outputs"
    outs_dir.mkdir(parents=True, exist_ok=True)
    data, data_path = load_create_data(data_dir)
    print("\nКол-во потоков каждого класса")
    print(data[LABEL_COLUMN].value_counts().to_string())
    model, clf_mtr = train_dpi_classifier(data, root / "dpi_model.pkl")
    plot_confusion_matrix(
        clf_mtr["confusion_matrix"], outs_dir / "confusion_matrix.png"
    )
    res: dict[str, Any] = {
        "data_path": data_path,
        "classifier_accuracy": clf_mtr["accuracy"],
    }
    if skip_vae:
        print("\nVAE пропущен по парам --skip-vae.")
        return res
    _, scaler, legit_scaled = prep_legit_data(data)
    _, _, decoder, history = train_vae(legit_scaled, epochs=epochs)
    plot_train_hist(history, outs_dir / "training_history.png")
    gen = gen_profiles(decoder, scaler, number=1000)
    gen.to_csv(outs_dir / "generated_profiles.csv", index=False)
    masking_suc, _ = calculate_masking_success(model, gen)
    print(f"\nДоля профилей, признанных Browsing {masking_suc:.2%}")
    plot_pca_groups(data, gen, outs_dir / "pca_profiles.png")
    thresh_res = run_thresh_exp(model, decoder, scaler)
    res.update(
        {
            "masking_success": masking_suc,
            "threshold_success": thresh_res["success_rate"],
        }
    )
    print(f"\nДоля профилей, классифицированных как Browsing {masking_suc:.1%}")
    return res

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs", type=int, default=35, help="Кол-во эпох обучения VAE."
    )
    parser.add_argument(
        "--skip-vae",
        action="store_true",
        help="Чекнуть данные и RandForest без TensorFlow.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_args()
    run_full_experiment(epochs=arguments.epochs, skip_vae=arguments.skip_vae)
