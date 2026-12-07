"""
Tableau de bord MLOps avec Streamlit.

Objectif : Visualiser l'évolution des métriques
d'un modèle ML et détecter la dérive.
"""
import os
import smtplib
import ssl
import mlflow
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from email.message import EmailMessage
from datetime import timedelta

# Configuration de la page
st.set_page_config(
    page_title="Monitoring ML - Tableau de bord",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titre principal
st.title("Tableau de bord MLOps : Suivi des performances du modèle")

st.markdown(
    "Ce tableau de bord affiche l'évolution des métriques "
    "d'un modèle de classification sur le dataset Breast Cancer. "
    "Les données sont simulées avec une dérive artificielle "
    "pour représenter une dégradation des performances."
)

# Sidebar : paramètres
st.sidebar.header("Paramètres")

auto_refresh = st.sidebar.checkbox(
    "Actualisation automatique (toutes les 10s)",
    value=False
)

if auto_refresh:
    st.sidebar.info(
        "Le dashboard se recharge toutes les 10 secondes."
    )

# Fenêtre de détection configurable
window = st.sidebar.slider(
    "Fenêtre de détection (nb de mesures)",
    min_value=2,
    max_value=10,
    value=5
)

@st.cache_data(ttl=10)
@st.cache_data(ttl=10)
def load_metrics():

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    # Mode Cloud : lecture du CSV
    if not tracking_uri:

        df = pd.read_csv("data/metrics_history.csv")

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        return df.sort_values("timestamp").reset_index(drop=True)

    # Mode local : lecture depuis MLflow
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(
        "ML-Monitoring"
    )

    if experiment is None:
        return pd.DataFrame()

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="status = 'FINISHED'",
        max_results=1000
    )

    if runs.empty:
        return pd.DataFrame()

    df = pd.DataFrame()

    df["timestamp"] = pd.to_datetime(
        runs["tags.timestamp"]
    )

    columns = [
        "accuracy", "precision", "recall", "f1_score",
        "num_predictions", "num_labels_received",
        "tp", "tn", "fp", "fn"
    ]

    for col in columns:

        if f"metrics.{col}" in runs.columns:
            df[col] = runs[f"metrics.{col}"]

    return df.sort_values("timestamp").reset_index(drop=True)
def send_alert(drop):

    message = EmailMessage()

    message["Subject"] = "ALERTE MLOps - Dérive critique"
    message["From"] = os.getenv("SMTP_EMAIL")
    message["To"] = os.getenv("ALERT_EMAIL")

    message.set_content(
        "Une dérive critique du modèle a été détectée.\n\n"
        f"Baisse de l'accuracy : {drop * 100:.2f} "
        "points de pourcentage.\n\n"
        "Veuillez vérifier les performances du modèle."
    )

    with smtplib.SMTP(
        os.getenv("SMTP_HOST"),
        int(os.getenv("SMTP_PORT", "587")),
        timeout=15
    ) as server:

        server.starttls(context=ssl.create_default_context())

        server.login(
            os.getenv("SMTP_EMAIL"),
            os.getenv("SMTP_PASSWORD")
        )

        server.send_message(message)
email_alerts = st.sidebar.checkbox(
    "Activer les alertes par email",
    value=False
)
# Actualisation automatique du dashboard
@st.fragment(run_every=10 if auto_refresh else None)
def dashboard():

    df = load_metrics()

    if df.empty:
        st.error(
            "Fichier data/metrics_history.csv "
            "introuvable ou sans données."
        )
        return

    st.write(f"Nombre de mesures chargées : {len(df)}")

    # ==========================================
    # 1. Affichage des dernières métriques (KPI)
    # ==========================================

    st.subheader("Dernières métriques enregistrées")

    last_row = df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Exactitude (Accuracy)",
        f"{last_row['accuracy']:.3f}"
    )

    col2.metric(
        "Précision",
        f"{last_row['precision']:.3f}"
    )

    col3.metric(
        "Rappel (Recall)",
        f"{last_row['recall']:.3f}"
    )

    col4.metric(
        "F1-score",
        f"{last_row['f1_score']:.3f}"
    )

    # ==========================================
    # 2. Filtrage temporel
    # ==========================================

    min_date = df["timestamp"].min().to_pydatetime()
    max_date = df["timestamp"].max().to_pydatetime()

    st.subheader("Filtrage temporel")

    if min_date < max_date:

        date_range = st.slider(
            "Période d'affichage",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
            step=timedelta(minutes=5),
            format="YYYY-MM-DD HH:mm"
        )

        mask = (
            (df["timestamp"] >= date_range[0]) &
            (df["timestamp"] <= date_range[1])
        )

        filtered_df = df[mask]

    else:
        filtered_df = df

    # ==========================================
    # 3. Graphique d'évolution
    # ==========================================

    st.subheader("Évolution des métriques dans le temps")

    if filtered_df.empty:
        st.warning("Aucune donnée dans la plage sélectionnée.")

    else:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=filtered_df["timestamp"],
            y=filtered_df["accuracy"],
            mode="lines+markers",
            name="Accuracy",
            line=dict(color="blue", width=2),
            marker=dict(size=6)
        ))

        fig.add_trace(go.Scatter(
            x=filtered_df["timestamp"],
            y=filtered_df["precision"],
            mode="lines+markers",
            name="Precision",
            line=dict(color="green", width=2),
            marker=dict(size=6)
        ))

        fig.add_trace(go.Scatter(
            x=filtered_df["timestamp"],
            y=filtered_df["recall"],
            mode="lines+markers",
            name="Recall",
            line=dict(color="orange", width=2),
            marker=dict(size=6)
        ))

        fig.add_trace(go.Scatter(
            x=filtered_df["timestamp"],
            y=filtered_df["f1_score"],
            mode="lines+markers",
            name="F1-score",
            line=dict(color="red", width=2),
            marker=dict(size=6)
        ))

        fig.update_layout(
            title="Performance du modèle au fil des batches",
            xaxis_title="Date et heure",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1], tickformat=".2f"),
            hovermode="x unified",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # 4. Détection automatique de dérive
    # ==========================================
    st.subheader("Alerte de dérive")

    if len(df) >= window:

        recent_mean = df["accuracy"].iloc[-window:].mean()
        initial_mean = df["accuracy"].iloc[:window].mean()

        drop = initial_mean - recent_mean

        if drop <= 0.1:
            st.session_state["alert_sent"] = False

        if drop > 0.1:

            st.error(
                f"🚨 Dérive critique détectée ! "
                f"Baisse de {drop * 100:.2f} points."
            )

            if email_alerts:

                if not st.session_state.get("alert_sent", False):

                    try:
                        send_alert(drop)

                        st.session_state["alert_sent"] = True

                        st.success("Email d'alerte envoyé avec succès.")

                    except Exception as e:
                        st.warning(f"Erreur SMTP : {e}")

                else:
                    st.info("Email d'alerte déjà envoyé.")

        elif drop > 0.05:

            st.warning(
                f"Attention : baisse de {drop * 100:.2f} points."
            )

        else:
            st.success("Pas de dérive significative.")

    else:
        st.info("Pas assez de données pour détecter une dérive.")
    # ==========================================
    # 5. Tableau des données historiques
    # ==========================================

    with st.expander("Voir les données historiques détaillées"):

        st.dataframe(
            df.style.format({
                "accuracy": "{:.3f}",
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1_score": "{:.3f}"
            }),
            use_container_width=True
        )

        # Téléchargement du CSV
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Télécharger le CSV",
            data=csv,
            file_name="metrics_history.csv",
            mime="text/csv"
        )

    # Pied de page
    st.markdown("---")

    st.caption(
        "Tableau de bord réalisé avec Streamlit et Plotly. "
        "Données simulées avec dérive artificielle."
    )
        # ==========================================
    # 6. Matrice de confusion glissante
    # ==========================================

    st.subheader("Évolution de la matrice de confusion")

    confusion_columns = ["tp", "tn", "fp", "fn"]

    if all(col in df.columns for col in confusion_columns):

        rolling_df = df.copy()

        for col in confusion_columns:
            rolling_df[col] = (
                df[col]
                .rolling(window=window, min_periods=1)
                .sum()
            )

        fig_confusion = go.Figure()

        for col, name, color in [
            ("tp", "Vrais positifs", "green"),
            ("tn", "Vrais négatifs", "blue"),
            ("fp", "Faux positifs", "orange"),
            ("fn", "Faux négatifs", "red")
        ]:
            fig_confusion.add_trace(go.Scatter(
                x=rolling_df["timestamp"],
                y=rolling_df[col],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2)
            ))

        fig_confusion.update_layout(
            title="Évolution glissante de la matrice de confusion",
            xaxis_title="Temps",
            yaxis_title="Nombre de prédictions",
            hovermode="x unified",
            template="plotly_white"
        )

        st.plotly_chart(
            fig_confusion,
            use_container_width=True
        )

        # Dernière matrice de confusion glissante
        last = rolling_df.iloc[-1]

        matrix = [
            [last["tn"], last["fp"]],
            [last["fn"], last["tp"]]
        ]

        fig_matrix = go.Figure(go.Heatmap(
            z=matrix,
            x=["Prédit négatif", "Prédit positif"],
            y=["Réel négatif", "Réel positif"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues"
        ))

        fig_matrix.update_layout(
            title="Dernière matrice de confusion glissante",
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(
            fig_matrix,
            use_container_width=True
        )

    else:
        st.warning("Les données de confusion sont absentes.")

# Exécution du dashboard
dashboard()