import os
import time
import random
import mlflow

from datetime import datetime
from mlflow.tracking import MlflowClient

# Configuration MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

experiment = mlflow.set_experiment("ML-Monitoring")

client = MlflowClient()

# Récupération des dernières métriques
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="status = 'FINISHED'",
    order_by=["attributes.start_time DESC"],
    max_results=1
)

if runs:
    tp = int(runs[0].data.metrics.get("tp", 48))
    tn = int(runs[0].data.metrics.get("tn", 49))
else:
    tp = 48
    tn = 49

print("Monitoring en temps réel démarré...", flush=True)

batch = 1

try:

    while True:

        # Simulation d'une dégradation progressive
        tp = max(20, tp - random.randint(0, 1))
        tn = max(20, tn - random.randint(0, 1))

        fp = 50 - tn
        fn = 50 - tp

        # Calcul des métriques
        accuracy = (tp + tn) / (tp + tn + fp + fn)

        precision = tp / (tp + fp)

        recall = tp / (tp + fn)

        f1_score = (
            2 * precision * recall / (precision + recall)
        )

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        # Envoi à MLflow
        with mlflow.start_run(
            run_name=f"realtime_{timestamp}"
        ):

            mlflow.set_tag("timestamp", timestamp)

            mlflow.log_metrics({
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "num_predictions": 100,
                "num_labels_received": 100,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn
            })

        print(
            f"[{timestamp}] Batch {batch} envoyé | "
            f"Accuracy: {accuracy:.3f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f} | "
            f"F1: {f1_score:.3f}",
            flush=True
        )

        batch += 1

        # Attendre 10 secondes
        time.sleep(10)

except KeyboardInterrupt:
    print("\nMonitoring arrêté.")