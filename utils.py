import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from preprocess import DataPreprocessor
from train import AutoencoderTrainer
from sklearn.ensemble import IsolationForest
from models import Autoencoder, DenoisingAutoencoder, SparseAutoencoder, VariationalAutoencoder

RANDOM_STATE = 42
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix
)
import time
import torch
from torch.utils.data import DataLoader, TensorDataset
import psutil
import os

class Metrics:
    """Classe pour calculer les métriques d'évaluation"""
    
    @staticmethod
    def clustering_metrics(X, labels, true_labels=None):
        metrics = {}
        if len(np.unique(labels)) > 1:
            metrics['silhouette'] = silhouette_score(X, labels)
            metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
            metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
        else:
            metrics['silhouette'] = -1
            metrics['calinski_harabasz'] = -1
            metrics['davies_bouldin'] = float('inf')
        if true_labels is not None:
            metrics['ari'] = adjusted_rand_score(true_labels, labels)
            metrics['nmi'] = normalized_mutual_info_score(true_labels, labels)
        return metrics
    
    @staticmethod
    def anomaly_detection_metrics(y_true, y_pred, y_scores=None):
        metrics = {}
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        if y_scores is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
        return metrics
    
    @staticmethod
    def computational_metrics(execution_times, memory_usage):
        return {
            'mean_time': np.mean(execution_times),
            'std_time': np.std(execution_times),
            'mean_memory': np.mean(memory_usage),
            'std_memory': np.std(memory_usage)
        }

class Visualization:
    """Classe pour la visualisation des résultats"""
    
    @staticmethod
    def plot_clustering_results(X, labels, true_labels=None, title="Clustering Results"):
        """
        Visualise les résultats de clustering avec Seaborn :
        - Compare les clusters prédits et la vérité terrain (si disponible)
        - Gère les étiquettes textuelles ou numériques
        - Produit des légendes automatiques et couleurs harmonieuses
        """
        
        def encode_if_needed(y):
            """Encode les labels si ce sont des chaînes de caractères."""
            if y is None:
                return None
            if not isinstance(y, pd.Series):
                y = pd.Series(y)
            if y.dtype == object or y.apply(lambda v: isinstance(v, str)).any():
                le = LabelEncoder()
                y=le.fit_transform(y)
                return y, np.unique(y)
            else:
                return y.values, np.unique(y)

        # Encodage labels
        labels_enc, classes_pred = encode_if_needed(labels)
        true_labels_enc, classes_true = (encode_if_needed(true_labels)
                                        if true_labels is not None else (None, None))

        # Réduction 2D si besoin
        if X.shape[1] > 2:
            from sklearn.decomposition import PCA
            X_2d = PCA(n_components=2).fit_transform(X)
        else:
            X_2d = X

        df_pred = pd.DataFrame({
            'x1': X_2d[:, 0],
            'x2': X_2d[:, 1],
            'Cluster': [classes_pred[i] for i in labels_enc]
        })

        if true_labels is not None:
            df_true = pd.DataFrame({
                'x1': X_2d[:, 0],
                'x2': X_2d[:, 1],
                'Classe': [classes_true[i] for i in true_labels_enc]
            })

        # --- Visualisation Seaborn ---
        if true_labels is None:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=df_pred, x='x1', y='x2', hue='Cluster', palette='tab10', s=60, edgecolor=None)
            plt.title(f"{title} - Clusters prédits", fontsize=14)
            plt.xlabel("Axe 1"); plt.ylabel("Axe 2")
            plt.legend(title="Clusters", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.show()

        else:
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            sns.scatterplot(data=df_pred, x='x1', y='x2', hue='Cluster',
                            palette='tab10', s=60, edgecolor=None, ax=axes[0])
            axes[0].set_title(f"{title} - Clusters prédits", fontsize=13)
            axes[0].set_xlabel("Axe 1"); axes[0].set_ylabel("Axe 2")
            axes[0].legend(title="Clusters", bbox_to_anchor=(1.05, 1), loc='upper left')

            sns.scatterplot(data=df_true, x='x1', y='x2', hue='Classe',
                            palette='tab10', s=60, edgecolor='k', ax=axes[1])
            axes[1].set_title(f"{title} - Vérité terrain", fontsize=13)
            axes[1].set_xlabel("Axe 1"); axes[1].set_ylabel("Axe 2")
            axes[1].legend(title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')

            plt.tight_layout()
            plt.show()


        
    @staticmethod
    def plot_anomaly_detection_results(y_true, y_scores, threshold=None):
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes[0, 0].hist(y_scores[y_true == 0], bins=50, alpha=0.7, label='Normales')
        axes[0, 0].hist(y_scores[y_true == 1], bins=50, alpha=0.7, label='Anomalies')
        if threshold is not None:
            axes[0, 0].axvline(threshold, linestyle='--', label=f'Seuil: {threshold:.3f}')
        axes[0, 0].legend(); axes[0, 0].set_title("Distribution des Scores d'Anomalie")
        from sklearn.metrics import roc_curve, roc_auc_score as _auc
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        axes[1, 0].plot(fpr, tpr, label=f'AUC={_auc(y_true, y_scores):.3f}')
        axes[1, 0].plot([0, 1], [0, 1], 'k--'); axes[1, 0].legend(); axes[1, 0].set_title('Courbe ROC')
        if threshold is not None:
            import seaborn as sns
            from sklearn.metrics import confusion_matrix
            y_pred = (y_scores > threshold).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[0, 1])
            axes[0, 1].set_title('Matrice de Confusion')
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            text = [
                f"Accuracy: {accuracy_score(y_true, y_pred):.3f}",
                f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}",
                f"Recall: {recall_score(y_true, y_pred, zero_division=0):.3f}",
                f"F1: {f1_score(y_true, y_pred, zero_division=0):.3f}"
            ]
            axes[1, 1].axis('off'); axes[1, 1].text(0.1, 0.5, "\n".join(text), fontsize=12)
        plt.tight_layout(); plt.show()

class DataLoaderUtils:
    @staticmethod
    def create_dataloader(X, y=None, batch_size=32, shuffle=True):
        X_tensor = torch.FloatTensor(X)
        if y is not None:
            y_tensor = torch.FloatTensor(y)
            dataset = TensorDataset(X_tensor, y_tensor)
        else:
            dataset = TensorDataset(X_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    @staticmethod
    def get_memory_usage():
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024

class ExperimentUtils:

    def isolation_forest_experiment(X_train, X_test, y_test, random_state=42):
        """Expérience avec Isolation Forest pour la détection d'anomalies"""
        start = time.time()

        # Modèle Isolation Forest
        iso = IsolationForest(
            contamination=0.1,   # proportion estimée d'anomalies
            random_state=random_state
        )

        # Entraînement sur les données normales uniquement
        iso.fit(X_train)

        # Score d'anomalie (plus le score est grand → plus suspect)
        test_scores = -iso.score_samples(X_test)

        # Seuil = 90e percentile
        thr = np.percentile(test_scores, 90)

        # Prédictions binaires (1 = anomalie, 0 = normal)
        test_pred = (test_scores > thr).astype(int)

        # Évaluation des performances
        m = Metrics.anomaly_detection_metrics(y_test, test_pred, test_scores)
        m['execution_time'] = time.time() - start

        return m, test_scores


    @staticmethod
    def run_clustering_experiment(X, method, n_clusters=5, **kwargs):
        if method == 'kmeans':
            model = KMeans(n_clusters=n_clusters, random_state=kwargs.get('random_state', RANDOM_STATE))
        elif method == 'dbscan':
            model = DBSCAN(**kwargs)
        elif method == 'spectral':
            model = SpectralClustering(n_clusters=n_clusters, random_state=kwargs.get('random_state', RANDOM_STATE))
        else:
            raise ValueError('Méthode non supportée')
        labels = model.fit_predict(X)
        return labels, model
    
    
    @staticmethod
    def run_multiple_clustering_experiments(
        data,
        methods=('kmeans', 'dbscan', 'spectral'),
        n_clusters=5,
        n_runs=10,
        n_components=100,
        use_reduction=True,
        dbscan_params=None,
        verbose=True,
        plot_best_run=False
    ):
        """
        Exécute n_runs expériences pour chaque combinaison
        (méthode, réduction), retourne un DataFrame des métriques
        et affiche le meilleur run selon le Silhouette Score.
        """

        if dbscan_params is None:
            dbscan_params = {'eps': 3, 'min_samples': 5}

        all_summaries = {}
        if use_reduction:
            redus=['pca', 'umap', 'tsne']
        else:
             redus=['sans_reduction']

        for redu in redus:

            if verbose:
                print(f"\n=== Réduction {redu.upper()} ===")

            X_clustering, y_true = DataPreprocessor.prepare_clustering_data(
                data=data,
                use_reduction=use_reduction,
                method=redu,
                n_components=n_components
            )

            for method in methods:

                if verbose:
                    print(f"\n→ Méthode de clustering : {method.upper()}")

                run_metrics = []
                all_labels = []   # Labels de chaque run
                all_X = []        # embeddings de chaque run (toujours X_clustering ici)

                for run_idx in range(n_runs):
                    seed = 1000 + run_idx
                    # --- mesure coût computationnel ---
                    start_time = time.time()
                    mem_before = DataLoaderUtils.get_memory_usage()
                    if method == 'dbscan':
                        labels, model = ExperimentUtils.run_clustering_experiment(
                            X_clustering,
                            method,
                            **dbscan_params
                        )
                    else:
                        labels, model = ExperimentUtils.run_clustering_experiment(
                            X_clustering,
                            method,
                            n_clusters=n_clusters,
                            random_state=seed
                        )
                    elapsed = time.time() - start_time
                    mem_after = DataLoaderUtils.get_memory_usage()
                    mem_used = max(0.0, mem_after - mem_before)

                    # --- métriques de clustering ---
                    metrics = Metrics.clustering_metrics(X_clustering, labels, y_true)

                    # ➕ on injecte le coût computationnel dans le même dict
                    metrics["time_s"] = elapsed
                    metrics["mem_mb"] = mem_used

                    run_metrics.append(metrics)

                    # Stockage pour analyse du meilleur run
                    all_labels.append(labels)
                    all_X.append(X_clustering)

                    

                # ======================================================
                # 🔥 Sélection du meilleur run selon Silhouette Score
                # ======================================================
                silhouette_scores = [m['silhouette'] for m in run_metrics]
                best_run_idx = int(np.argmax(silhouette_scores))

                if verbose:
                    print(f"   → Meilleur run : {best_run_idx+1}/{n_runs} "
                        f" (Silhouette = {silhouette_scores[best_run_idx]:.3f})")

                # ======================================================
                # 🔥 Affichage du meilleur run
                # ======================================================
                if plot_best_run:
                    try:
                        Visualization.plot_clustering_results(
                            all_X[best_run_idx],
                            all_labels[best_run_idx],
                            y_true,
                            title=f'Meilleur run : {method.upper()} + {redu.upper()} '
                                f'(run {best_run_idx+1})'
                        )
                    except Exception as e:
                        print("⚠️ Erreur affichage meilleur run :", e)

                # ======================================================
                # 🔢 Agrégation statistique
                # ======================================================
                df_runs = pd.DataFrame(run_metrics)
                means = df_runs.mean(axis=0)
                stds = df_runs.std(axis=0)

                combo_name = f"{method}_{redu}"
                summary_dict = {}

                for metric_name in df_runs.columns:
                    mu = means[metric_name]
                    sigma = stds[metric_name]
                    summary_dict[f"{metric_name}_mean"] = mu
                    summary_dict[f"{metric_name}_std"] = sigma
                    summary_dict[f"{metric_name}_mu±σ"] = f"{mu:.3f} ± {sigma:.3f}"

                all_summaries[combo_name] = summary_dict

        return pd.DataFrame(all_summaries).T


    
    @staticmethod
    def autoencoder_experiment(X_train, X_test, X_val, y_test, y_val, model_type='standard', random_state=42):
        """Expérience de détection d'anomalies avec auto-encodeur."""
        torch.manual_seed(random_state)
        input_dim = X_train.shape[1]

        # Sélection du modèle
        if model_type == 'standard':
            model = Autoencoder(input_dim)
        elif model_type == 'denoising':
            model = DenoisingAutoencoder(input_dim)
        elif model_type == 'sparse':
            model = SparseAutoencoder(input_dim)
        elif model_type == 'vae':
            model = VariationalAutoencoder(input_dim)
        else:
            raise ValueError("Type de modèle non supporté")

        # Préparation des DataLoaders
        train_loader = DataLoaderUtils.create_dataloader(X_train, batch_size=32, shuffle=True)
        test_loader = DataLoaderUtils.create_dataloader(X_test, batch_size=32, shuffle=False)
        val_loader = DataLoaderUtils.create_dataloader(X_val, batch_size=32, shuffle=False)

        # Entraînement
        trainer = AutoencoderTrainer(model)
        trainer.train(train_loader, val_loader, epochs=10, lr=1e-3, patience=10)

        # Calcul des scores d'anomalie sur les données de test
        test_scores = trainer.compute_anomaly_scores(test_loader)

        # Recherche du seuil optimal sur l’ensemble de validation
        thr, best_f1 = trainer.find_optimal_threshold(val_loader, y_val)

        # Prédictions binaires
        test_pred = (test_scores > thr).astype(int)

        # Calcul des métriques
        m = Metrics.anomaly_detection_metrics(y_test, test_pred, test_scores)
        m['optimal_threshold'] = float(thr)
        m['best_f1_val'] = float(best_f1)
        return m, test_scores


    @staticmethod
    def run_multiple_experiments(experiment_func, n_runs=10, *args, **kwargs):
        """
        Exécute plusieurs expériences et retourne la moyenne des résultats.
        """
        results = []
        execution_times = []
        memory_usage = []

        print(f"▶️ Lancement de {n_runs} expériences pour '{experiment_func.__name__}'")

        for run in range(n_runs):
            try:
                start_time = time.time()
                start_memory = DataLoaderUtils.get_memory_usage()
                
                result = experiment_func(*args, **kwargs, random_state=run)
                
                end_time = time.time()
                end_memory = DataLoaderUtils.get_memory_usage()

                execution_times.append(end_time - start_time)
                memory_usage.append(end_memory - start_memory)

                # ⭐ Correction ici : conserver les test_scores
                if isinstance(result, tuple):
                    m, scores = result
                    m["test_scores"] = scores
                    results.append(m)
                else:
                    results.append(result)

                print(f"  ✅ Run {run+1}/{n_runs} terminé (Δt={execution_times[-1]:.2f}s)")
            except Exception as e:
                print(f"  ⚠️ Erreur au run {run+1}: {e}")
                continue

        # --- Agrégation ---
        if not results:
            raise RuntimeError("Aucun résultat valide n’a été produit.")

        if isinstance(results[0], dict):
            aggregated_results = {}
            for key in results[0].keys():
                values = [r[key] for r in results if key in r]
                if values:
                    aggregated_results[f'{key}_mean'] = float(np.mean(values))
                    aggregated_results[f'{key}_std'] = float(np.std(values))
        else:
            aggregated_results = {
                'mean': float(np.mean(results)),
                'std': float(np.std(results))
            }

        aggregated_results.update({
            'mean_time': np.mean(execution_times),
            'std_time': np.std(execution_times),
            'mean_memory': np.mean(memory_usage),
            'std_memory': np.std(memory_usage)
        })
       
        return aggregated_results, results
