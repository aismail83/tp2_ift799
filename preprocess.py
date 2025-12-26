import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import hashlib
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Classe pour le prétraitement des données"""
    
    def __init__(self):
        self.scaler = None
        self.pca = None
        self.umap_reducer = None
        self.data=None
        self.labels=None
        self.data_redus=None
        self.data_clean=None

    def load_hiseq_data(self,data_path, labels_path):
        """Charge les données Hi-Seq"""
        data = pd.read_csv(data_path)
        data = data.drop('Unnamed: 0', axis=1, errors='ignore')
        labels = pd.read_csv(labels_path)
        data['label'] = labels.iloc[:,-1]
        print(f"Dimensions des données Hi-Seq: {data.shape}")
        print(f"Distribution des classes: {data['label'].value_counts()}")
        self.data=data
        self.labels=labels
        return data

    @staticmethod
    def load_ecg_data( data_path):
        """Charge les données ECG"""
        data = np.load(data_path)
        ecg_data = data['ecg']
        X = ecg_data[:, :-1]
        y = ecg_data[:, -1]
        print(f"Dimensions des données ECG: {X.shape}")
        print(f"Distribution des classes: {np.unique(y, return_counts=True)}")
        return X, y
    
    def split_ecg_data(self, X, y):
        """Divise les données ECG selon le protocole spécifié"""
        normal_mask = y == 0
        anomaly_mask = y == 1
        
        X_normal = X[normal_mask]
        X_anomaly = X[anomaly_mask]
        y_normal = y[normal_mask]
        y_anomaly = y[anomaly_mask]
        
        X_train, X_temp_normal, y_train, y_temp_normal = train_test_split(
            X_normal, y_normal, test_size=0.4, random_state=42
        )
        
        X_test_normal, X_val_normal, y_test_normal, y_val_normal = train_test_split(
            X_temp_normal, y_temp_normal, test_size=0.25, random_state=42
        )
        
        X_test_anomaly, X_val_anomaly, y_test_anomaly, y_val_anomaly = train_test_split(
            X_anomaly, y_anomaly, test_size=0.2, random_state=42
        )
        
        X_test = np.vstack([X_test_normal, X_test_anomaly])
        y_test = np.hstack([y_test_normal, y_test_anomaly])
        
        X_val = np.vstack([X_val_normal, X_val_anomaly])
        y_val = np.hstack([y_val_normal, y_val_anomaly])
        
        print(f"Train: {X_train.shape} (→ 60 % des normales, que des 0)")
        print(f"Test: {X_test.shape} (→ 30 % normales + 80 % anomalies)")
        print(f"Validation: {X_val.shape} (→ 10 % normales + 20 % anomalies)")

        return X_train, X_test, X_val, y_train, y_test, y_val
    
    def normalize_data(self, X, method='standard'):
        """Normalise les données"""
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("Méthode de normalisation non supportée")
        
        
        return self.scaler.fit_transform(X) 
    @staticmethod
    def reduce_dimension(X, method='pca', n_components=100, verbose=True):
        """
        Réduction de dimensionnalité des données (PCA, UMAP ou t-SNE).
        
        Paramètres
        ----------
        X : array-like ou DataFrame
            Données à réduire.
        method : str
            Méthode utilisée : 'pca', 'umap' ou 'tsne'.
        n_components : int
            Nombre de composantes à conserver (pour le clustering).
        for_visual : bool
            Si True, force une réduction à 2 composantes pour la visualisation.
        verbose : bool
            Si True, affiche les informations de réduction.
        
        Retour
        ------
        X_reduced : ndarray
            Représentation réduite des données.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values  # conversion DataFrame → numpy

        method = method.lower()
        out_dim = n_components

        # === PCA ===
        if method == 'pca':
            pca = PCA(n_components=out_dim, random_state=42)
            X_reduced = pca.fit_transform(X)
            if verbose:
                explained_var = pca.explained_variance_ratio_.sum()
                print(f"✅ PCA : {out_dim} composantes, variance expliquée = {explained_var:.3f}")

        # === UMAP ===
        elif method == 'umap':
            reducer = umap.UMAP(
                n_components=out_dim,
                n_neighbors=15,
                min_dist=0.1,
                metric='euclidean',
                random_state=42
            )
            X_reduced = reducer.fit_transform(X)
            if verbose:
                print(f"✅ UMAP : réduction à {out_dim} dimensions (voisins=15, min_dist=0.1)")

        # === t-SNE ===
        elif method == 'tsne':
            # t-SNE est coûteux, donc réduction préalable par PCA si très haute dimension
            if X.shape[1] > 50:
                if verbose: print("ℹ️ Réduction préalable à 50 composantes par PCA avant t-SNE...")
                X = PCA(n_components=50, random_state=42).fit_transform(X)
            tsne = TSNE(n_components=min(out_dim, 3),
                        random_state=42, perplexity=30, learning_rate='auto')
            X_reduced = tsne.fit_transform(X)
            if verbose:
                print(f"✅ t-SNE : réduction à {X_reduced.shape[1]} dimensions effectuée")

        else:
            raise ValueError("❌ Méthode non supportée. Choisir parmi : 'pca', 'umap', 'tsne'.")

        return X_reduced

    
    
    def check_missing_values(self, data):
        """Vérifie les valeurs manquantes"""
        if isinstance(data, pd.DataFrame):
            missing = data.isnull().sum()
            total = int(missing.sum())
        else:
            total = int(np.isnan(data).sum())
            missing = total
        print(f"Valeurs manquantes au total: {total}")
        return missing

    def check_duplicates(self, show_examples=True):
        """
        Vérifie la présence de doublons dans un DataFrame ou un tableau numpy.
        Renvoie le nombre de doublons détectés.
        
        Parameters
        ----------
        data : pd.DataFrame or np.ndarray
            Données à analyser.
        show_examples : bool (default=True)
            Si True, affiche les premières lignes dupliquées.
        """
        print("=== Vérification des doublons ===")

        # 🔹 Cas DataFrame pandas
        if isinstance(self.data, pd.DataFrame):
            duplicate_count = self.data.duplicated().sum()
            print(f"🔁 Nombre de lignes dupliquées : {duplicate_count}")

            if duplicate_count > 0 and show_examples:
                print("\n🧾 Exemples de doublons :")
                print(data[data.duplicated()].head())
    

    def check_column_duplicates(self):
        """
        Vérifie les colonnes dupliquées ou identiques dans un DataFrame.
        Utilise un hash de chaque colonne pour accélérer la détection.
        Retourne un dictionnaire des colonnes dupliquées.
        """
        print("=== Vérification des colonnes dupliquées (optimisée) ===")

        # Calcul du hash de chaque colonne
        hashes = {}
        for col in self.data.columns:
            col_hash = hashlib.md5(pd.util.hash_pandas_object(self.data[col], index=False).values).hexdigest()
            hashes.setdefault(col_hash, []).append(col)

        # Identifier les groupes de doublons
        duplicates = {cols[0]: cols[1:] for cols in hashes.values() if len(cols) > 1}

        if duplicates:
            print(f"🔁 {len(duplicates)} groupes de colonnes identiques trouvés.")
            for base_col, dups in duplicates.items():
                print(f"- {base_col}: {len(dups)} doublons → {dups[:5]}{'...' if len(dups) > 5 else ''}")
        else:
            print("✅ Aucune colonne dupliquée détectée.")

        return duplicates

    def remove_duplicate_columns(self,duplicates, verbose=True):

        if duplicates:
            # 🔹 Supprimer toutes les colonnes dupliquées sauf la première
            all_dups = [dup for sublist in duplicates.values() for dup in sublist]
            df_cleaned = self.data.drop(columns=all_dups)
            self.data_redus=df_cleaned
            if verbose:
                print(f"\n🧹 {len(all_dups)} colonnes supprimées.")
                print(f"Dimensions après nettoyage : {df_cleaned.shape}")
            return df_cleaned
        else:
            if verbose:
                print("✅ Aucune colonne dupliquée détectée.")
                self.data_redus =self.data

            return self.data

    
    def remove_constant_columns(self, verbose=True):
        """
        Supprime les colonnes qui ont la même valeur sur toutes les lignes.
        (colonnes constantes ou invariantes)
        """
        if not isinstance(self.data_redus, pd.DataFrame):
            raise TypeError("L'entrée doit être un DataFrame pandas.")

        # 🔹 Détection des colonnes constantes
        constant_cols = [col for col in self.data_redus.columns if self.data_redus[col].nunique(dropna=False) <= 1]

        if constant_cols:
            if verbose:
                print(f"⚠️ {len(constant_cols)} colonnes constantes détectées :")
                print(constant_cols[:10], "..." if len(constant_cols) > 10 else "")
            df_cleaned = self.data_redus.drop(columns=constant_cols)
            if verbose:
                print(f"🧹 {len(constant_cols)} colonnes supprimées.")
                print(f"Dimensions après nettoyage : {df_cleaned.shape}")
                self.data_clean= df_cleaned
            return df_cleaned, constant_cols
        else:
            if verbose:
                print("✅ Aucune colonne constante détectée.")
                self.data_clean=self.data_redus
            return self.data_redus, []
        
    @staticmethod
    def prepare_clustering_data(data, use_reduction=True, method='pca', n_components=100):
        """
        Prépare les données pour le clustering :
        - Sépare X et y (si 'label' existe)
        - Applique la réduction de dimension demandée
        """

        # 1) Séparation X / y
        if isinstance(data, pd.DataFrame) and 'label' in data.columns:
            X = data.drop('label', axis=1).values
            y = data['label'].values
        else:
            X = data
            y = None

        # 2) Réduction (si demandé)
        if use_reduction:
            X_processed = DataPreprocessor.reduce_dimension(
                X,
                method=method,
                n_components=n_components
            )
        else:
            X_processed = X

        return X_processed, y
