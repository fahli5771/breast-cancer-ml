# 🔬 Breast Cancer Detection using Machine Learning

> **Dataset : Breast Cancer Wisconsin**
> **Algorithmes : K-Means · DBSCAN · KNN · Arbre de Décision**
**Repo GitHub :** [https://github.com/fahli5771/breast-cancer-ml](https://github.com/fahli5771/breast-cancer-ml)

---

# 📖 Introduction

Le cancer du sein est l'une des maladies les plus répandues chez les femmes dans le monde. Une détection précoce permet d'améliorer considérablement les chances de traitement et de guérison.

Dans ce projet, plusieurs algorithmes de Machine Learning sont appliqués au dataset **Breast Cancer Wisconsin** afin de prédire automatiquement si une tumeur est :

* 🔴 **Maligne** (cancéreuse)
* 🟢 **Bénigne** (non cancéreuse)

L'objectif est de comparer les performances de deux grandes familles d'algorithmes :

### 🔹 Clustering (Apprentissage non supervisé)

* K-Means
* DBSCAN

### 🔹 Classification (Apprentissage supervisé)

* K-Nearest Neighbors (KNN)
* Arbre de Décision

Cette comparaison permet d'étudier leurs performances sur un problème médical réel et de mettre en évidence leurs avantages et leurs limites.

---

# 📊 Dataset

Le projet utilise le célèbre **Breast Cancer Wisconsin Dataset**, disponible directement dans la bibliothèque Scikit-Learn.

| Caractéristique       | Valeur      |
| --------------------- | ----------- |
| Nombre d'échantillons | 569         |
| Nombre de variables   | 30          |
| Nombre de classes     | 2           |
| Valeurs manquantes    | 0           |
| Cas malins            | 212 (37.3%) |
| Cas bénins            | 357 (62.7%) |

Les variables représentent différentes mesures cellulaires extraites à partir d'images de biopsies :

* Radius
* Texture
* Perimeter
* Area
* Smoothness
* Compactness
* Concavity
* Symmetry
* Fractal Dimension
* etc.

Chargement du dataset :

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X = data.data
y = data.target
```

---

# 📁 Structure du Projet

```text
breast-cancer-ml/
│
├── breast_cancer_ml.ipynb
├── README.md
└── requirements.txt
```

| Fichier                | Description                                         |
| ---------------------- | --------------------------------------------------- |
| breast_cancer_ml.ipynb | Notebook principal contenant toutes les expériences |
| README.md              | Documentation du projet                             |
| requirements.txt       | Liste des dépendances Python                        |

---

# 🤖 Algorithmes Appliqués

## 🔵 1. K-Means Clustering

### Principe

K-Means est un algorithme de clustering qui divise les données en K groupes en minimisant la distance entre chaque point et le centroïde de son cluster.

Le nombre optimal de clusters a été déterminé grâce à la méthode **Elbow**, qui indique :

**K = 2**

### Résultats

| Métrique                  | Valeur |
| ------------------------- | ------ |
| Adjusted Rand Index (ARI) | 0.6536 |
| Silhouette Score          | 0.3434 |
| Cluster 0                 | 375    |
| Cluster 1                 | 194    |

### Analyse

* Bonne séparation globale des données.
* Les clusters obtenus correspondent relativement bien aux classes réelles.
* Certaines observations restent difficiles à séparer dans les zones de chevauchement.

### Conclusion

K-Means obtient des résultats satisfaisants malgré l'absence d'information sur les classes pendant l'entraînement.

---

## 🟢 2. DBSCAN

### Principe

DBSCAN est un algorithme de clustering basé sur la densité.

Contrairement à K-Means :

* Il ne nécessite pas de définir le nombre de clusters.
* Il détecte automatiquement les valeurs aberrantes (outliers).

### Paramètres

```python
eps = 2.5
min_samples = 5
```

### Résultats

| Métrique                  | Valeur |
| ------------------------- | ------ |
| Clusters détectés         | 2      |
| Outliers détectés         | 224    |
| Adjusted Rand Index (ARI) | 0.0775 |
| Silhouette Score          | 0.1295 |

### Analyse

* Détecte efficacement les points atypiques.
* Identifie 224 observations considérées comme anomalies.
* Faible qualité globale du clustering sur ce dataset.

### Conclusion

DBSCAN n'est pas particulièrement adapté à ce jeu de données mais apporte une information complémentaire grâce à la détection des cas atypiques.

---

## 🔴 3. K-Nearest Neighbors (KNN)

### Principe

KNN classe une nouvelle observation selon les K voisins les plus proches dans l'espace des caractéristiques.

La classe majoritaire parmi ces voisins devient la prédiction finale.

### Configuration

* 80% des données pour l'entraînement
* 20% pour le test
* Valeur optimale : **K = 3**

### Résultats

| Métrique            | Valeur |
| ------------------- | ------ |
| Accuracy            | 98.25% |
| Precision (Maligne) | 1.00   |
| Recall (Maligne)    | 0.95   |
| F1-Score (Maligne)  | 0.98   |
| Precision (Bénigne) | 0.97   |
| Recall (Bénigne)    | 1.00   |
| F1-Score (Bénigne)  | 0.99   |

### Analyse

* Seulement 2 erreurs sur 114 prédictions.
* Très forte précision.
* Excellent rappel pour les tumeurs malignes.
* Très faible taux d'erreur global.

### Conclusion

KNN est l'algorithme le plus performant du projet avec une précision de **98.25%**.

---

## 🟡 4. Arbre de Décision

### Principe

L'Arbre de Décision construit automatiquement des règles logiques de type :

```text
SI condition
ALORS classe A
SINON classe B
```

L'un de ses principaux avantages est son interprétabilité.

### Paramètres

```python
max_depth = 4
criterion = "gini"
```

### Résultats

| Métrique            | Valeur |
| ------------------- | ------ |
| Accuracy            | 93.86% |
| Precision (Maligne) | 0.91   |
| Recall (Maligne)    | 0.93   |
| F1-Score (Maligne)  | 0.92   |
| Precision (Bénigne) | 0.96   |
| Recall (Bénigne)    | 0.94   |
| F1-Score (Bénigne)  | 0.95   |

### Variables les plus importantes

1. worst radius
2. worst concave points

### Analyse

* Bonne performance globale.
* Modèle facilement interprétable.
* Permet d'expliquer chaque décision prise.

### Conclusion

Même s'il est moins performant que KNN, l'Arbre de Décision reste très intéressant dans un contexte médical grâce à sa transparence.

---

# 📈 Comparaison des Résultats

| Algorithme        | Type          | Accuracy   | ARI    | Silhouette |
| ----------------- | ------------- | ---------- | ------ | ---------- |
| K-Means           | Non supervisé | —          | 0.6536 | 0.3434     |
| DBSCAN            | Non supervisé | —          | 0.0775 | 0.1295     |
| KNN (K=3)         | Supervisé     | **98.25%** | —      | —          |
| Arbre de Décision | Supervisé     | 93.86%     | —      | —          |

---

# 🏆 Classement des Modèles

🥇 **KNN** — 98.25%

🥈 **Arbre de Décision** — 93.86%

🥉 **K-Means** — ARI = 0.6536

🏅 **DBSCAN** — ARI = 0.0775

---

# ✅ Conclusion

Ce projet a permis de comparer plusieurs techniques de Machine Learning sur un problème réel de détection du cancer du sein.

Les principaux résultats sont :

* **KNN** est le modèle le plus performant avec une accuracy de **98.25%**.
* **L'Arbre de Décision** offre un excellent compromis entre performance et interprétabilité.
* **K-Means** parvient à retrouver une structure proche des classes réelles malgré l'absence des labels.
* **DBSCAN** est moins performant mais détecte efficacement les observations atypiques.

Ces résultats montrent que les méthodes supervisées sont particulièrement adaptées à ce type de problème lorsque les labels sont disponibles.

### Perspectives

Des améliorations futures peuvent inclure :

* Validation croisée (Cross Validation)
* Random Forest
* Support Vector Machine (SVM)
* Gradient Boosting
* XGBoost
* Optimisation des hyperparamètres

---

# 🚀 Installation

```bash
# Cloner le projet
git clone https://github.com/TON_USERNAME/breast-cancer-ml.git

# Accéder au dossier
cd breast-cancer-ml

# Installer les dépendances
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook breast_cancer_ml.ipynb
```

## requirements.txt

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 🎓 Projet Réalisé dans le Cadre du Cours de Machine Learning

**Dataset : Breast Cancer Wisconsin Dataset**
**Objectif : Détection automatique des tumeurs malignes et bénignes à l'aide de techniques de Machine Learning.**
