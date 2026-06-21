# Rapport de Projet — Deep Learning
**ELAIATI Kenza** · 4IIR — IA & Data Analysis · EMSI Casablanca · 2025–2026

---

## Sommaire

1. [Présentation du projet](#1-présentation-du-projet)
2. [Installation et configuration](#2-installation-et-configuration)
3. [Partie I — MLP sur Wine Quality](#3-partie-i--mlp-sur-wine-quality)
4. [Partie II — CNN sur FashionMNIST](#4-partie-ii--cnn-sur-fashionmnist)
5. [Partie III — LSTM / GRU / Seq2Seq](#5-partie-iii--lstm--gru--seq2seq)
6. [Sauvegarde des modèles](#6-sauvegarde-des-modèles)
7. [Discussion transversale](#7-discussion-transversale)
8. [Conclusion](#8-conclusion)

---

## 1. Présentation du projet

Ce projet couvre les trois grandes familles d'architectures vues en Deep Learning. Tout est implémenté sous **PyTorch** — je préfère PyTorch à Keras/TensorFlow parce qu'il expose tous les détails (graphe de calcul, gradients, device) et qu'on peut vraiment voir ce qui se passe à chaque étape.

Le fil rouge du projet : montrer qu'une même idée (descente de gradient + rétropropagation) se décline différemment selon la nature des données. Un tableau de chiffres, une image, une phrase en français — ces trois types de données n'ont pas la même structure, et c'est pour ça qu'on ne peut pas utiliser la même architecture partout.

| Partie | Modèle | Dataset | Tâche |
|--------|--------|---------|-------|
| I | MLP | Wine Quality (UCI) | Classification de qualité du vin — 7 classes |
| II | CNN (LeNet) | FashionMNIST | Reconnaissance de vêtements — 10 classes |
| III | LSTM + Seq2Seq | Corpus Tatoeba FR→EN | Traduction automatique |

---

## 2. Installation et configuration

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib
```

Pour le device, j'ai travaillé sur CPU (pas de GPU disponible) mais le code gère les deux automatiquement :

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Une erreur que j'ai faite au début : oublier de faire `.to(device)` sur les données **et** sur le modèle. PyTorch lève une *RuntimeError: Expected all tensors to be on the same device* si le modèle est sur CUDA et les données sur CPU. Il faut déplacer les deux.

---

## 3. Partie I — MLP sur Wine Quality

### 3.1 Pourquoi ce dataset

Le Wine Quality (vin blanc, UCI) contient 4898 échantillons, 11 features physico-chimiques (acidité, alcool, sucre résiduel...) et une note de qualité entre 3 et 9. J'ai décalé les notes pour que les classes commencent à 0 (donc classes 0 à 6), parce que `CrossEntropyLoss` de PyTorch attend des indices entiers à partir de 0.

C'est un bon cas d'usage pour le MLP : les features sont numériques, sans structure spatiale ni temporelle, et le volume de données est suffisant pour entraîner un petit réseau sans overfitter facilement.

### 3.2 Préparation des données

```python
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
df  = pd.read_csv(url, sep=';')

X = df.drop('quality', axis=1).values
y = df['quality'].values - 3   # classes 0..6

# Split : 60% train / 20% val / 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

# Normalisation — CRUCIAL : fit uniquement sur le train
scaler   = StandardScaler()
X_train  = scaler.fit_transform(X_train)
X_val    = scaler.transform(X_val)    # même règle, pas de re-fit
X_test   = scaler.transform(X_test)
```

La normalisation est indispensable pour un MLP. Sans elle, une feature comme le dioxyde de soufre total (≈100–200) va dominer le gradient et les autres features n'apprendront presque rien. Le `StandardScaler` ramène tout à µ=0, σ=1.

Erreur classique à ne pas faire : appeler `fit_transform` sur le val ou le test. On doit appliquer **la même normalisation** apprise sur le train — sinon on a une fuite de données (*data leakage*) qui fait paraître les résultats meilleurs qu'ils ne sont vraiment.

### 3.3 Deux façons de construire un MLP

**nn.Sequential** — rapide à écrire, pratique pour des architectures simples :

```python
model_sequential = nn.Sequential(
    nn.Linear(11, 64),
    nn.ReLU(),
    nn.Linear(64, 7)
)
```

**Classe personnalisée** — recommandée pour tout projet sérieux :

```python
class WineClassifierCustom(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(WineClassifierCustom, self).__init__()
        self.fc1  = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

model_custom = WineClassifierCustom(input_size=11, hidden_size=64, num_classes=7)
```

La différence de performance est nulle ici, mais la classe personnalisée est bien plus flexible. Avec `nn.Sequential`, on ne peut pas facilement ajouter du dropout sur une seule couche, implémenter des connexions résiduelles, ou avoir une logique conditionnelle dans le `forward`. J'ai gardé la classe pour la suite du projet.

### 3.4 Inspection des paramètres

```python
for name, param in model_custom.named_parameters():
    if param.requires_grad:
        print(f"{name} — shape : {param.data.shape}")
```

Résultat :
- `fc1.weight` → (64, 11)  
- `fc1.bias`   → (64,)  
- `fc2.weight` → (7, 64)  
- `fc2.bias`   → (7,)  

Total : 64×11 + 64 + 7×64 + 7 = **1 031 paramètres**. C'est très petit, mais suffisant pour ce problème.

Le `state_dict()` stocke exactement ces tenseurs. Comprendre ça m'a aidé à démystifier la sauvegarde : on ne sérialise pas "le modèle entier", juste ses poids numériques.

### 3.5 Initialisation des poids — trois stratégies

```python
# 1. Gaussienne — défaut PyTorch (Kaiming uniform)
#    Bonne en général avec ReLU, rien à changer

# 2. Constante — à ne surtout pas utiliser en pratique
def init_constant(m):
    if isinstance(m, nn.Linear):
        nn.init.constant_(m.weight, 0.1)
        nn.init.zeros_(m.bias)
# Problème : tous les neurones d'une couche ont les mêmes poids → même gradient
# → même mise à jour → ils restent identiques pendant tout l'entraînement
# Le réseau perd toute sa capacité de représentation (symétrie non brisée)

# 3. Xavier Uniform — celle retenue ici
def init_weights_xavier(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)

model_custom.apply(init_weights_xavier)
```

**Pourquoi Xavier ?** Cette méthode tire les poids dans l'intervalle `[-√(6/(fan_in + fan_out)), +√(6/(fan_in + fan_out))]`. Pour une couche 11→64, ça donne environ ±0.31. L'objectif est de maintenir une variance stable du signal à travers les couches dans les deux sens : si les poids sont trop grands, les activations saturent dès la première époque ; s'ils sont trop petits, le signal s'atténue et les couches profondes n'apprennent rien.

### 3.6 Entraînement

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_custom.parameters(), lr=0.001)

X_train, y_train = X_train.to(device), y_train.to(device)
X_val,   y_val   = X_val.to(device),   y_val.to(device)

for epoch in range(100):
    # --- Phase d'entraînement ---
    model_custom.train()
    optimizer.zero_grad()          # OBLIGATOIRE — PyTorch accumule les gradients
    outputs = model_custom(X_train)
    loss    = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    # --- Phase de validation ---
    model_custom.eval()
    with torch.no_grad():          # désactive le graphe de calcul → moins de mémoire
        val_outputs = model_custom(X_val)
        val_loss    = criterion(val_outputs, y_val)

    if (epoch + 1) % 10 == 0:
        print(f"Époque {epoch+1}/100 | Loss train : {loss.item():.4f} | Loss val : {val_loss.item():.4f}")
```

`optimizer.zero_grad()` est l'oubli le plus fréquent pour quelqu'un qui débute. Si on ne réinitialise pas les gradients à chaque itération, ils s'accumulent d'une époque à l'autre et l'entraînement diverge.

### 3.7 Évaluation et limites

```python
from sklearn.metrics import classification_report

model_custom.eval()
X_test_dev = X_test.to(device)
with torch.no_grad():
    preds    = model_custom(X_test_dev)
    _, y_hat = torch.max(preds, 1)

print(classification_report(y_test.cpu(), y_hat.cpu()))
```

**Limites observées sur ce dataset :** Le jeu de données est très déséquilibré — les notes 5 et 6 représentent la grande majorité des exemples, tandis que les notes 3 et 9 (extrêmes) sont rares. Le modèle apprend à bien classer les cas fréquents mais est presque incapable de détecter les vins de très mauvaise ou très bonne qualité. L'accuracy globale peut paraître correcte (~55-60%) alors que le F1 sur les classes rares est proche de 0.

Pour améliorer ça, on pourrait utiliser des poids de classe dans `CrossEntropyLoss`, faire de l'oversampling (SMOTE), ou augmenter la profondeur du réseau avec du dropout pour mieux capturer les interactions non-linéaires entre features.

---

## 4. Partie II — CNN sur FashionMNIST

### 4.1 Convolution 2D : calcul manuel

Avant d'utiliser `nn.Conv2d`, j'ai implémenté la corrélation croisée 2D à la main :

```python
def corr2d(X, K):
    h, w = K.shape
    Y    = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i+h, j:j+w] * K).sum()
    return Y

# Test
X = torch.tensor([[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]])
K = torch.tensor([[0., 1.], [2., 3.]])
print(corr2d(X, K))
# → tensor([[19., 25.], [37., 43.]])
```

La formule de la taille de sortie pour une convolution :

```
sortie = floor((entrée - filtre + 2×padding) / stride) + 1
```

Appliquée à LeNet sur FashionMNIST (28×28) :
- Conv1 : filtre 5, padding=2, stride=1 → (28 - 5 + 4)/1 + 1 = **28**
- AvgPool 2×2 → **14**
- Conv2 : filtre 5, padding=0, stride=1 → (14 - 5)/1 + 1 = **10**
- AvgPool 2×2 → **5**
- Flatten : 16 × 5 × 5 = **400**

### 4.2 Architecture LeNet implémentée

```
Entrée : 1 × 28 × 28
    │
    ├─ Conv2d(1→6, 5×5, pad=2) + Sigmoid   →  6 × 28 × 28
    ├─ AvgPool2d(2×2)                       →  6 × 14 × 14
    ├─ Conv2d(6→16, 5×5)       + Sigmoid   → 16 × 10 × 10
    ├─ AvgPool2d(2×2)                       → 16 × 5 × 5
    ├─ Flatten                              →        400
    ├─ Linear(400→120)         + Sigmoid   →        120
    ├─ Linear(120→84)          + Sigmoid   →         84
    └─ Linear(84→10)                        →         10  ← logits
```

```python
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1   = nn.Linear(16 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool1(torch.sigmoid(self.conv1(x)))
        x = self.pool2(torch.sigmoid(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)   # flatten
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return self.fc3(x)

model_cnn = LeNet().to(device)
```

### 4.3 Variantes testées

```python
class LeNetVariant(nn.Module):
    def __init__(self, pooling_type='avg'):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.pool  = nn.MaxPool2d(2, 2) if pooling_type == 'max' else nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1   = nn.Linear(16 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))   # ReLU au lieu de Sigmoid
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)
```

**MaxPooling vs AvgPooling :** MaxPool garde la valeur la plus forte dans chaque fenêtre 2×2 — il est agressif et bon pour détecter la présence d'un motif local. AvgPool fait une moyenne — il conserve une information plus lissée et préserve mieux les structures globales. Pour de la classification d'images, MaxPool converge généralement plus vite.

**Stride=2 à la première conv :** Avec `stride=2`, l'image passe directement de 28×28 à 14×14 dès la première couche, sans pooling séparé. C'est plus rapide mais on perd des détails fins — la différence entre une sandale et un escarpin tient parfois à des pixels proches.

| Config | Avantage | Inconvénient |
|--------|----------|--------------|
| AvgPool + Sigmoid | Fidèle à l'original LeNet | Sigmoid sature, entraînement lent |
| MaxPool + ReLU | Convergence rapide | Peut sur-accentuer les features bruitées |
| Stride=2 conv1 | Moins de calculs | Perte de résolution spatiale précoce |

### 4.4 Visualisation des feature maps

```python
dataiter   = iter(test_loader)
images, _  = next(dataiter)
img        = images[0].unsqueeze(0).to(device)

feature_maps = model_cnn.conv1(img)   # sortie de la 1ère conv : 6 cartes

plt.figure(figsize=(10, 3))
for i in range(6):
    plt.subplot(1, 6, i+1)
    plt.imshow(feature_maps[0, i].detach().cpu().numpy(), cmap='gray')
    plt.axis('off')
plt.suptitle("Feature maps — Conv1 (6 filtres)")
plt.tight_layout()
plt.show()
```

Ce qu'on observe : certains filtres répondent aux contours horizontaux, d'autres aux verticaux, d'autres encore à des zones de texture uniforme (comme le tissu d'un t-shirt vs les lacets d'une basket). C'est cohérent avec l'idée que les premières couches apprennent des détecteurs de bas niveau, avant que les couches suivantes combinent ces détecteurs pour reconnaître des formes plus complexes.

### 4.5 Pourquoi le CNN bat le MLP sur les images

Un MLP traite une image 28×28 comme un vecteur plat de 784 valeurs. Il ne sait pas que le pixel (14,14) et son voisin (14,15) sont proches dans l'espace. Il doit apprendre toutes les relations spatiales depuis zéro, ce qui demande énormément de données et de paramètres.

Le CNN exploite trois hypothèses sur les données visuelles :
- **Localité** : ce qui est important dans une image se concentre dans des zones locales
- **Partage des poids** : le même filtre (détecteur de contour, par exemple) est utile partout dans l'image — pas besoin d'en apprendre un différent pour chaque position
- **Hiérarchie** : couche 1 apprend des bords → couche 2 apprend des formes → couches profondes apprennent des objets

En pratique : un MLP dense sur FashionMNIST plafonne autour de 87-88% d'accuracy. LeNet dépasse facilement 90% avec beaucoup moins de paramètres effectivement utiles, parce qu'il n'a pas à apprendre une version de chaque filtre pour chaque position de l'image.

---

## 5. Partie III — LSTM / GRU / Seq2Seq

### 5.1 Préparation du corpus FR→EN

Corpus Tatoeba simplifié :

```python
data_fr = ["le chat dort", "le chien court", "elle aime les chats"]
data_en = ["the cat sleeps", "the dog runs", "she likes cats"]
```

Construction du vocabulaire avec tokens spéciaux :

```python
def build_vocab(sentences):
    vocab = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
    for sent in sentences:
        for word in sent.lower().split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab

vocab_fr = build_vocab(data_fr)
vocab_en = build_vocab(data_en)
```

Rôle de chaque token spécial :
- `<PAD>` (0) : rembourrage pour aligner les séquences dans un batch (toutes doivent avoir la même longueur)
- `<SOS>` (1) : signal de début, toujours donné au décodeur comme premier input pour démarrer la génération
- `<EOS>` (2) : signal de fin — le décodeur doit apprendre à le générer pour signaler qu'il a fini
- `<UNK>` (3) : token pour les mots hors-vocabulaire

Conversion et padding :

```python
def sentence_to_tensor(sentence, vocab):
    indices  = [vocab["<SOS>"]]
    indices += [vocab.get(w, vocab["<UNK>"]) for w in sentence.lower().split()]
    indices.append(vocab["<EOS>"])
    return torch.tensor(indices)

tensors_fr = [sentence_to_tensor(s, vocab_fr) for s in data_fr]
tensors_en = [sentence_to_tensor(s, vocab_en) for s in data_en]

input_data  = pad_sequence(tensors_fr, batch_first=True, padding_value=0)
target_data = pad_sequence(tensors_en, batch_first=True, padding_value=0)
```

### 5.2 Architecture LSTM — explication détaillée

#### Pourquoi pas un RNN classique ?

Le RNN standard souffre du **vanishing gradient** : lors de la rétropropagation à travers le temps (BPTT), le gradient est multiplié à chaque pas de temps par les poids récurrents. Si les valeurs propres de la matrice de poids sont inférieures à 1, le gradient s'annule exponentiellement. Si elles sont supérieures à 1, il explose. En pratique, un RNN classique "oublie" ce qu'il a vu au-delà de 10-15 pas de temps.

#### La solution LSTM

Le **LSTM** (Hochreiter & Schmidhuber, 1997) introduit une **cellule mémoire** `c_t` distincte de l'état caché `h_t`. Cette cellule peut transporter de l'information sur de longues distances sans la dégrader, grâce à un mécanisme de portes qui contrôle ce qu'on lit, ce qu'on écrit, et ce qu'on oublie.

**Deux états coexistent à chaque pas de temps :**
- `h_t` → état caché, mémoire à court terme (ce que le réseau expose à l'extérieur)
- `c_t` → état de cellule, mémoire à long terme (la "mémoire interne" du LSTM)

**Schéma de la cellule LSTM :**

```
         x_t         h_{t-1}
          │               │
    ──────┴───────────────┴──────────────────────────────────┐
    │                                                        │
    │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────┐ │
    │  │  Forget  │  │  Input   │  │   Gate   │  │Output │ │
    │  │  Gate    │  │  Gate    │  │   g_t    │  │ Gate  │ │
    │  │  f_t     │  │  i_t     │  │  (tanh)  │  │  o_t  │ │
    │  │  (σ)     │  │  (σ)     │  │          │  │  (σ)  │ │
    │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───┬───┘ │
    └───────┼─────────────┼─────────────┼─────────────┼─────┘
            │             │    i_t ⊙ g_t│             │
c_{t-1}────►⊗─────────────►(+)──────────►c_t          │
         f_t⊙c_{t-1}                     │             │
                                         └──tanh──►⊗──►h_t
                                                   ▲
                                                  o_t
```

**Équations complètes :**

| Composante | Formule | Rôle |
|------------|---------|------|
| Forget gate | f_t = σ(W_f·[h_{t-1}, x_t] + b_f) | Que garder de l'ancienne mémoire ? |
| Input gate  | i_t = σ(W_i·[h_{t-1}, x_t] + b_i) | Quelle portion de la mise à jour stocker ? |
| Cell gate   | g_t = tanh(W_g·[h_{t-1}, x_t] + b_g) | Quel contenu nouveau proposer ? |
| Cell update | **c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t** | Mise à jour de la mémoire long terme |
| Output gate | o_t = σ(W_o·[h_{t-1}, x_t] + b_o) | Que lire de la mémoire pour la sortie ? |
| Hidden state| **h_t = o_t ⊙ tanh(c_t)** | Sortie de la cellule |

Avec σ la sigmoïde et ⊙ le produit de Hadamard (élément par élément).

**Pourquoi le gradient ne disparaît plus ?** La dérivée de `c_t` par rapport à `c_{t-1}` est simplement `f_t` — un scalaire par dimension, pas une multiplication matricielle complète. Quand `f_t ≈ 1` (porte d'oubli ouverte), le gradient traverse le temps sans atténuation. C'est cette "autoroute des gradients" qui permet au LSTM d'apprendre des dépendances longue distance.

**Code PyTorch :**

```python
class SequenceModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_size, model_type="LSTM"):
        super(SequenceModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        if model_type == "RNN":
            self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
        elif model_type == "LSTM":
            self.rnn = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        elif model_type == "GRU":
            self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)

        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        x   = self.embedding(x)
        out, _ = self.rnn(x)
        # On prend la sortie du dernier token de la séquence
        return self.fc(out[:, -1, :])

lstm_model = SequenceModel(len(vocab_fr), 16, 32, len(vocab_en), "LSTM").to(device)
gru_model  = SequenceModel(len(vocab_fr), 16, 32, len(vocab_en), "GRU").to(device)
rnn_model  = SequenceModel(len(vocab_fr), 16, 32, len(vocab_en), "RNN").to(device)
```

Note PyTorch : pour le LSTM, `self.rnn(x)` retourne `(output, (h_n, c_n))` — un tuple dans un tuple. Pour RNN et GRU c'est `(output, h_n)`. D'où le `out, _` qui ignore l'état caché final ici.

### 5.3 Comparaison RNN / LSTM / GRU

| Critère | RNN | LSTM | GRU |
|---------|-----|------|-----|
| Mémoire long terme | Faible (vanishing gradient) | Excellente (cellule c_t séparée) | Bonne |
| Portes | Aucune | 4 : f, i, g, o | 3 : reset, update, new |
| Paramètres | W_h | 4 × W_h | 3 × W_h |
| Vitesse | Rapide | Plus lent | Intermédiaire |
| Séquences longues | Non | Oui | Oui |

Le **GRU** (Cho et al., 2014) fusionne les portes d'oubli et d'entrée en une seule porte de mise à jour et supprime la cellule `c_t` séparée. En pratique, GRU et LSTM donnent des performances similaires sur la plupart des tâches ; le GRU s'entraîne plus vite et demande moins de données.

### 5.4 Système Seq2Seq Encodeur-Décodeur

L'encodeur lit toute la phrase source et la comprime en un vecteur de contexte `(hidden, cell)`. Le décodeur prend ce vecteur comme état initial et génère la traduction mot par mot.

```python
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        _, (hidden, cell) = self.rnn(embedded)
        return hidden, cell   # vecteur de contexte — résumé de la phrase source


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden, cell):
        embedded = self.embedding(input)           # input : [batch, 1]
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell
```

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size     = src.shape[0]
        trg_len        = trg.shape[1]
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs      = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        hidden, cell = self.encoder(src)
        input        = trg[:, 0].unsqueeze(1)   # premier token : toujours <SOS>

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t, :]     = output
            teacher_force        = random.random() < teacher_forcing_ratio
            top1  = output.argmax(1)
            input = trg[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs
```

### 5.5 Teacher Forcing et gradient clipping

**Teacher forcing** : pendant l'entraînement, on donne parfois le vrai mot cible comme entrée du décodeur au pas suivant (au lieu de sa propre prédiction). Avec `teacher_forcing_ratio=0.5`, c'est 50% du temps le vrai mot, 50% la prédiction. Ça accélère la convergence, mais ça crée un *exposure bias* : à l'inférence, le modèle ne reçoit que ses propres prédictions et peut mal se comporter quand il fait une erreur et doit se corriger.

**Gradient clipping :**

```python
optimizer.zero_grad()

output      = model_seq2seq(input_data, target_data)
output_flat = output[:, 1:, :].reshape(-1, output.shape[-1])
trg_flat    = target_data[:, 1:].reshape(-1)

loss = criterion(output_flat, trg_flat)
loss.backward()

# Si ||grad||₂ > 1.0, on redimensionne tous les gradients proportionnellement
torch.nn.utils.clip_grad_norm_(model_seq2seq.parameters(), max_norm=1.0)

optimizer.step()
```

Cette opération ne change pas la direction de la descente, seulement la magnitude. Elle est indispensable pour les architectures Seq2Seq où l'explosion du gradient reste possible même avec le LSTM.

**Entraînement du LSTM seul :**

```python
criterion = nn.CrossEntropyLoss(ignore_index=vocab_en["<PAD>"])
optimizer = optim.Adam(lstm_model.parameters(), lr=0.001)

for epoch in range(30):
    lstm_model.train()
    optimizer.zero_grad()
    outputs = lstm_model(input_data)
    loss    = criterion(outputs, target_data[:, 1])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), max_norm=1.0)
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Époque {epoch+1}/30 | Loss : {loss.item():.4f}")
```

---

## 6. Sauvegarde des modèles

```python
# Sauvegarde — uniquement les poids (pas l'architecture)
torch.save(model_custom.state_dict(),   'meilleur_modele_wine.pth')
torch.save(model_cnn.state_dict(),      'lenet_fashion.pth')
torch.save(model_seq2seq.state_dict(),  'seq2seq_final.pth')
```

```python
# Rechargement — recréer l'architecture d'abord, puis charger les poids
model_reload = WineClassifierCustom(11, 64, 7)
model_reload.load_state_dict(
    torch.load('meilleur_modele_wine.pth', map_location='cpu')
)
model_reload.eval()
```

`map_location='cpu'` est utile quand on a entraîné sur GPU et qu'on recharge sur une machine sans GPU. Sans ça, PyTorch cherche le device CUDA et lève une erreur.

---

## 7. Discussion transversale

La question du cahier des charges demande pourquoi le même paradigme d'apprentissage supervisé doit être adapté différemment selon le type de données. Voici comment je comprends cette question.

**Ce qui est identique dans les trois parties :** le squelette est le même — définir un modèle, une loss, un optimiseur, faire `loss.backward()` puis `optimizer.step()`. Le mécanisme d'apprentissage ne change pas.

**Ce qui change, c'est la façon dont le modèle encode les hypothèses sur la structure des données.**

Le MLP n'encode aucune hypothèse structurelle. Il traite chaque feature de façon égale et indépendante. C'est son universalité (en théorie un MLP peut approximer n'importe quelle fonction avec assez de neurones) mais aussi sa limite : il doit apprendre les structures spatiales ou temporelles depuis zéro, ce qui demande beaucoup plus de données et de paramètres.

Le CNN encode l'hypothèse que les données visuelles ont une structure locale et que cette structure est invariante à la position. Cette hypothèse forte réduit drastiquement le nombre de paramètres utiles et améliore la généralisation avec peu de données d'entraînement.

Le LSTM encode l'hypothèse que les données ont un ordre et que les éléments passés influencent l'interprétation des éléments présents — mais que certaines informations sont plus importantes que d'autres sur le long terme. Le mécanisme de portes laisse le réseau décider lui-même quoi garder et quoi oublier, ce qui est exactement la compétence nécessaire pour comprendre une phrase longue.

**La limite commune :** toutes ces architectures supposent que les données d'entraînement et de test viennent de la même distribution. Si ce n'est pas le cas (domaine shift, données out-of-distribution), les performances chutent, quelle que soit la sophistication du modèle.

---

## 8. Conclusion

Ce projet m'a permis de comprendre quelque chose que les cours expliquent en abstrait mais que le code rend concret : les architectures de deep learning ne sont pas arbitraires. Chacune est une façon d'encoder des hypothèses *a priori* sur la structure des données dans la forme même du réseau.

Ce qui m'a le plus surprise dans ce projet, c'est le LSTM. Au départ j'avais du mal à voir pourquoi on avait besoin de deux états séparés (h et c). En lisant les équations en détail, j'ai compris que la cellule `c_t` joue le rôle d'une mémoire de travail que le réseau peut lire et modifier sélectivement via les portes, tandis que `h_t` est la représentation qu'il expose à l'extérieur. La séparation entre mémoire interne et sortie exposée est ce qui donne au LSTM sa capacité à maintenir un contexte sur de longues séquences.

L'autre chose retenue : la partie la plus difficile du deep learning n'est pas d'écrire le code du modèle, c'est de préparer correctement les données. La normalisation, le split stratifié, les tokens spéciaux, le padding — si on bâcle ces étapes, aucune architecture ne peut compenser.

---

*ELAIATI Kenza — 4IIR IA & Data Analysis — EMSI Casablanca — Année universitaire 2025–2026*