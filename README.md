# ConstrainedMath

ConstrainedMath vise à traduire un problème de maths rédigé en français en une équation à une inconnue. Le modèle propose l’équation. SymPy calcule ensuite la solution exacte.

> Un père a 42 ans et son fils a 12 ans. Dans combien d’années le père aura-t-il exactement le double de l’âge de son fils ?

$$42+x=2(12+x)$$

$$x=18$$

Ici, $x$ désigne le nombre d’années à attendre. La réponse seule ne suffit pas pour vérifier la mise en équation.

## Essayer sur CPU

Avec [uv](https://docs.astral.sh/uv/) depuis la racine du dépôt, sous Windows ou Linux x86-64, Python 3.11.

```sh
uv run --locked --no-default-groups python -m cm.equations
uv run --locked --no-default-groups python -m cm.equations "Un père a 42 ans et son fils a 12 ans. Dans combien d'années le père aura-t-il exactement le double de l'âge de son fils ?"
uv run --locked --no-default-groups python -m unittest discover -s tests
```

Sans adaptateur, la démo cherche la formulation la plus proche parmi 12 modèles de phrases et y remplace les nombres. Elle couvre les âges, les rectangles, les partages et les locations. Une formulation différente peut produire une erreur ou une équation plausible mais fausse.

## Préparer ses propres annotations

Créer un fichier UTF-8, par exemple `brevet.jsonl`, avec un objet JSON par ligne. Cette ligne illustre le format avec l’exemple des âges inventé pour le projet.

```json
{"group":"demo-ages-01","split":"train","question":"Un père a 42 ans et son fils a 12 ans. Dans combien d’années le père aura-t-il le double de l’âge de son fils ?","equation":"42+x=2*(12+x)","answer":18,"family":"ages","unknown":"années à attendre","source":"exemple personnel"}
```

| Champ | Contenu |
| --- | --- |
| `group` | Identifiant stable de l’exercice. Garder le même pour toutes ses variantes, par exemple `dnb-annee-centre-exercice`. |
| `split` | `train`, `validation` ou `test`. Réserver le test pour l’évaluation finale. |
| `question` | Énoncé autonome. Inclure les données indispensables d’une figure ou d’une question précédente. |
| `equation` | Égalité avant résolution, en texte brut. Utiliser `x` pour la quantité demandée et `+ - * / ( )` avec des entiers. |
| `answer` | Solution entière strictement positive, en nombre JSON. |
| `family`, `unknown`, `source` | Facultatifs. Indiquer le thème, la définition de x avec son unité et la provenance précise (URL, session, page et question). |

```sh
uv run --locked --no-default-groups python -m cm.equations.corpus brevet.jsonl
```

Le contrôle signale la ligne en erreur, les questions en double, les exercices et équations répartis entre plusieurs ensembles et les réponses incompatibles avec l’équation. Seul l’énoncé entre dans le prompt. Il faut relire les annotations pour juger de leur fidélité au texte.

Cette première version accepte une seule inconnue, une solution unique dans les entiers positifs et un degré maximal de deux après élimination des dénominateurs. Les valeurs interdites sont exclues. Les systèmes, les inéquations, les décimaux et les solutions négatives restent hors périmètre.

## Entraîner sur une A100

Le script attend un fichier personnel avec au moins deux exemples d’entraînement et un exemple de validation. Ces minima servent à exécuter le code. Pour comparer les méthodes, il faut un corpus plus varié. Aucun sujet du brevet ni poids entraîné sur ces sujets n’est inclus.

```sh
sbatch scripts/equations.sbatch brevet.jsonl 42
```

Lancer depuis la racine du dépôt avec uv, un pilote compatible CUDA 12.8 et un accès aux dépendances et aux poids, ou des caches déjà remplis. Adapter les paramètres Slurm au cluster. Le script demande une A100 et exécute trois entraînements puis évalue chacun sur la validation.

1. `sft` ajuste Qwen2.5-Math-7B-Instruct avec LoRA pendant deux époques. La perte porte sur l’équation et la fin de réponse.
2. `grpo` repart de cet adaptateur pour 96 étapes et récompense la solution correcte.
3. `adaptive` repart du même adaptateur pour 96 étapes. Les poids augmentent lorsque les taux observés sont sous les cibles et diminuent sinon, avec un plancher à zéro. Les cibles initiales sont 95 % d’équations valides, 90 % de solutions uniques et 85 % de structures conformes. Ce sont des paramètres expérimentaux.

Les adaptateurs et les rapports sont dans `outputs/equations/runs/<seed>/<stage>`. Utiliser une nouvelle graine ou un nouveau dossier pour un autre essai. Pour interroger un adaptateur sur GPU ou évaluer le jeu de test après avoir fixé le protocole, utiliser par exemple

```sh
uv run --locked python -m cm.equations --adapter outputs/equations/runs/42/sft "Un père a 42 ans et son fils a 12 ans. Dans combien d'années aura-t-il le double de son âge ?"
uv run --locked python -m cm.equations.evaluate --adapter outputs/equations/runs/42/sft --data brevet.jsonl --split test
```

Le test technique `uv run --locked python -m cm.equations.smoke` utilise le groupe de dépendances GPU mais force le calcul sur CPU. Il crée un Qwen miniature aléatoire, exécute deux étapes par méthode et recharge chaque adaptateur. Il vérifie le fonctionnement du code sans mesurer la qualité du modèle.

## Mesurer la mise en équation

Les rapports distinguent la validité, l’unicité, la solution correcte et la structure. La comparaison structurelle accepte l’inversion des membres et la permutation des opérandes de chaque addition ou multiplication. Elle distingue `x=18` de `42+x=2*(12+x)`. Une transformation mathématiquement légitime comme un développement peut donc être refusée.

```sh
uv run --locked --no-default-groups python -m cm.equations.evaluate
uv run --locked --no-default-groups python -m cm.equations.evaluate --split challenge
```

| Démo par similarité | Équation conforme | Solution correcte |
| --- | ---: | ---: |
| Validation synthétique, quatre formulations | 128/128 | 128/128 |
| Cas écrits à la main pour éprouver la démo | 3/12 | 3/12 |

Ces petits jeux servent au développement. Ils sont indépendants du corpus personnel et ne mesurent pas la performance sur le brevet.

L’[expérience initiale sur le budget de tokens](TOKEN_BUDGET.md) et ses résultats restent disponibles.
