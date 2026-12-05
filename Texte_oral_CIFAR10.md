# Projet CIFAR-10 — Texte de l'oral

CNN from scratch vs Transfer Learning · environ 9 à 10 minutes · 13 slides

| Personne | Slides | Thème | Durée |
|---|---|---|---|
| Personne 1 | 1 à 5 | Dataset, rappels, plan des entraînements | ~3 min |
| Personne 2 | 6 à 9 | MLP vs CNN, régularisation, transfer learning | ~3 min |
| Personne 3 | 10 à 13 | Classement, matrice de confusion, exemples, conclusion | ~3 min |

Conseils : ne pas lire mot à mot, montrer la courbe ou le chiffre dont on parle. Les questions sont
individuelles : chacun doit connaître tout le projet (voir la partie « Préparation aux questions »).

## Personne 1 — Dataset et méthode (slides 1 à 5)

### Slide 1 · Titre

Bonjour. Notre projet porte sur la classification d'images avec le dataset CIFAR-10. Nous avons comparé deux
approches : des réseaux convolutifs entraînés de zéro, et du transfer learning à partir d'un réseau
pré-entraîné sur ImageNet. Nous présentons cinq entraînements. Je présente le dataset et la méthode,
[Personne 2] les entraînements, et [Personne 3] les résultats.

### Slide 2 · Le dataset

CIFAR-10 contient 60 000 images couleur de 32 par 32 pixels, réparties en 10 classes. Chaque image représente
donc 3 072 valeurs. Les classes sont parfaitement équilibrées : 6 000 images par classe. Nous avons gardé le
test officiel de 10 000 images. Nous avons aussi retiré 5 000 images du train, de façon stratifiée, pour la
validation. Il reste 45 000 images pour apprendre. La validation sert à l'early stopping et à comparer les
modèles. Le test n'est utilisé qu'une seule fois, à la toute fin, pour avoir une estimation non biaisée.

### Slide 3 · Difficulté de la tâche

La tâche est plus difficile qu'elle n'en a l'air. Les images sont minuscules : à 32 par 32, on distingue mal
un chat d'un chien, ou une voiture d'un camion. Les objets varient beaucoup en pose, en taille et en
arrière-plan. Le hasard donne 10 % d'accuracy. Comme les classes sont équilibrées, l'accuracy est une métrique
adaptée. Nous calculons aussi le F1-score macro, pour vérifier qu'aucune classe n'est sacrifiée.

### Slide 4 · Comment un réseau apprend

Tous nos modèles sont entraînés de la même façon. Pour un mini-batch de 128 images, le réseau calcule ses
prédictions : c'est la propagation avant, avec une softmax en sortie qui donne 10 probabilités. On mesure
l'erreur avec la cross-entropy, c'est-à-dire moins le log de la probabilité donnée à la vraie classe. La
backpropagation calcule le gradient de cette loss par rapport à tous les poids, couche par couche, avec la
règle de dérivation en chaîne. L'optimiseur Adam fait ensuite un pas dans la direction opposée au gradient.
Un passage complet sur les 45 000 images, soit 352 mises à jour, est une époque. Après chaque époque, on
évalue sur la validation. On ne connaît pas le bon nombre d'époques à l'avance : on fixe donc un maximum de
200, et c'est l'early stopping qui arrête l'entraînement quand la val loss ne baisse plus.

### Slide 5 · Les 5 entraînements

Voici nos cinq entraînements. Chacun répond à une question précise. Le MLP est notre référence : un réseau
dense, comme au premier TP. Le CNN baseline teste l'apport des convolutions. Le CNN régularisé garde
exactement la même architecture et ajoute seulement de la régularisation, pour mesurer son effet seul. Les
deux derniers utilisent MobileNet pré-entraîné sur ImageNet : d'abord gelé, puis en fine-tuning. Pour 45 000
images, le MLP a 1,7 million de poids, environ 38 par image, ce qui favorise la mémorisation. Le CNN n'en a
que 0,36 million, grâce au partage des poids. En transfer learning, les poids viennent d'ImageNet : on
n'entraîne que la tête dans le modèle 4, puis la moitié supérieure du réseau dans le modèle 5. Je passe la
parole à [Personne 2].

## Personne 2 — Entraînements (slides 6 à 9)

### Slide 6 · MLP vs CNN baseline

En haut le MLP, en bas le CNN ; en bleu le train, en orange la validation. Le MLP plafonne vers 53 % en
validation : en aplatissant l'image, il perd la structure spatiale, et un pixel n'a plus de voisins. Le CNN,
avec près de 5 fois moins de paramètres, monte à 72,6 %. Mais regardez la loss : à partir de l'époque 7
environ, la train loss continue de baisser alors que la val loss ne baisse plus, puis remonte. C'est
l'overfitting : le réseau mémorise le jeu d'entraînement au lieu d'apprendre des règles générales. En fin
d'entraînement, on a 91 % d'accuracy en train contre 73 % en validation. L'early stopping a arrêté
l'entraînement à l'époque 20. Le checkpoint a gardé les poids de l'époque 12, celle où la val loss était la
plus petite.

### Slide 7 · CNN régularisé

Pour lutter contre l'overfitting, nous avons repris exactement le même CNN et ajouté quatre techniques vues
en cours : data augmentation, dropout, pénalité L2 et batch normalization, détaillées à gauche. Sur les
courbes, la val loss descend jusqu'au bout et reste sous la train loss : il n'y a plus d'overfitting.
Attention à la lecture : la courbe train est moins bonne que la validation parce que Keras la mesure avec le
dropout et l'augmentation actifs, donc sur une tâche plus difficile. L'entraînement dure plus longtemps, 70
époques au lieu de 20, mais le résultat est nettement meilleur : sur le test, l'accuracy passe de 72,0 % à
78,9 %, et la loss de 0,88 à 0,62. Un point important : notre première version avait trop de dropout, après
chaque bloc de convolution. Le réseau était alors en sous-apprentissage, avec 62 % en train, et ne faisait
pas mieux que le baseline. Nous avons réduit le dropout en regardant la validation. La régularisation doit
donc être dosée selon la capacité du réseau. Pour aller plus loin, il faudrait un réseau plus profond.
Plutôt que de l'entraîner de zéro, nous avons réutilisé un réseau profond déjà entraîné : c'est le transfer
learning.

### Slide 8 · Principe du transfer learning

MobileNet a été entraîné sur ImageNet : 1,2 million d'images et 1 000 classes. Ses convolutions détectent
des motifs génériques : bords, textures, formes. On les réutilise et on remplace seulement la couche de
sortie par une nouvelle tête pour nos 10 classes. Les images sont agrandies en 96 par 96, car MobileNet
divise la résolution par 32. Elles sont aussi normalisées entre moins 1 et 1, comme lors de son
entraînement. Dans le modèle 4, tout MobileNet est gelé : on n'entraîne que la tête, 264 970 poids. Comme la
sortie de MobileNet ne change jamais, on calcule les features une seule fois, et la tête s'entraîne en
quelques secondes. Dans le modèle 5, on part du modèle 4 et on dégèle la moitié supérieure de MobileNet, les
blocs 7 à 13 : ce sont les plus spécifiques à ImageNet, alors que les premiers blocs, qui détectent les
bords et les textures, restent gelés. On utilise un learning rate dix fois plus petit, pour ne pas détruire
ce qui a été appris.

### Slide 9 · Courbes du transfer learning

Avec la tête seule, on atteint 81,1 % en validation, contre 78,7 % pour notre meilleur CNN : les features
ImageNet sont donc utiles, même pour des images aussi petites. Le fine-tuning part de ce modèle : dès la
première époque il est à 82,4 %, puis il monte jusqu'à 89,6 %. L'early stopping l'arrête à l'époque 25 et
garde les poids de l'époque 19. Regardez l'écart entre les deux courbes : en fin d'entraînement, la train
loss continue de baisser alors que la val loss stagne, et on a 96 % en train contre 90 % en validation. Avec
3,2 millions de paramètres entraînables, le fine-tuning commence à sur-apprendre : c'est pour ça qu'on
utilise l'early stopping. Je laisse [Personne 3] présenter les résultats sur le test.

## Personne 3 — Résultats et conclusion (slides 10 à 13)

### Slide 10 · Classement sur le test

Voici le classement final, sur les 10 000 images de test, que nous n'avions jamais utilisées avant. Premier,
le fine-tuning avec 89,5 %. Deuxième, MobileNet gelé avec 81,1 %. Ensuite le CNN régularisé, 78,9 %, et le
CNN baseline, 72,0 %. Le MLP est dernier avec 52,9 %. Le F1 macro donne exactement le même classement :
aucune classe n'est donc sacrifiée. On gagne presque 37 points entre le MLP et le meilleur modèle. Les
scores de test sont proches de ceux de validation, ce qui confirme que la validation était une bonne
estimation.

### Slide 11 · Matrice de confusion

Voici la matrice de confusion du meilleur modèle. Chaque ligne est une vraie classe, chaque colonne la
classe prédite, en pourcentage. La diagonale est forte, mais les 1 054 erreurs ne sont pas réparties au
hasard. La confusion la plus fréquente est un chien prédit chat, 119 fois, puis un chat prédit chien, 98
fois. Vient ensuite un camion prédit automobile, 46 fois. Les classes les plus difficiles sont chat (79 %)
et chien (80 %) ; les plus faciles sont bateau et automobile, à 96 %. 86 % des erreurs restent à l'intérieur
d'un groupe : un animal pris pour un autre animal, un véhicule pour un autre véhicule. Le modèle a bien
appris les grandes catégories et hésite sur les détails fins, peu visibles à 32 pixels.

### Slide 12 · Exemples

En haut, des exemples bien classés tirés au hasard. En bas, les erreurs pour lesquelles le modèle était le
plus sûr de lui, à près de 100 %. On voit trois types d'erreurs :

- des labels douteux : la première image, étiquetée « chat », ressemble vraiment à une grenouille, et le
  modèle a probablement raison ;
- des images ambiguës : le pick-up étiqueté « camion » est classé automobile, et la frontière entre ces deux
  classes est floue même pour un humain ;
- un arrière-plan ou un point de vue trompeur : le chat devant un écran est classé camion, la grenouille sur
  un fond clair uni est classée avion, et le bateau vu du ciel est classé avion. Le modèle s'appuie sur le
  fond et sur la forme générale.

Enfin, une confiance de 100 % sur une erreur montre que le modèle est sur-confiant.

### Slide 13 · Conclusion

Pour conclure. Les convolutions sont bien adaptées aux images : elles ont moins de paramètres et donnent de
meilleurs résultats que le MLP. L'overfitting se voit sur les courbes, et la régularisation le supprime et
fait gagner 7 points, à condition de bien la doser. Le transfer learning donne les meilleurs résultats, car
il réutilise des features apprises sur plus d'un million d'images, et le fine-tuning apporte encore 8 points.
Pour chaque entraînement, nous avons appliqué les bonnes pratiques : early stopping, sauvegarde du meilleur
modèle, de l'historique et des hyperparamètres. Merci, nous sommes prêts pour vos questions.

## Préparation aux questions individuelles

Réponses courtes, à pouvoir dire en 20 à 40 secondes.

### Notions de base (CH1, CH2)

**Qu'est-ce qu'un réseau de neurones ?** Une fonction paramétrée h_θ(x) obtenue en empilant des couches.
Chaque neurone calcule une somme pondérée de ses entrées plus un biais, puis applique une activation non
linéaire : a = g(Wx + b). Les poids W et b sont appris.

**Pourquoi une activation non linéaire ?** Sans elle, une composition de couches linéaires reste linéaire
(W3·W2·W1·x = W̃x) : le réseau profond s'effondrerait en un seul modèle linéaire. On utilise ReLU dans les
couches cachées.

**Pourquoi softmax en sortie ?** Elle transforme 10 scores en 10 probabilités positives qui somment à 1. On
prédit la classe de plus grande probabilité.

**Quelle loss et pourquoi ?** La cross-entropy : L = −log(p de la vraie classe). Elle pénalise fortement une
prédiction confiante et fausse. « sparse » : les labels sont des entiers (0 à 9) et non des vecteurs one-hot.

**Comment entraîne-t-on le réseau ?** On minimise la loss moyenne par descente de gradient :
θ ← θ − η∇L(θ). Le gradient est calculé par backpropagation.

**Qu'est-ce que la backpropagation ?** La règle de dérivation en chaîne appliquée couche par couche, de la
sortie vers l'entrée. Le delta d'une couche se calcule à partir de celui de la couche suivante :
δ(l) = (W(l+1))ᵀ δ(l+1) ⊙ g'(z(l)).

**Époque, batch, itération ?** Une époque = un passage sur les 45 000 images. Avec un batch de 128, elle
compte 352 itérations (mises à jour des poids).

**Pourquoi des mini-batches ?** Le gradient sur tout le dataset est coûteux. Un mini-batch donne une
estimation bruitée mais rapide ; ce bruit aide aussi à sortir des minima peu profonds.

**Le learning rate ?** La taille du pas. Trop petit : convergence lente. Trop grand : oscillations ou
divergence. Nous utilisons Adam avec η = 1e-3, divisé par 2 quand la val loss stagne (ReduceLROnPlateau).

**Pourquoi Adam ?** Il combine le momentum (moyenne des gradients passés, qui lisse la trajectoire) et
RMSProp (un pas adapté à chaque paramètre). Bon choix par défaut, peu de réglage.

### Overfitting et régularisation (CH3)

**Qu'est-ce que l'overfitting ?** Le modèle mémorise le jeu d'entraînement, bruit compris. Symptôme : la
train loss continue de baisser alors que la val loss remonte.

**Pourquoi train / validation / test ?** Train : apprendre les poids. Validation : early stopping et choix
des modèles. Test : estimation non biaisée, utilisée une seule fois. Choisir sur le test donnerait un score
optimiste.

**Early stopping ?** On surveille la val loss et on s'arrête après « patience » époques sans amélioration,
puis on garde les meilleurs poids. Maximum d'époques très grand (200) car le bon nombre est inconnu à
l'avance.

**Dropout ?** Pendant l'entraînement, chaque neurone est mis à zéro avec une probabilité p : le réseau ne
peut pas dépendre d'un neurone précis, cela revient à moyenner de nombreux sous-réseaux. Désactivé au test
(inverted dropout : ×1/(1−p) à l'entraînement). Dans notre CNN régularisé : 0,2 après le dernier bloc de
convolution et 0,4 avant la couche de sortie.

**Pourquoi avoir réduit le dropout ?** La première version (0,2 / 0,3 / 0,4 après chaque bloc, puis 0,5)
était en sous-apprentissage : 62 % en train, 72,7 % en validation, pas mieux que le baseline. Trop de
régularisation pour un petit réseau de 0,36 M de paramètres. Avec moins de dropout : 78,7 % en validation.
Le choix a été fait sur la validation, jamais sur le test.

**L2 / weight decay ?** On ajoute λ‖w‖² à la loss : chaque mise à jour rétrécit les poids. Des poids petits
donnent une fonction plus lisse. On ne régularise pas les biais.

**Data augmentation ?** Transformations qui ne changent pas le label : flip horizontal et décalage aléatoire
de ±3 pixels (environ 10 % de l'image). Le modèle apprend l'invariance. Pas de flip vertical : un bateau à
l'envers n'existe pas dans le test.

**Batch Normalization ?** Normalise les activations de chaque mini-batch (moyenne 0, variance 1) puis
applique une échelle et un décalage appris. Stabilise et accélère l'entraînement, léger effet régularisant.

**Pourquoi train accuracy < val accuracy (CNN régularisé) ?** Keras mesure la train accuracy avec dropout et
augmentation actifs, donc sur une tâche plus difficile. La validation se fait sans eux.

### CNN (CH4)

**Pourquoi un CNN plutôt qu'un MLP ?** Connexions locales, poids partagés (le même filtre glisse sur toute
l'image), donc invariance à la translation et beaucoup moins de paramètres : 896 pour notre 1re convolution
contre 1,57 M pour la 1re couche du MLP.

**Paramètres d'une convolution ?** (F × F × C_in + 1) × K. Ex. Conv(64, 3×3) après 32 canaux :
(3×3×32 + 1) × 64 = 18 496.

**Taille de sortie ?** (N − F + 2P) / S + 1. Avec padding « same », stride 1, F = 3 (P = 1) : 32 → 32.

**Rôle du max pooling ?** Garde le maximum de chaque fenêtre 2×2 : résolution divisée par 2
(32 → 16 → 8 → 4), moins de calcul, petite invariance aux translations. Aucun paramètre.

**D'où viennent la plupart des paramètres du CNN ?** De la couche dense après le Flatten : 4×4×128 = 2 048
entrées × 128 neurones = 262 272 poids, environ 74 % du réseau.

### Transfer learning

**Principe ?** Réutiliser un réseau entraîné sur un grand dataset (ImageNet, 1,2 M images) : ses premières
couches détectent des motifs génériques utiles pour d'autres tâches.

**Feature extraction vs fine-tuning ?** Feature extraction : backbone gelé, on n'entraîne qu'une nouvelle
tête. Fine-tuning : on dégèle aussi une partie du backbone, avec un petit learning rate.

**Quelles couches sont dégelées ?** Les blocs 7 à 13 de MobileNet (couches conv_dw_7 à conv_pw_13), soit la
moitié supérieure : 2,9 M de poids, plus la tête, 3,19 M entraînables au total. Les blocs 1 à 6 restent
gelés : ils détectent des motifs génériques (bords, couleurs, textures) valables pour toutes les images.

**Pourquoi entraîner la tête avant le fine-tuning ?** Une tête aléatoire produit de grands gradients
aléatoires qui détruiraient les features pré-apprises. On part donc du modèle 4.

**Pourquoi un learning rate 10× plus petit ?** Pour ne modifier les poids pré-entraînés que légèrement.

**Pourquoi 96×96 ?** MobileNet divise la résolution par 32 : à 32×32 il ne resterait qu'un pixel. Ses filtres
ont aussi été appris sur des objets plus grands.

**Pourquoi MobileNet ?** 3,2 M de paramètres et des convolutions depthwise separable très économes : rapide
à entraîner. Un ResNet50 (23 M) aurait été beaucoup plus lent.

**Pourquoi pré-calculer les features (modèle 4) ?** Le backbone est gelé, donc sa sortie ne change jamais :
on la calcule une fois et la tête s'entraîne en quelques secondes.

**Pourquoi garder les BatchNorm gelées ?** Avec nos batches, leurs statistiques changeraient brutalement et
perturberaient les features : on garde celles d'ImageNet.

**Le fine-tuning sur-apprend-il ?** Un peu : à la meilleure époque, 95,6 % en train contre 89,6 % en
validation, et la val loss stagne après l'époque 19 alors que la train loss baisse encore. L'early stopping
(patience 6) arrête à l'époque 25 et on garde les poids de l'époque 19.

### Questions sur le code

**Où est la normalisation des pixels ?** Dans chaque modèle : Rescaling(1/255) pour les modèles from scratch,
Rescaling(1/127.5, offset=−1) pour MobileNet. Les modèles sauvegardés prennent donc des images brutes.

**Que fait la couche RandomShift ?** C'est notre couche d'augmentation : elle ajoute 3 pixels de zéros autour
de l'image puis découpe une fenêtre 32×32 à une position aléatoire, ce qui décale l'image de ±3 pixels. Le
décalage est le même pour toutes les images d'un mini-batch et change à chaque batch. Elle ne fait rien à
l'inférence. Nous l'avons écrite car la couche RandomTranslation de Keras rendait chaque époque environ 10
fois plus lente sur notre GPU.

**Que font les callbacks ?** EarlyStopping arrête l'entraînement, ModelCheckpoint sauvegarde le meilleur
modèle (val loss minimale), CSVLogger enregistre l'historique, ReduceLROnPlateau divise le learning rate
par 2.

**Comment est fait le split validation ?** train_test_split stratifié de 5 000 images sur les 50 000 du
train officiel, graine fixe 42.

**Que contient le JSON de configuration ?** Hyperparamètres, nombre de paramètres, époque optimale, durée et
résumé de l'architecture.

**Pourquoi l'accuracy ?** Les classes sont parfaitement équilibrées (1 000 images par classe en test). Le F1
macro vérifie qu'aucune classe n'est sacrifiée.

**Quelle bibliothèque ?** Keras 3. Les entraînements 1, 2 et 4 ont tourné avec le backend TensorFlow sur CPU,
les entraînements 3 et 5 avec le backend PyTorch sur GPU. Le code du notebook est le même dans les deux cas.
