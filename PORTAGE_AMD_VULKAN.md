# Extensa sur AMD avec Vulkan

**Point d’avancement du 23 décembre 2026 · Windows x64 · Radeon RX 7800 XT**

Le programme autonome `extensa-vulkan-test.exe` exécute sur la Radeon les projections denses, le routage des experts, les experts NVFP4, la normalisation, l’attention causale et Gated DeltaNet, ainsi que des **couches Qwen4 complètes** (hyperconnexions, flux résiduels, GDN ou QSA, MoE, expert partagé, PLE). **Les huit scénarios ont réussi sans CUDA**, avec la validation Vulkan et la vérification des synchronisations activées.

**Les commandes `extensa generate` et `extensa serve` fonctionnent sur la Radeon**, avec le vrai tokenizer, avec 32 768 tokens par défaut pour toute la conversation (option `--ctx`, 262 144 au plus). Les commandes `dump-logits` et `inspect`, les images et LoRA demandent encore le moteur CUDA.

## Point de départ

- Dépôt cloné depuis [dialectmaterial/extensa](https://github.com/dialectmaterial/extensa).
- Branche `main`, [révision de départ 57b993a](https://github.com/dialectmaterial/extensa/commit/57b993a5b4b7be245a5a5cade3a69efb6216f91f). Les changements décrits ici sont locaux et ne figurent pas dans cette révision. Aucun commit ni envoi sur GitHub effectué pour ce portage.
- Cible choisie pour cette machine, **Vulkan sur la RX 7800 XT sans CUDA**. Le modèle visé est Qwen4-35B-A3B-NVFP4 au format safetensors d’origine.
- Le dépôt proposait déjà un coprocesseur Vulkan expérimental pour confier certains experts à un GPU intégré. Nous avons étendu ce code au GPU dédié et créé une cible de test indépendante du moteur CUDA. Le mode intégré reste le mode par défaut de l’API existante.

## Reprendre rapidement sous Windows

### Utiliser la fenêtre de lancement

Double-cliquer sur `build\ExtensaLauncher.exe`, puis sur « Démarrer le moteur ». Quand l’état passe à « Prêt », écrire dans la page Discussion : Entrée envoie, Maj+Entrée va à la ligne.

- La page Réglages explique chaque option. Les réglages « Réponses » s’appliquent à la question suivante, ceux de « Moteur » au prochain démarrage.
- Fermer la fenêtre arrête aussi le moteur et libère la VRAM.
- La discussion n’est pas enregistrée sur le disque.
- La page Aide décrit les états du moteur et les pannes courantes. Le Journal affiche ses messages.
- Le thème est sombre par défaut. Le bouton en bas à gauche passe au thème clair.

### Poser une question au modèle

Depuis la racine du dépôt, dans PowerShell :

```powershell
.\build\extensa.exe generate C:\Models\Qwen4-35B-A3B-NVFP4 --prompt "Pourquoi le ciel est-il bleu ?" --max-tokens 500
```

Ajouter `--effort off` pour une réponse directe, sans raisonnement affiché, et `--temp 0.7` pour des réponses variées. `--prompt-file` lit la question dans un fichier UTF-8. `--expert-slots N` réduit la VRAM occupée (1,69 Mio par emplacement) si le chargement échoue. `extensa.exe --help` donne la liste complète. Le texte va sur la sortie standard, les mesures sur la sortie d’erreur.

### Tenir une conversation

Lancer le serveur dans une première fenêtre PowerShell. Il garde le modèle en VRAM jusqu’à `Ctrl+C`.

```powershell
.\build\extensa.exe serve C:\Models\Qwen4-35B-A3B-NVFP4 --idle-sleep 600
```

Dans une seconde fenêtre, coller ce bloc. Une question vide termine la conversation.

```powershell
$messages = @()
while ($question = Read-Host "Vous") {
    $messages += @{ role = "user"; content = $question }
    $json = @{ messages = $messages; max_tokens = 1000 } | ConvertTo-Json -Depth 5
    $corps = [Text.Encoding]::UTF8.GetBytes($json)
    $reponse = Invoke-WebRequest http://127.0.0.1:8087/v1/chat/completions -UseBasicParsing -Method Post -ContentType "application/json" -Body $corps
    $texte = ([Text.Encoding]::UTF8.GetString($reponse.RawContentStream.ToArray()) | ConvertFrom-Json).choices[0].message.content
    $messages += @{ role = "assistant"; content = $texte }
    $texte
}
```

Une interface compatible OpenAI peut aussi utiliser l’adresse `http://127.0.0.1:8087/v1`. Une page web ouverte dans un navigateur demande en plus `--cors-origin <adresse de la page>`. `--idle-sleep 600` libère la VRAM après dix minutes sans question. Le modèle se recharge alors à la question suivante.

### Exécuter les tests déjà compilés

Depuis la racine du dépôt, dans PowerShell, la première commande lance la suite complète sur données synthétiques. Les quatre autres isolent les tests d’attention, de Gated DeltaNet, des couches complètes et du cache d’experts.

```powershell
.\build\extensa-vulkan-test.exe
.\build\extensa-vulkan-test.exe --attention
.\build\extensa-vulkan-test.exe --gdn
.\build\extensa-vulkan-test.exe --layer
.\build\extensa-vulkan-test.exe --cache
```

La première ligne doit identifier la carte utilisée. Sur cette machine, elle indique `AMD  Radeon RX 7800 XT` et `sg=32req`. Le programme sélectionne le premier GPU dédié compatible. Le code de sortie vaut `0` en cas de succès, `1` en cas d’échec et `2` pour une syntaxe invalide.

### Recompiler

Ouvrir **Developer PowerShell for VS 2022** en x64 à la racine du dépôt. L’environnement utilisé comprend MSVC 14.44, Python 3.12.10 et Ninja 1.13.2. Le chemin Python ci-dessous correspond à l’installation locale. Sur une autre machine, adapter ce chemin à l’interpréteur installé.

```powershell
$python = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
& $python configure.py --vulkan-test-only
ninja
.\build\extensa-vulkan-test.exe
```

Ces commandes construisent les tests seuls. Pour construire aussi `extensa.exe`, remplacer la configuration par la ligne suivante.

```powershell
& $python configure.py --vulkan --pcre2-dir C:\pcre2
```

Le tokenizer utilise PCRE2. La version 10.50 officielle, dont l’empreinte a été vérifiée, est compilée en bibliothèque statique dans `C:\pcre2` avec Unicode, JIT et le runtime `/MT` (`-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`). Une installation vcpkg `pcre2:x64-windows-static` convient aussi.

Les options `--vulkan` et `--vulkan-test-only` génèrent un `build.ninja` sans CUDA. Pour conserver un autre fichier de compilation, ajouter `--out build-vulkan.ninja` à la commande de configuration et utiliser `ninja -f build-vulkan.ninja`. L’option historique `--enable-vk-igpu` sert au coprocesseur du moteur CUDA.

Le programme charge Vulkan dynamiquement. Python intervient pendant la configuration et la reconstruction des shaders. L’exécution utilise le pilote Vulkan et les shaders embarqués. La vérification avec `dumpbin /dependents build\extensa-vulkan-test.exe` a relevé uniquement `KERNEL32.dll` comme dépendance directe.

### Modifier les shaders

Le SDK Vulkan 1.4.363.0 a servi à la compilation et à la validation des shaders. Il est facultatif pour construire le programme avec les shaders déjà embarqués. Après modification du GLSL, dans la même console avec `glslc` et `spirv-val` dans le `PATH`, exécuter les commandes suivantes.

```powershell
& $python scripts/build_vk_router.py
ninja
.\build\extensa-vulkan-test.exe
```

Le script compile les shaders pour Vulkan 1.3, valide le SPIR-V, puis régénère deux en-têtes : [vk_router_spv.hpp](src/ops/vk_router_spv.hpp) pour les tests de composants et [vk_layers_spv.hpp](src/models/qwen4_moe/vk_layers_spv.hpp) pour les couches. Le second utilise les mêmes sources compilées avec `-DVK_LAYER`, qui remplace les descripteurs par des adresses de tampons. Modifier les sources GLSL et conserver les en-têtes régénérés avec elles.

## Travaux réalisés

### 1. Prise en charge du GPU dédié

- Ajout de `Device::Discrete` dans `VkIgpuNvfp4`. La sélection vérifie Vulkan 1.3, les calculs FP16, INT16 et INT64, l’adressage des tampons par le GPU et les opérations arithmétiques et d’échange en sous-groupes de 32 voies. Le pilote de la Radeon accepte la demande explicite de 32 voies.
- Le mode intégré conserve l’importation de la mémoire hôte. Le mode dédié copie les experts sélectionnés dans un tampon accessible au GPU. Les matrices, les sorties, le cache d’attention et les états récurrents disposent de tampons préalloués.
- Les commandes Vulkan sont enregistrées à l’avance. Des barrières synchronisent les écritures et lectures entre shaders. Les appels vérifient les dimensions, les indices et les limites des tampons avant le lancement.
- Les règles de compilation autonome existent pour Windows et Linux. Les essais matériels consignés ici ont été réalisés sous Windows uniquement.

### 2. Projections BF16 et quantification Q6

- Chargement d’une matrice BF16, produit matrice-vecteur par lots, conversion sur GPU au format Extensa `Q6Block1024`, puis produit directement à partir des poids Q6. Les deux représentations restent réutilisables jusqu’au chargement suivant.
- Vérification du format binaire, notamment d’une ligne nulle et des codes d’échelle de 0 à 120. Le CPU décode les mêmes blocs pour vérifier le calcul GPU.
- Une tuile BF16 contient au plus 8 192 lignes, 8 192 colonnes et 32 Mio au total. Le BF16 demande un nombre pair de colonnes, le Q6 un multiple de 1 024. Le test `--q6` a lu une matrice de 8 209 × 2 048 en deux tuiles de 8 192 et 17 lignes.
- Les tests lisent directement les tenseurs safetensors. La conversion Q6 se fait en mémoire, sans conversion préalable du modèle sur disque.

### 3. Routage MoE et experts NVFP4

- Le GPU calcule 256 scores par token en BF16 ou Q6, retient les huit meilleurs experts et normalise leurs poids par softmax. En cas d’égalité, le plus petit identifiant gagne.
- Le CPU regroupe les sélections et évite de transférer plusieurs fois le même expert dans un groupe. Le GPU exécute les projections `gate` et `up`, l’activation SiLU et la projection `down` pondérée. Les échelles brutes UE4M3 sont conservées.
- Un lot contient de 1 à 16 tokens. La branche routée le découpe par groupes de huit, soit jusqu’à 64 experts distincts par groupe et 128 couples token-expert sur 16 tokens.
- Vérification des identifiants, des poids, du découpage des lots et du rejet des métadonnées invalides. L’expert partagé est traité dans la couche complète (section 6).

### 4. RMSNorm et attention causale QSA

- RMSNorm traite jusqu’à quatre flux de largeur 2 048. La partie dense de QSA combine la normalisation des requêtes et des clés, RoPE sur 64 dimensions sur 256, puis l’attention causale avec 16 têtes de requêtes et deux têtes de clés et valeurs.
- Le GPU conserve les clés et valeurs en INT8, avec une échelle FP16 par groupe de 64 valeurs. Les dix couches QSA disposent de caches indépendants. Une reprise à une position antérieure remplace la fin de la séquence.
- Ce test isolé couvre les positions 0 à 2 047 : dernière fenêtre, refus du dépassement et réinitialisation. Au-delà, l’attention passe par l’indexation de la section 11.
- Le test de la couche 3 enchaîne les projections Q6 de Q, K et V, l’attention INT8 et la projection de sortie Q6. La référence CPU utilise un softmax en deux passes. Les paramètres du test sont `epsilon = 1e-6` et `theta = 1e7`.

### 5. Gated DeltaNet (GDN)

- Le test de la couche 0 enchaîne les projections Q6 de QKV et Z, les projections BF16 de A et B, le calcul GDN et la projection de sortie Q6. Les poids sont lus sous `model.language_model.layers.0.linear_attn.`. Le chargement transforme `A_log` en `-exp(A_log)`.
- Trois shaders exécutent la préparation, la récurrence et la sortie. La préparation applique une convolution causale à quatre coefficients, SiLU, la normalisation L2 de Q et K et le calcul des facteurs de décroissance et de mise à jour. La sortie applique RMSNorm, le gain et la porte sigmoïde de Z.
- Chaque couche possède son historique de trois tokens et un état récurrent de 32 × 128 × 128 valeurs. Le calcul reste en FP32 pendant une fenêtre de 1 à 16 tokens. L’état est arrondi en FP16 à la validation de la fenêtre. Un utilitaire GLSL partagé avec QSA assure l’arrondi au plus proche avec départage au pair.
- La position zéro redémarre la séquence. Les fenêtres suivantes doivent commencer à la longueur validée. Avec `commit=false`, une prévisualisation laisse intacts l’état et l’historique. Une reprise arbitraire au milieu de l’historique GDN est refusée.
- La référence CPU en double précision reproduit les arrondis aux frontières des fenêtres. La même séquence de 21 tokens a été traitée en deux fenêtres de 16 puis 5 tokens, puis token par token. Les tests vérifient également les 30 états indépendants, une entrée nulle, les prévisualisations, les remises à zéro et les requêtes invalides.

### 6. Couche Qwen4 complète

- La classe `VkLayers` enchaîne PLE (couche 1), lecture des hyperconnexions, GDN ou QSA, écriture résiduelle, seconde lecture, routeur, experts, expert partagé et seconde écriture. Poids, états et activations restent en VRAM. Seuls le résidu d’entrée et de sortie, l’embedding PLE et les traces de test transitent par la mémoire hôte.
- Des couches consécutives dont les 256 experts sont résidents s’exécutent en **une seule soumission**. Un shader construit le plan des experts à partir des routes, sans retour au CPU.
- Les experts sans copie permanente passent par le cache décrit en section 7. La couche est alors coupée après le routeur, le temps que le CPU lise les routes.
- Matrices en Q6 : projections GDN QKV, Z et sortie, projections QSA, descente des hyperconnexions, clé et valeur PLE. Les autres restent en BF16, dont l’expert partagé, plus volumineux que dans le moteur CUDA. Les poids viennent directement des safetensors.
- Une fenêtre contient 1 à 2 048 tokens (section 12) et commence à zéro ou à la longueur déjà traitée. La longueur maximale se choisit au chargement (section 11). Après l’échec d’une soumission, les couches concernées n’acceptent plus que la position zéro.
- La référence CPU, écrite séparément en double précision, reprend les poids Q6 décodés. Seuls les experts NVFP4 passent par la référence scalaire existante. Le test couvre les couches 1 (PLE et GDN), 2 (GDN) et 3 (QSA). Chaque couche reçoit le résidu calculé par le GPU pour la précédente. Une première version comparait la chaîne entière à une référence indépendante : l’écart accumulé suffisait à inverser deux experts de scores presque égaux.
- La chaîne des trois couches donne un résultat identique au bit près en une soumission, couche par couche, et avec la moitié des experts de la couche 3 en mémoire hôte.

### 7. Cache d’experts en VRAM

- `init_expert_cache(n)` réserve `n` emplacements de 1,69 Mio en VRAM, communs à toutes les couches. Le minimum est de 256, soit tous les experts d’une couche.
- `set_expert_files` associe une couche aux fichiers safetensors d’origine, sans conversion. Sur un défaut, les six tableaux de l’expert sont lus par le lecteur asynchrone du dépôt (`IoUringStore`), puis copiés en VRAM. `set_host_expert` fournit un expert depuis la mémoire hôte.
- Les lectures passent par le cache de fichiers de Windows, qui sert de second niveau dans la RAM libre. Dans un essai de lecture isolé, elles n’étaient pas plus lentes que des lectures directes.
- L’expert évincé est le moins utile selon un compteur d’usage multiplié par 0,96 à chaque token, valeur reprise du moteur CUDA et adaptée aux longues fenêtres (section 12). À égalité, le plus petit identifiant sort. Les experts de la fenêtre en cours sont protégés.
- Après un échec, le cache est vidé et les couches concernées repartent de la position zéro. Une lecture que Windows refuse faute de ressources est relancée. Un essai ponctuel, hors des tests livrés, a simulé une centaine de refus sans changer les résultats.
- Le test synthétique compare les sorties au bit près avec une couche entièrement résidente. Il vérifie aussi le nombre exact de défauts avec un modèle indépendant de l’éviction : 6 631 défauts pour 11 626 recherches, avec deux couches et 256 emplacements.

Mesures sur les vraies couches 0 à 4 (1 280 experts), 96 tokens un par un, sans validation Vulkan :

| Situation | Temps par couche et par token | Experts trouvés en VRAM | Lecture par défaut |
|---|---|---|---|
| Tous les experts résidents | 0,36 à 0,41 ms | 100 % | aucune |
| Cache de 1 280, déjà rempli | 0,42 ms | 100 % | aucune |
| Cache de 512, SSD SATA (E:), premier passage | 9,5 ms | 54,6 % | 2,31 ms |
| Cache de 512, SSD NVMe (C:), premier passage | 2,9 ms | 54,6 % | 0,50 ms |
| Cache de 512, second passage, fichiers en RAM | 1,9 à 2,3 ms | 61,4 % | 0,29 à 0,40 ms |

Les premiers passages ne sont pas garantis à froid, car Windows pouvait déjà détenir une partie du fichier. **Les taux de réussite ne prédisent pas ceux d’un vrai texte** : les activations sont synthétiques et la capacité diffère.

### 8. Modèle complet

- `VkModel` va des identifiants de tokens aux logits : embedding, table n-gram de PLE lue ligne par ligne sur le SSD, 40 couches, mélangeur final et `lm_head` en Q6. Une seule séquence à la fois.
- Le modèle complet (46,9 Go) est dans `C:\Models\Qwen4-35B-A3B-NVFP4`, révision `b5e5f10`. Les 27 fichiers utiles ont une empreinte conforme. Les scripts Python du dépôt Hugging Face n’ont pas été téléchargés.
- L’option `--model <répertoire> <fichier> <emplacements> [n]` lit un fichier d’identifiants séparés par des espaces, calcule la perte sur le token suivant, puis génère `n` tokens en prenant toujours le plus probable. Les identifiants ont été produits par un script Python temporaire, hors du dépôt, dont le découpage approche celui du tokenizer officiel.
- À la question « Explique en deux phrases pourquoi le ciel est bleu », le modèle raisonne, puis répond correctement en français par la diffusion de Rayleigh et s’arrête de lui-même.

| Texte, 1 024 tokens, 6 000 emplacements | Perplexité | Bon token en premier | Experts trouvés en VRAM, tokens 769 à 1 024 |
|---|---|---|---|
| Anglais (`docs/HISTORY.md`) | 12,4 | 48,3 % | 96,3 % |
| C++ (`radix_prefix_cache.cpp`) | 2,9 | 76,0 % | 92,7 % |
| Français (ce document) | 7,7 | 56,2 % | 95,8 % |

| Vitesse observée | Temps par token |
|---|---|
| Lecture d’un long texte | voir la section 12 |
| Génération de la réponse, 6 500 emplacements | 30 ms, soit environ 33 tokens/s |

- Ces perplexités datent des fenêtres de 16. La perte est identique avec 4 000 et 6 000 emplacements. Entre les fenêtres de 16 et le token par token, elle diffère de 0,012 au plus sur 256 tokens.
- 6 500 emplacements occupent 13,0 Gio de VRAM. Avec 7 000, l’allocation échoue et l’erreur est signalée.
- Ces perplexités sont plausibles, mais **aucune référence du même modèle n’a été calculée** pour les comparer. La fidélité au sens du dépôt (divergence KL) reste à mesurer.

### 9. Commande `generate`

- [main_vulkan.cpp](src/main_vulkan.cpp) fournit `generate` et `tokenize` dans un exécutable `extensa.exe` sans CUDA. Une option réservée au moteur CUDA (`--image`, `--lora`…) est refusée avec un message.
- L’échantillonnage suit celui du moteur CUDA : pénalité de répétition, puis token le plus probable ou tirage avec température, `top-k` et `top-p`. Le tirage dépend de la graine et de la position. Il se fait sur le CPU.
- Sans `--expert-slots`, le nombre d’emplacements vient de la taille de la VRAM, avec environ 3 Gio laissés aux autres programmes : 6 125 emplacements et 12,8 Gio sur cette carte avec le contexte par défaut.

| Contrôle | Résultat |
|---|---|
| Tokenizer comparé au script Python, sur 4 fichiers (texte multilingue, emoji, C++, Markdown) | 17 411 identifiants, tous identiques |
| Échantillonnage, 40 000 tirages comparés aux probabilités exactes | PASS |
| Même graine avec 6 339 et 3 000 emplacements | Texte identique |
| Question de 2 044 tokens | 4 tokens générés, arrêt à la limite |
| Question trop longue, options invalides, modèle absent | Refus avec un message et un code de sortie non nul |

| Mesure avec 6 339 emplacements | Résultat |
|---|---|
| Chargement | 4,5 s, fichiers déjà en partie en mémoire |
| Lecture d’une question de 45 tokens, cache d’experts vide | 3,0 s |
| Génération de 300 tokens, sans puis avec température | 34,5 et 33,4 tokens/s |
| Génération de 27 tokens, sans puis avec température | 19,4 et 20,9 tokens/s |

Le cache d’experts est vide à chaque lancement, d’où des réponses courtes plus lentes. Chaque commande traite une seule question, sans mémoire de la précédente.

### 10. Commande `serve`

- [vk_engine.cpp](src/models/qwen4_moe/vk_engine.cpp) relie le modèle Vulkan au serveur HTTP existant, dont le code est inchangé : API OpenAI et Anthropic, flux, outils et JSON imposé. Le serveur traite une requête à la fois et met les autres en attente.
- Il écoute sur `127.0.0.1` seulement. `--host` et `--api-key-file` ne sont pas proposés dans cette version.
- L’état récurrent de GDN ne permet pas de revenir en arrière, alors que le raisonnement disparaît de l’historique à chaque tour. Six instantanés de cet état (33,1 Mio chacun, en VRAM) permettent de reprendre au plus long préfixe déjà lu. Le cache d’attention, bien plus gros, n’est pas copié à chaque fois (section 11).
- Après une réponse avec raisonnement, le serveur prépare l’historique sans ce raisonnement pendant qu’il attend la question suivante.
- Seul [engine_iface.hpp](include/extensa/server/engine_iface.hpp) change dans le code partagé avec CUDA : l’état de santé et la spéculation deviennent facultatifs pour un moteur.

| Contrôle | Résultat |
|---|---|
| État restauré après un autre texte, 200 et 512 tokens | Logits identiques au bit près, 0,4 à 0,6 ms par copie |
| Conversation de trois tours, avec et sans raisonnement | Le prénom et le chat sont retrouvés. Au troisième tour, 146 et 150 tokens repris sur 165 et 172 |
| Réponse en flux et en bloc | Texte identique |
| Interruption du client, puis nouvelle question | Réponse correcte |
| JSON imposé, outil libre ou obligatoire, API Anthropic, cinq requêtes simultanées | Réponses correctes |
| Conversation trop longue, requête invalide, image | Erreur 400 avec un message |
| Mise en veille | VRAM de 12,9 à 0 Gio, puis rechargement en 4,6 s |
| Arrêt | Code 0 |

Avec 6 148 emplacements, les réponses vont de 22 à 43 tokens/s dans cette conversation. Quand elle atteint la limite de `--ctx`, le serveur refuse la question : il faut en commencer une nouvelle.

### 11. Contextes de plus de 2 048 tokens

- Le modèle limite chaque token à 2 048 positions d’attention. Au-delà, un petit index choisit lesquelles : une clé moyenne par bloc de quatre tokens, quatre requêtes par token, et les blocs aux meilleurs scores. Les tokens du dernier bloc incomplet sont toujours gardés. Jusqu’à 2 048 tokens, l’attention voit tout, comme avant.
- Trois shaders reprennent les règles du moteur CUDA : `qsa_index.comp` (clés et requêtes), `qsa_score.comp` (scores) et `qsa_select.comp` (sélection exacte, le bloc le plus ancien gagnant les égalités). Les clés de l’index restent en FP32, alors que le moteur CUDA les compresse en FP8 par défaut.
- L’angle RoPE est maintenant calculé en virgule fixe. Il garde sa précision aux grandes positions, où un calcul en FP32 la perd.
- `--ctx N` fixe la longueur maximale, de 256 à 262 144 tokens. Elle prend de la VRAM aux experts : 11,6 Kio par token avec `generate`, trois fois plus avec `serve`.
- `serve` garde trois caches d’attention complets, donc jusqu’à trois conversations distinctes. Les instantanés d’une même conversation partagent le sien. Repartir d’un point antérieur copie ce préfixe dans un autre cache. Une quatrième conversation remplace la plus ancienne, qui sera relue en entier si elle reprend.

| `--ctx` | Emplacements avec `generate` | Emplacements avec `serve` |
|---|---|---|
| 2 048 | 6 330 | 6 185 |
| 32 768 (par défaut) | 6 125 | 5 569 |
| 65 536 | non mesuré | 4 911 |
| 262 144 | 4 590 | non mesuré |

| Contrôle | Résultat |
|---|---|
| Blocs choisis, poids synthétiques, 2 048 sélections dont 133 avec égalité au seuil | Identiques à un tri complet en double précision |
| Blocs choisis, vraie couche 3, 30 720 sélections jusqu’à la position 32 767 | Trois blocs échangés, écart de score relatif de `6e-8`, soit l’arrondi |
| Sortie d’attention de cette couche au-delà de 2 048 tokens | L2 maximal par token de `2.36e-4` |
| Fenêtres de 16 et token par token autour de la limite | Identiques au bit près |
| README anglais de 6 805 tokens | Perplexité 4,43, sans rupture à 2 048 |
| Mêmes 1 024 tokens, lus avec l’index puis avec l’attention complète | Perte moyenne de 1,97 et 1,98 |
| Code secret placé avant 5 700 tokens de texte | Retrouvé |
| Conversations croisées de 2 400 tokens, retour en arrière puis reprise de la première branche | Réponses correctes, 2 376 à 2 440 tokens repris |
| Validation Vulkan et synchronisation, onze scénarios et le modèle complet | Aucun message |

Les tours suivants d’une conversation ne relisent que la nouveauté, en une à trois secondes dans ces essais. La génération n’a pas ralenti de façon visible au-delà de 2 048 tokens (21 à 33 tokens/s).

### 12. Lecture rapide des longs textes

La première lecture d’un texte de 5 708 tokens passe de 83,7 s à 20,4 s, soit de 68 à 280 tokens/s, et les deux versions retrouvent le code et le nom cachés au début du texte. Trois changements y contribuent :

- **Les poids sont lus une fois pour huit tokens.** Auparavant, chaque token relisait toutes les matrices, et la mémoire du GPU limitait la vitesse. `gemm_q6.comp`, `gemm_bf16.comp`, `expert_up_gemm.comp` et `expert_down_gemm.comp` calculent huit lignes pour huit tokens à la fois. À moins de quatre tokens, donc pendant la génération, les shaders d’origine servent toujours.
- **Une fenêtre va jusqu’à 2 048 tokens et traverse le modèle couche par couche.** Chaque expert absent n’est lu qu’une fois par couche et par fenêtre. Le GPU travaille par passes de 128 tokens, et de 512 pour les experts.
- **Le SSD remplit une moitié du tampon pendant que le GPU copie l’autre.**

L’éviction du cache a dû suivre. Avec l’ancien oubli de 0,96 par token, une fenêtre de 1 024 tokens effaçait tout l’historique et chassait les experts dont les couches suivantes allaient avoir besoin. Une fenêtre fait désormais vieillir les scores de 16 tokens au plus, et chaque usage compte au moins autant que la moyenne de la fenêtre.

| Mesure | Avant | Maintenant |
|---|---|---|
| 5 708 tokens, commande `generate`, hors démarrage | 83,7 s | 20,4 s |
| 2 048 tokens, cache vide | 26,7 s | 8,5 à 9,2 s |
| 1 024 tokens, cache vide | 14,8 s | 6,8 à 7,2 s |
| 6 805 tokens, cache déjà rempli par un autre passage | non mesuré | 376 tokens/s |
| Génération qui suit la lecture, selon le texte | 22 à 36 tokens/s | 23 à 39 tokens/s |

| Contrôle | Résultat |
|---|---|
| README de 6 805 tokens, fenêtres de 256 | Perplexité 4,42, contre 4,43 avant |
| Derniers logits, fenêtres de 2 048 et de 256 | Identiques au bit près |
| Vraies couches 0, 1, 3, 20 et 39, fenêtres de 645 et de 128 ou 16 tokens | Identiques au bit près |
| Vraies couches GDN 0, 1 et 20, 128 tokens d’un coup | L2 de la sortie GDN de `1.19e-6` au plus face à la référence |
| Validation Vulkan et synchronisation, tests de couches et modèle complet sur 400 tokens | Aucun message |

- **Un écart de la vraie couche 3 tient à un seul arrondi INT8.** La sortie d’attention diffère de `2.7e-4` de la référence. Un code du cache tombe à `1.3e-5` d’une égalité d’arrondi, et l’arrondir dans l’autre sens ramène l’écart à `4.1e-7`. Le test compte ces cas et ne tolère un écart plus grand que s’il en existe.
- **Le début reste limité par le SSD.** Au premier texte, le cache est vide et environ 9 000 experts sont lus, soit six secondes à près de 2,7 Go/s. Une fois le cache rempli, le calcul domine.
- **La génération n’accélère pas partout.** Sur le texte de 2 048 tokens, elle passe de 36 à 32–34 tokens/s, avec un peu moins d’experts trouvés en VRAM. Les textes produits diffèrent, donc la comparaison reste approximative.
- **Une annulation attend la fin de la fenêtre en cours**, soit jusqu’à une dizaine de secondes au tout premier texte et environ cinq ensuite.

### 13. Préchargement des experts au démarrage du serveur

- `generate` et `serve` comptent l’usage de chaque expert et l’ajoutent à un fichier de 40 Kio en s’arrêtant, ou en passant en veille pour `serve`. Le format et l’emplacement sont ceux du moteur CUDA : `extensa/warm-cache` dans le dossier de cache de l’utilisateur (`%LOCALAPPDATA%` sous Windows). `--expert-profile <fichier>` choisit un autre fichier.
- `serve` écoute aussitôt, puis charge les experts les plus utilisés tant qu’aucune requête n’attend, par lots de 64 au plus, soit une cinquantaine de millisecondes. Remplir les 5 569 emplacements par défaut demande quatre à cinq secondes. Une requête reçue avant la fin passe devant, et le reste se charge ensuite s’il y a encore de la place.
- **`generate` ne précharge rien, car il y perdrait.** Le chargement prend 4,6 s et n’en fait gagner que 3 environ. Il enregistre seulement l’usage pour `serve`.
- Le tout premier lancement n’a pas de profil et démarre donc à froid. Un fichier absent ou abîmé est ignoré.

| Première question à `serve`, réponse de 100 tokens au plus | Sans préchargement | Après 6 à 7 s d’attente |
|---|---|---|
| 44 tokens, recette en français | 6,0 s | 4,0 s |
| 2 875 tokens, extrait du README | 17,3 s | 13,9 s |

| `generate`, préchargement compris | Sans | Avec |
|---|---|---|
| 43 tokens lus, 150 générés | 7,5 s | 9,2 s |
| 400 tokens lus, 100 générés | 7,4 s | 8,7 s |
| 5 708 tokens lus, 60 générés | 22,1 s | 23,6 s |

Chaque durée vient d’un seul essai. Le profil venait de deux autres textes, mais l’un d’eux partage la langue et le style du README. Les questions suivantes ne changent pas : le cache est déjà rempli.

### 14. Fenêtre de lancement

- `ExtensaLauncher.exe` est une application WPF en C# 5. `configure.py --vulkan` la compile avec le compilateur du .NET Framework fourni par Windows, sans rien installer. Elle doit rester à côté de `extensa.exe`.
- Elle lance `extensa serve` sans console, suit son état dans les messages du moteur et discute par `/v1/chat/completions`.
- L’arrêt passe par Ctrl+C, pour que le moteur enregistre son profil d’experts. Sans réponse après 30 secondes, elle le coupe. Un objet de tâche Windows garantit que le moteur ne survit pas à la fenêtre.
- `Launcher.xaml` contient la mise en page et les textes. Les couleurs des deux thèmes sont dans le tableau `Palette` de `Launcher.cs`.
- Les réglages sont conservés dans `%LOCALAPPDATA%\extensa\launcher.ini`.
- Le réglage « Accélération DFlash2 » passe `--dflash` au moteur (section 16). La première fois, la fenêtre cherche `Models\Qwen4-35B-A3B-Dflash2` à la racine de chaque disque. Un champ vide désactive l’ébauche.
- Essayé avec le vrai modèle : démarrage, discussion à plusieurs questions, interruption, arrêt, port occupé, mise en veille et réveil. Avec DFlash2 : réponse, mauvais dossier, fichier abîmé et champ vide.

### 15. Accélération de la génération

Vitesse de `serve` après préchargement, quatre questions différentes de 220 tokens au plus, température 0, contexte de 32 768 tokens, deux passages alternés avant et après :

| Version | Tokens par seconde, par question | Moyenne |
|---|---|---|
| Avant | 36, 30, 35, 37 | 34,6 |
| Après, sans cache en mémoire vive (`--ram-cache 0`, un passage) | 50, 41, 48, 51 | 46,9 |
| Après, avec 5,4 Gio de mémoire vive | 70, 60, 70, 71 | 67,3 |

Les réponses sont identiques au caractère près dans les trois cas. `generate`, qui part toujours d’un cache vide, passe de 31 à 40 tokens par seconde. La mémoire vive libre au démarrage compte beaucoup : avec 3,5 Gio de cache, un essai a donné 55 tokens par seconde.

Avant ces changements, un token de `generate` prenait 33 ms : 16 de calcul, environ 7 d’allers-retours entre le processeur et la carte, et 9,6 de lecture d’experts sur le SSD.

- **Produits BF16 et Q6.** Les shaders attendaient chaque lecture mémoire avant de lancer la suivante. Ils en lancent maintenant jusqu’à 16 à la fois, dans le même ordre d’addition, donc avec le même résultat. Le calcul passe de 16 à 10 ms par token. La même idée appliquée à `rmsnorm.comp` changeait les arrondis pour un gain de 0,3 ms : elle n’a pas été gardée.
- **Un seul flux par token.** Les fenêtres de 1 à 8 tokens sont envoyées d’avance, couche après couche. Après chaque routeur, la carte écrit les experts choisis, et la partie suivante attend un sémaphore chronologique que le processeur débloque une fois les experts trouvés ou lus. Il n’y a plus d’aller-retour complet par couche. Un événement Vulkan (`vkCmdWaitEvents`) serait environ 10 % plus rapide, mais la norme interdit de le débloquer après l’envoi, et la carte resterait occupée pendant l’attente.
- **Cache en mémoire vive.** Un expert évincé de la carte est copié en mémoire vive au lieu d’être oublié. Le relire prend environ 0,1 ms, contre 0,9 ms depuis le SSD. Le cache de fichiers de Windows ne suffisait pas : les experts n’y restaient pas. `serve` prend au démarrage la mémoire disponible moins 4 Gio, et la remplit pendant le préchargement. `--ram-cache` fixe une autre taille en Gio, ou 0 pour s’en passer. Cette mémoire est rendue à l’arrêt et en veille.
- **File de calcul.** Le moteur utilise une file sans graphisme. Avec la file graphique, une attente de 300 ms figeait l’affichage pendant 320 ms. Maintenant, l’image la plus lente mesurée pendant une réponse est de 18 ms.
- **Pannes provoquées dans une copie du code.** Un disque bloqué 2,5 s retarde la réponse sans la changer. Une lecture en échec renvoie une erreur 500, puis le serveur répond de nouveau normalement.
- **Limite de VRAM.** Avec `serve` et 32 768 tokens de contexte, 6 000 emplacements se chargent et 6 500 échouent. Le choix automatique en prend 5 505, ou 5 351 avec l’ébauche de la section 16.

Pistes essayées sans gain notable : lire les experts avec 2, 4 ou 6 fils d’exécution, découper les lectures, et changer la vitesse d’oubli du cache. Une simulation sur les accès réels confirme que la valeur actuelle est la bonne.

### 16. Génération spéculative avec DFlash2

[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) est un petit modèle (0,8 Go) qui devine les tokens suivants à partir des activations du grand. Le grand modèle vérifie ensuite plusieurs propositions en une seule fenêtre, et ne garde que celles qu’il aurait choisies lui-même. L’option `--dflash DOSSIER` l’active pour `generate` et `serve`.

```powershell
.\build\extensa.exe serve C:\Models\Qwen4-35B-A3B-NVFP4 --dflash C:\Models\Qwen4-35B-A3B-Dflash2
```

Vitesse de `serve` en tokens par seconde, avec les quatre questions de la section 15, à mémoire vive totale égale (5,4 Gio, ébauche comprise), deux passages alternés :

| Question | Sans ébauche | Avec ébauche | Écart |
|---|---|---|---|
| Récit en français | 67,6 | 70,9 | +5 % |
| Code Python | 58,5 | 69,9 | +20 % |
| Conseils en français | 68,8 | 73,0 | +6 % |
| Explication en anglais | 69,9 | 77,7 | +11 % |
| Moyenne | 65,8 | 72,7 | +10 % |

- **Même texte.** Les réponses sont identiques avec et sans ébauche, à température 0 comme avec tirage au sort. Les propositions sont tirées avec le même nombre aléatoire que le grand modèle à la même position. Pour cela, une fenêtre de 1 à 8 tokens donne au bit près le résultat des mêmes tokens un par un. L’arrondi des experts et de l’état GDN a changé, donc un texte peut différer de celui des versions précédentes. La perplexité reste la même : 12,98 et 4,42 sur les deux textes d’essai.
- **Cas défavorables.** Sur des poèmes et des listes de noms inventés, l’ébauche fait perdre environ 4 % (76,1 contre 73,1 tokens par seconde à température 0, 71,4 contre 68,3 à température 1). Elle se met en pause, pour 16 tokens au plus, quand elle coûte plus qu’elle ne rapporte. Sans ces pauses, la perte atteignait 8 %.
- **Lecture des questions.** Elle est 3 à 7 % plus lente, car il reste 154 emplacements d’experts en moins sur la carte.
- **Mémoire.** L’ébauche prend 0,25 Gio de VRAM et autant de mémoire vive.
- **Durée d’un tour.** Environ 4 ms pour proposer, puis 13 à 14 ms pour vérifier un token et 5 à 6 ms par token en plus (jusqu’à 9 dans du code). La largeur de la fenêtre suit la confiance annoncée par l’ébauche.
- **Limite restante.** Chaque token vérifié demande ses propres experts, et ceux qui manquent sont lus sur le SSD. Plus de mémoire vive libre augmente donc le gain.
- **Contraintes de format.** Quand une grammaire JSON ou un appel d’outil impose des tokens, le serveur avance d’un token à la fois.
- **Reprise.** Si une séquence d’arrêt coupe la réponse au milieu d’un tour, la question suivante repart d’un point enregistré plus ancien. Le résultat est le même, avec un peu plus de lecture.

Vérifications :

- `extensa-vulkan-test --draft MODELE EBAUCHE TOKENS EMPLACEMENTS N` compare chaque texte et l’état conservé à une génération token par token, aux températures 0 et 0,8. Il réussit sur trois textes, jusqu’à 2 302 tokens, et sous la couche de validation Vulkan avec contrôle de synchronisation.
- 21 requêtes au serveur donnent les mêmes réponses avec et sans ébauche : JSON imposé, appels d’outils, séquence d’arrêt, tirage, pénalité de répétition, conversation reprise, réponse coupée, API Anthropic.
- Un disque bloqué ou une lecture en échec pendant une réponse n’affecte pas les réponses suivantes.

Pistes essayées sans gain : retirer la fin de la fenêtre quand trop d’experts manquent, découper les lectures sur le SSD, et lire sans le cache de Windows.

## Validation sur la RX 7800 XT

### Les huit scénarios exécutés

Les activations et les poids utilisés ici sont synthétiques. Sept scénarios lisent des fichiers safetensors locaux pour exercer le chargement. Les répertoires `build/vk-*-fixture` et `build/vk-fixture`, les journaux et le binaire sont ignorés par Git. Une fois les sources du portage récupérées et compilées, **le test sans argument fonctionne sans fichier de poids**. Les six jeux de fichiers locaux ne sont pas recréés par Ninja. Celui des couches réutilise 16 experts distincts sous les 256 identifiants pour limiter sa taille.

| Journal dans `build/` | Arguments | Vérification principale | Résultat |
|---|---|---|---|
| `vk-layer-run-0.log` | Aucun | Suite synthétique complète | Réussi |
| `vk-layer-run-1.log` | `--gdn build/vk-gdn-fixture` | Neuf tenseurs GDN de la couche 0 | Réussi |
| `vk-layer-run-2.log` | `--attention build/vk-attention-fixture` | Quatre projections et deux gains de la couche 3 | Réussi |
| `vk-layer-run-3.log` | `--routed build/vk-router-fixture` | Routeur et experts sélectionnés de la couche 0 | Réussi |
| `vk-layer-run-4.log` | `--q6 build/vk-q6-fixture test.proj.weight` | Lecture et calcul Q6 sur deux tuiles | Réussi |
| `vk-layer-run-5.log` | `build/vk-fixture` | Experts 0 et 1 de la couche 0, routage synthétique séparé | Réussi |
| `vk-layer-run-6.log` | `--layer build/vk-layer-fixture 1` | Couche 1 complète, PLE et GDN | Réussi |
| `vk-layer-run-7.log` | `--layer build/vk-layer-fixture 3` | Couche 3 complète, QSA | Réussi |

Pour reproduire la vérification locale, ouvrir une nouvelle session PowerShell à la racine du dépôt avec la couche `VK_LAYER_KHRONOS_validation` installée. Les commandes suivantes conservent les journaux d’origine et affichent les résultats dans la console.

```powershell
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_KHRONOS_validation'
$env:VK_LAYER_VALIDATE_SYNC = '1'
$scenarios = @(
    @(),
    @('--gdn', 'build/vk-gdn-fixture'),
    @('--attention', 'build/vk-attention-fixture'),
    @('--routed', 'build/vk-router-fixture'),
    @('--q6', 'build/vk-q6-fixture', 'test.proj.weight'),
    @('build/vk-fixture'),
    @('--layer', 'build/vk-layer-fixture', '1'),
    @('--layer', 'build/vk-layer-fixture', '3')
)
foreach ($paramsTest in $scenarios) {
    $sortie = & .\build\extensa-vulkan-test.exe @paramsTest 2>&1
    $code = $LASTEXITCODE
    $sortie
    if ($code -ne 0 -or ($sortie -match 'Validation Error|VUID-|SYNC-HAZARD')) {
        throw "Échec du scénario $paramsTest"
    }
}
```

Aucune erreur de validation Vulkan ni anomalie de synchronisation n’a été signalée pendant ces huit exécutions. La validation des synchronisations suit toutefois mal les accès par adresse de tampon qu’utilisent les couches complètes : son silence y est moins probant. La vérification `git diff --check` a également réussi.

### Mesures de référence

Les chiffres ci-dessous proviennent du scénario 0, sauf indication contraire. L’écart L2 relatif est la norme de la différence divisée par la norme de la référence CPU. Les valeurs sont des rapports, sans conversion en pourcentage.

| Calcul et conditions | Mesure observée |
|---|---|
| BF16, 4 × 8 192, 16 tokens | Écart absolu maximal de `1.29323e-6` |
| Q6, 2 048 × 1 024, 6 tokens | L2 GPU/CPU sur les mêmes blocs de `2.53111e-7` |
| Même matrice, Q6 comparé au BF16 | L2 de `0.0111644`, soit environ 1,12 % |
| Routeur BF16 et Q6, 256 × 2 048, 16 tokens | Huit identifiants exacts, écart absolu maximal des poids de `6.8154e-8` ou moins |
| Experts NVFP4 routés, 3 tokens, 24 couples | L2 de `0.000490242` avec routeur BF16 et `0.000490193` avec routeur Q6 |
| RMSNorm, 4 flux, 16 tokens | Écart absolu maximal de `2.65956e-7` |
| Attention INT8, 21 tokens à partir de la position 0 | L2 de `1.36286e-7` |
| Attention INT8, positions 2 032 à 2 047 | L2 de `0.00022792`, écart absolu maximal de `3.99881e-6` |
| GDN, 21 tokens en deux fenêtres | L2 maximal par token de `4.9952794e-6` |
| GDN, 21 tokens un par un | L2 maximal par token de `9.8187621e-6`, soit environ 0,000982 % |
| GDN, 4 tokens avec fichiers safetensors du scénario 1 | L2 maximal par token de `1.8165634e-7` |
| Couches 1 à 3, 21 tokens, identifiants des huit experts | Exacts |
| Couches 1 à 3, sortie GDN ou QSA | L2 maximal par token de `9.51e-5` |
| Couches 1 à 3, sortie MoE (experts en FP16) | L2 maximal par token de `9.06e-4` |
| Couches 1 à 3, résidu final | L2 maximal par token de `2.89e-4` |
| Couches résidentes, sans validation Vulkan, 1 token | 0,40 ms par couche, transferts du résidu compris |
| Couches résidentes, sans validation Vulkan, 16 tokens | 2,02 ms par couche, transferts du résidu compris |

**Interprétation.** Les durées sont une seule série de 32 appels sur données synthétiques, donc un ordre de grandeur. `GPU_vs_CPU_L2` mesure la fidélité du produit Q6 avec les mêmes poids quantifiés. `Q6_vs_BF16_L2` mesure l’effet de la quantification sur la sortie. Le seuil de 1,5 % concerne le jeu sinusoïdal de référence. Sur une matrice fournie à `--q6`, la perte de quantification est rapportée séparément. Ces tests ne mesurent ni la qualité des textes générés, ni le débit en tokens par seconde, ni la mémoire nécessaire au modèle complet.

### Essais sur les vrais poids

Le fichier `model-00006-of-00011.safetensors` (5,0 Go) de [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), révision `b5e5f10`, contient les couches 0 à 4 complètes et `embed_tokens`. Il est placé seul dans `E:\Models\Qwen4-35B-A3B-NVFP4`, avec une empreinte SHA-256 conforme à celle publiée. La table n-gram de PLE se trouve dans les fichiers 1 à 5, non téléchargés.

```powershell
.\build\extensa-vulkan-test.exe --layer E:/Models/Qwen4-35B-A3B-NVFP4 0
```

Écart L2 relatif maximal par token, pire cas entre les fenêtres de 16 et de 1 token, sur 21 tokens :

| Couche | Huit experts | Sortie GDN ou QSA | Sortie MoE | Résidu final |
|---|---|---|---|---|
| 0 (GDN) | Exacts | `2.59e-5` | `6.83e-4` | `3.08e-5` |
| 1 (PLE et GDN) | Exacts | `4.94e-5` | `5.99e-4` | `3.73e-5` |
| 3 (QSA) | Exacts | `2.60e-7` | `6.91e-4` | `5.85e-5` |

Les options `--gdn`, `--attention`, `--routed` et `--q6` (matrice `layers.0.linear_attn.in_proj_qkv.weight`) réussissent également, sans message de validation. Les journaux sont dans `build/vk-real-*.log`.

Les résidus d’entrée et l’embedding PLE restent synthétiques. Sur les matrices d’attention réelles, l’écart Q6 contre BF16 atteint 2,8 à 3,2 %, contre 1,6 % environ sur les poids synthétiques. Il s’agit de la perte de quantification, le calcul GPU restant fidèle aux blocs Q6 à `1.2e-7` près. Son effet sur le texte reste à mesurer avec la divergence KL.

## Emplacement des modifications

| Fichiers | Rôle |
|---|---|
| [configure.py](configure.py) et [README.md](README.md) | Cible autonome, options et guide de compilation |
| [vk_igpu_nvfp4.hpp](include/extensa/ops/vk_igpu_nvfp4.hpp) et [vk_igpu_nvfp4.cpp](src/ops/vk_igpu_nvfp4.cpp) | API, choix du GPU, mémoire, commandes Vulkan et gestion des états |
| [Shaders de calcul](src/ops/shaders/) | `gemv_bf16.comp`, `pack_q6.comp`, `gemv_q6.comp`, `q6_common.glsl`, `moe_router_top8.comp` |
| [Normalisation et attention](src/ops/shaders/) | `rmsnorm.comp`, `qsa_common.glsl`, `qsa_prep.comp`, `qsa_decode.comp`, `half_rn.glsl` |
| [Gated DeltaNet](src/ops/shaders/) | `gdn_common.glsl`, `gdn_prep.comp`, `gdn_recurrent.comp`, `gdn_output.comp` |
| [build_vk_router.py](scripts/build_vk_router.py) et [vk_router_spv.hpp](src/ops/vk_router_spv.hpp) | Compilation, validation et intégration des shaders |
| [test_vulkan_nvfp4.cpp](tests/test_vulkan_nvfp4.cpp) et [vulkan_test.hpp](tests/vulkan_test.hpp) | Entrée du programme, chargement des tenseurs, références CPU et tests des experts |
| [vk_layers.hpp](include/extensa/models/qwen4_moe/vk_layers.hpp) et [vk_layers.cpp](src/models/qwen4_moe/vk_layers.cpp) | Couches complètes : VRAM, chargement, enregistrement et cache d’experts |
| [vk_model.hpp](include/extensa/models/qwen4_moe/vk_model.hpp), [vk_model.cpp](src/models/qwen4_moe/vk_model.cpp) et [test_vulkan_model.cpp](tests/test_vulkan_model.cpp) | Modèle complet, entrées lues sur le SSD et mesure sur du texte |
| [main_vulkan.cpp](src/main_vulkan.cpp) | Commandes `generate`, `serve` et `tokenize` sans CUDA |
| [vk_engine.hpp](include/extensa/models/qwen4_moe/vk_engine.hpp) et [vk_engine.cpp](src/models/qwen4_moe/vk_engine.cpp) | Moteur Vulkan du serveur : reprise de conversation et échantillonnage |
| [vk_api.hpp](src/ops/vk_api.hpp) | Déclarations Vulkan minimales partagées par les deux moteurs |
| [Ébauche DFlash2](src/ops/shaders/) | `df_common.glsl`, `df_conv.comp`, `df_prep.comp`, `df_attention.comp` |
| [Shaders de couche](src/ops/shaders/) | `layer_refs.glsl`, `hc_silu.comp`, `hc_mix.comp`, `hc_residual.comp`, `swiglu.comp`, `gemm_common.glsl`, `gemm_q6.comp`, `gemm_bf16.comp`, `nvfp4_common.glsl`, `moe_plan.comp`, `expert_up.comp`, `expert_down.comp`, `expert_up_gemm.comp`, `expert_down_gemm.comp`, `moe_shared.comp`, `ple_gate.comp`, `ple_conv.comp`, `qsa_index.comp`, `qsa_score.comp`, `qsa_select.comp` |
| [test_vulkan_layer.cpp](tests/test_vulkan_layer.cpp) | Référence CPU et tests des couches complètes |
| [test_vulkan_attention.cpp](tests/test_vulkan_attention.cpp) et [test_vulkan_gdn.cpp](tests/test_vulkan_gdn.cpp) | Tests des projections, de l’attention, des caches et de la récurrence |

## Prochaines étapes proposées

1. Mesurer la fidélité sur modèle complet avec [eval_kld.py](tools/eval_kld.py) et le débit avec [bench_ab.py](tools/bench_ab.py). La cible du dépôt est une divergence KL au plus égale à 0,025 face à la référence BF16 avec cache KV INT8. Cette mesure reste à effectuer.
