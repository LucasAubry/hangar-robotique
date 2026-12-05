# Hangar Robotique

Application de bureau pour ouvrir des scènes MuJoCo, piloter un robot en simulation et suivre ses essais. Dans l’historique d’une action, chaque point de la courbe ouvre la relecture de l’essai correspondant. La ligne ambre indique le record atteint à cette étape.

## Téléchargement Windows

[Télécharger l’agent Windows](https://github.com/LucasAubry/hangar-robotique/releases/download/allocation-distante-1/Agent_Windows.zip). Extrais le ZIP puis ouvre **Connecter.cmd**.

1. Installe [Tailscale](https://tailscale.com/download) sur le Mac et chaque PC. Connecte-les une fois au même compte personnel.
2. Sur chaque PC, choisis ton Mac, puis clique sur **Allouer**. Le choix du Mac est mémorisé. Le PC peut attendre que le Mac se connecte.
3. Sur le Mac, ouvre **Machines et réglages** et coche les PC à utiliser. Le bouton **Entraîner** répartit les essais. Le Mac conserve le cerveau et les résultats.
4. Si le Mac change de Wi-Fi ou si Hangar redémarre, laisse l’agent ouvert. Il retrouve la session. **Arrêter** interrompt la participation de ce PC.

Pour entraîner en déplacement, garde Tailscale connecté, le Mac et ses agents éveillés et en ligne. En cas d’absence d’un PC, vérifie que l’agent affiche **Connecté · en attente d’essais** et que le Mac affiche **Prêt à recevoir les PC alloués**. Une politique Tailscale personnalisée ou un pare-feu doit permettre au PC de joindre Hangar sur le Mac (TCP 47521 pour l’association et le port de session pour les essais).

Ce téléchargement accompagne Hangar Robotique 2.66 sur Mac (protocole 51). Si tu lances le Mac depuis les sources de ce dépôt (protocole 41), prépare son agent avec `python distribution/pack_agent.py` après avoir installé tes scènes dans `assets/`. Les deux machines doivent utiliser la même version du protocole.

## Où trouver les fichiers ?

| Dossier | Contenu |
| --- | --- |
| [application_mac](application_mac/) | Fenêtre principale, gestion des cerveaux, historique et répartition des essais entre les machines. Les modules Swift et Metal sont dans [natif](application_mac/natif/). |
| [agent_windows](agent_windows/) | Fenêtre Allouer / Arrêter, lanceur Windows et programme qui reçoit les essais du Mac. |
| [connexion](connexion/) | Association des PC au Mac et reconnexion par le réseau privé. |
| [entrainement](entrainement/) | Simulation MuJoCo, mouvements du bras, vision, leçons et modèles d’apprentissage. |
| [distribution](distribution/) | Scripts pour fabriquer le ZIP Windows et l’application Mac. |
| [tests](tests/) | Vérifications des prises, des mouvements, de la perception et des modèles. |

## Démarrer sur Mac

Avec Python 3.12, depuis le dossier du dépôt :

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python desktop.py
```

Le premier lancement ouvre une scène vide. Dans **Outils → Importer un robot**, choisis ton fichier MJCF (.xml) ou URDF (.urdf). Conserve les maillages et textures à leurs emplacements relatifs. Le sélecteur génère ses vignettes à partir de la géométrie locale. Pour un modèle importé, les commandes manuelles agissent sur les actionneurs exposés par MuJoCo.

Dans **Scène → Nouvelle scène…**, donne un nom à ta salle. Clique sur une forme dans la palette, puis sur la table pour la placer. Fais glisser un objet pour le déplacer. La disposition est enregistrée sur ce Mac et chaque série conserve la sienne pour la relecture.

Écris ton objectif puis clique sur **Entraîner**. Avec les variations activées dans **Réglages**, Hangar essaie un même réglage sur trois dispositions proches en faisant varier la position, l’orientation et la taille des objets mobiles. Pour les objectifs ayant un critère de réussite, trois réussites valident le réglage. **Tester sans entraîner** utilise la scène telle que tu l’as disposée.

**Préentraîner → Prévoir les mouvements de cette scène** entraîne le cerveau sélectionné à estimer où les objets visibles apparaîtront dans les prochaines images de la caméra à la pince. Le même modèle sert pour les différentes formes reconnues. Le bilan mesure l’erreur en pixels sur des trajectoires réservées à l’évaluation.

## Entraînement et relecture

Les compétences d’entraînement fournies dans le code utilisent une interface SO-101 avec des articulations, une pince, une caméra et des objets nommés. Une scène compatible peut être installée localement dans `assets/` sous le nom attendu par `physics.SCENES`. Adapter un autre bras aux tâches d’entraînement demande d’adapter le contrôleur, ses observations et son critère de résultat.

Dans une scène SO-101, **Découvrir mon corps** lance une exploration sur table vide avec les vues du bras et de sa caméra. **Maximum d’essais** règle la longueur de la série. Chaque essai terminé enrichit le modèle moteur du cerveau sélectionné. Les consignes de déplacement de la pince peuvent réutiliser ce modèle dès deux essais, dans les postures couvertes. Le tableau compare les limites simulées et les angles réellement parcourus pour chacun des six moteurs, par tranches d’un degré au plus. Le bilan d’approche exécute 12 déplacements de contrôle près de la table. Il valide l’approche si les 12 positions sont atteintes à 5 mm près et sans contact.

Pour travailler la perception, sélectionne un cerveau, règle **Maximum d’essais** sur **8** et clique sur **Calibrer la caméra**. Dans une scène séparée, la pince ouverte observe le cube bleu de 28 mm à différents emplacements et orientations sur la table. MuJoCo fournit la position réelle pour corriger l’estimation de la caméra. Le bilan vérifie que le centre estimé se trouve à moins de 2 mm du centre réel sur huit poses réservées au contrôle. La calibration est conservée dans le cerveau sélectionné. De retour dans la salle, déplace le cube, écris « attrape le cube bleu » et choisis **Tester sans entraîner** pour observer une prise sans modifier le cerveau.

**Apprendre à prévoir** enregistre dans le cerveau sélectionné comment un mouvement de la base, de l’épaule ou du poignet déplace un objet dans l’image de la pince et en change la taille apparente. Commence avec huit essais. La croix jaune montre le centre prévu avant le mouvement. Le bilan compare l’erreur en pixels à celle d’une image supposée immobile sur des emplacements réservés au contrôle. Le bras s’exerce aussi à détourner la caméra puis à retrouver un objet. Pendant une disparition, il garde sa dernière observation et estime où chercher à partir des mouvements du bras. Quand l’objet redevient visible, l’écart entre sa position prévue et sa position observée sert à améliorer les prévisions. Le cerveau conserve cet apprentissage entre les séances. La position du dernier objet observé appartient à l’essai en cours.

Pendant une consigne visuelle, le robot peut utiliser ce modèle pour choisir un mouvement de cadrage et d’approche, observer le résultat et recalculer son prochain mouvement. Les essais en mode **Entraîner** peuvent enrichir la mémoire avec ces observations. **Tester sans entraîner** utilise les poids enregistrés en lecture seule. La fermeture et le contrôle de tenue utilisent les mécanismes de prise existants.

Depuis une scène compatible, lance des essais puis sélectionne une consigne à gauche pour la réentraîner. En direct, clique sur un essai pour l’agrandir. **Retour à la grille** ou **Échap** rétablit les autres vues pendant que l’entraînement continue. **Historique** donne accès aux trajectoires, aux scores et aux distances finales. Le graphique conserve l’ordre chronologique quand la liste est triée par résultat. Les scores et trajectoires sont enregistrés dans une base SQLite sur l’ordinateur qui coordonne les essais.

Dans **Machines et réglages**, **Durée maximale par essai** propose le mode automatique ou une limite de 1 à 300 secondes simulées. Avec une limite, un mouvement peut se terminer plus tôt. Le robot peut chercher sous un autre angle ou ajuster une prise manquée dans le même essai. Les essais chronométrés utilisent MuJoCo sur CPU, y compris sur les agents distants. Le menu **Scène** permet de replacer le bras et les objets ou de restaurer la disposition d’origine. Les modes de préentraînement se trouvent sous **Préentraîner**. Chaque vue en direct affiche la phase exécutée et le temps simulé. Le compte à rebours suit les pas de simulation reçus. En mode automatique, une recherche de durée inconnue affiche le temps écoulé. Si la progression cesse d’arriver, la vue indique depuis combien de secondes.

**Essais simultanés** plafonne le nombre total d’essais répartis entre les machines. **Vues en direct** règle la taille de la grille de suivi. Les deux valeurs sont modifiables pendant la série. Quand on baisse le plafond, les essais en cours se terminent.

Pour essayer une prise déjà entraînée après avoir déplacé le cube bleu, sélectionne la consigne et clique sur **Tester sans entraîner**. Le robot se sert de la caméra à la pince. Il déplace le bras pour confirmer le centre du cube depuis plusieurs angles. Si les observations restent incompatibles, il interrompt la prise. La **Vue spectateur** sert au suivi visuel et son orientation est libre. Le contrôleur recalcule les positions du bras à partir de cette observation et des réglages de prise. **Réentraîner** poursuit l’exploration. Les indications écrites peuvent orienter la recherche, ralentir le geste et modifier l’ouverture ou le serrage de la pince. Sélectionner un essai dans l’historique affiche ses indications.

## Apprendre de tes choix

Pendant les essais en direct, sélectionne le numéro affiché et clique sur **Réussi** pour valider le moment observé. Pour départager deux mouvements, clique sur **Comparer**, sélectionne un autre essai de la même consigne, puis choisis celui que tu préfères dans la comparaison des extraits de la caméra à la pince. Ces commandes sont aussi disponibles en relecture dans **Historique**.

Pour inventer un objectif, ouvre **Préentraîner → Apprendre avec mes choix…**, donne-lui un nom et observe les mouvements explorés par le bras. Pour chaque consigne, le cerveau sélectionné compare les observations de la caméra à la pince et le mouvement des articulations aux exemples que tu as jugés. Il donne un avis sur les prochains essais, signale les jugements incertains et réutilise les réglages préférés pour explorer. Le score sur 100 exprime une préférence apprise. **Tester sans entraîner** consulte ce jugement en lecture seule. Les avis sont locaux au cerveau et à la consigne. **Cerveau → Renommer ce cerveau…** change le nom affiché tout en gardant son historique et ses apprentissages.

## Compréhension avec ChatGPT

Dans **Machines et réglages → Continuer avec ChatGPT**, autorise Hangar Robotique à utiliser ton abonnement. Le navigateur présente le consentement, puis rend la main à l’application. **Gérer mon utilisation** ouvre les réglages ChatGPT. Le modèle reçoit la consigne, les indications, les noms des leçons et l’inventaire textuel observé par la caméra à la pince. Les images et les trajectoires restent locales. La connexion dépend de l’éligibilité du compte et de ses limites d’utilisation. [Guide officiel pour les applications open source](https://developers.openai.com/cookbook/articles/sign-in-with-chatgpt)

La prise visuelle peut attendre une détection avant l’approche et imposer l’ordre approche, positionnement, fermeture et levée. L’objectif de hauteur compare la hauteur du centre du cube maintenu entre les doigts en fin d’essai, en centimètres dans l’historique.

Pour construire le module de connexion sur Mac, installe Node.js 22.12 ou ultérieur, npm, Git et les outils Swift. Exécute la commande suivante avant de lancer l’app depuis les sources ou de la distribuer.

```sh
./distribution/build_chatgpt.sh
```

Le script construit le runtime officiel à une révision fixée et copie ses licences dans la distribution. Les identifiants OAuth sont protégés avec le trousseau du Mac. Le SDK est distribué sous sa licence non commerciale. [Licence du DevKit](https://github.com/openai/sign-in-with-chatgpt-devkit/blob/main/LICENSE)

## Modules facultatifs du Mac

Le module visuel local décrit les objets supplémentaires à partir des recadrages de la caméra sur un Mac compatible avec Apple Intelligence. Pour le construire avec le SDK macOS 27 :

```sh
xcrun swiftc -parse-as-library -O -target arm64-apple-macosx27.0 application_mac/natif/AtelierVision.swift -o AtelierVision
```

La présélection Metal peut être compilée dans le même dossier :

```sh
xcrun clang++ -std=c++17 -fobjc-arc -dynamiclib application_mac/natif/metal.mm -framework Foundation -framework Metal -o libAtelierMetal.dylib
```

## Calcul à distance et distribution

Pour préparer un agent Windows, exécute `python distribution/pack_agent.py`. L’archive générée localement inclut les scènes du dossier local `assets/` lorsqu’il existe. Transfère-la au PC qui doit exécuter ces scènes. Pour le mode local sans Tailscale, choisis **Invitation réseau local** sur le Mac puis **Invitation locale** dans l’agent.

Pour produire une application Mac, installe PyInstaller dans l’environnement puis exécute `python -m PyInstaller distribution/atelier.spec`. Le bundle est créé sous `dist/Hangar Robotique.app`. Les fichiers de modèles, images, journaux, archives, compilations et bases d’entraînement restent en dehors du dépôt Git.
