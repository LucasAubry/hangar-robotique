# Hangar Robotique

Application de bureau pour ouvrir des scènes MuJoCo, piloter un robot en simulation et suivre ses essais. Dans l’historique d’une action, chaque point de la courbe ouvre la relecture de l’essai correspondant. La ligne ambre indique le record atteint à cette étape.

## Démarrer sur Mac

Avec Python 3.12, depuis le dossier du dépôt :

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python desktop.py
```

Le premier lancement ouvre une scène vide. Dans **Outils → Importer un robot**, choisis ton fichier MJCF (.xml) ou URDF (.urdf). Conserve les maillages et textures à leurs emplacements relatifs. Le sélecteur génère ses vignettes à partir de la géométrie locale. Pour un modèle importé, les commandes manuelles agissent sur les actionneurs exposés par MuJoCo.

Clique sur **Modifier la scène**, puis fais glisser un objet ou le socle d’un robot sur la table. Tu peux aussi cliquer sur un élément puis sur sa destination. **Ajouter un objet** propose les formes disponibles. La disposition est enregistrée sur ce Mac et chaque série conserve la sienne pour la relecture.

## Entraînement et relecture

Les compétences d’entraînement fournies dans le code utilisent une interface SO-101 avec des articulations, une pince, une caméra et des objets nommés. Une scène compatible peut être installée localement dans `assets/` sous le nom attendu par `physics.SCENES`. Adapter un autre bras aux tâches d’entraînement demande d’adapter le contrôleur, ses observations et son critère de résultat.

Depuis une scène compatible, lance des essais puis sélectionne une consigne à gauche pour la réentraîner. En direct, clique sur un essai pour l’agrandir. **Retour à la grille** ou **Échap** rétablit les autres vues pendant que l’entraînement continue. **Historique** donne accès aux trajectoires, aux scores et aux distances finales. Le graphique conserve l’ordre chronologique quand la liste est triée par résultat. Les scores et trajectoires sont enregistrés dans une base SQLite sur l’ordinateur qui coordonne les essais.

**Essais simultanés** plafonne le nombre total d’essais répartis entre les machines. **Vues en direct** règle la taille de la grille de suivi. Les deux valeurs sont modifiables pendant la série. Quand on baisse le plafond, les essais en cours se terminent.

Pour essayer une prise déjà entraînée après avoir déplacé le cube bleu, sélectionne la consigne et clique sur **Exécuter ici**. La caméra localise le cube dans la scène actuelle. Le contrôleur recalcule les positions du bras à partir de cette observation et des réglages de prise. **Réentraîner** poursuit l’exploration. Les indications écrites peuvent orienter la recherche, ralentir le geste et modifier l’ouverture ou le serrage de la pince. Sélectionner un essai dans l’historique affiche ses indications.

## Modules facultatifs du Mac

La compréhension des consignes utilise Apple Intelligence sur un Mac compatible avec macOS 27 ou ultérieur. Pour construire le module avec le SDK correspondant :

```sh
xcrun swiftc -parse-as-library -O -target arm64-apple-macosx27.0 Langage.swift -o AtelierLangage
```

La présélection Metal peut être compilée dans le même dossier :

```sh
xcrun clang++ -std=c++17 -fobjc-arc -dynamiclib metal.mm -framework Foundation -framework Metal -o libAtelierMetal.dylib
```

## Calcul à distance et distribution

Pour préparer un agent Windows, exécute `python pack_agent.py`. L’archive générée localement inclut les scènes du dossier local `assets/` lorsqu’il existe. Transfère-la au PC qui doit exécuter ces scènes. Dans **Machines et réglages** sur le Mac, crée l’invitation puis colle-la dans l’agent Windows sur le même réseau.

Pour produire une application Mac, installe PyInstaller dans l’environnement puis exécute `python -m PyInstaller atelier.spec`. Le bundle est créé sous `dist/Hangar Robotique.app`. Les fichiers de modèles, images, journaux, archives, compilations et bases d’entraînement restent en dehors du dépôt Git.
