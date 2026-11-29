TMS–EEG Sham and Memory-Access Protocol

Architecture expérimentale pour l'étude de l'accessibilité fonctionnelle des représentations de mémoire de travail

- Auteur : Xioranne Lessard
- Projet : Axiomes Base Labs
- Domaine : Neurosciences cognitives, TMS–EEG, mémoire de travail, décodage neuronal et méthodologie expérimentale
- Version de référence : README associé au commit "918a62552168442640c26de6e94e8a7569120cf3"
- Statut : Architecture méthodologique en développement

---

1. Présentation générale

Ce dépôt développe une architecture expérimentale TMS–EEG destinée à étudier l'accessibilité fonctionnelle des représentations de mémoire de travail après une période de faible activité observable.

La question centrale est de déterminer si une représentation qui n'est plus directement décodable pendant un délai de rétention peut redevenir accessible à la mesure après une perturbation contrôlée.

L'approche repose sur la distinction entre trois phénomènes :

1. La représentation maintenue pendant le délai de rétention.
2. Son accessibilité fonctionnelle après une stimulation ou un événement de réactivation.
3. La manifestation comportementale associée à cette accessibilité.

Le protocole cherche notamment à distinguer les effets associés à la stimulation corticale des composantes auditives, somatosensorielles et des effets dépendant du site de stimulation.

Positionnement scientifique

Le projet porte sur la conception et l'évaluation méthodologique d'une architecture expérimentale.

Il ne démontre pas actuellement :

- l'existence d'une représentation neuronale silencieuse dans une condition expérimentale humaine ;
- la réactivation effective d'une trace mnésique ;
- la dépendance de cette représentation à un support synaptique ;
- un mécanisme causal particulier de plasticité corticale ;
- une spécificité de réseau ou de mécanisme synaptique établie.

L'absence de décodage pendant le délai ne constitue pas, à elle seule, une preuve d'inactivité neuronale ou de stockage latent.

De même, un décodage post-stimulation supérieur au hasard ne suffit pas à établir que la représentation était préalablement silencieuse puis réactivée.

Ces interprétations nécessitent des contrôles expérimentaux et des validations statistiques indépendantes.

---

2. Questions expérimentales

2.1. Question principale : accessibilité fonctionnelle

Une représentation de mémoire de travail, difficilement décodable pendant une période de rétention, peut-elle redevenir accessible après un événement de stimulation contrôlé ?

L'hypothèse opérationnelle concerne la différence entre l'information décodable avant et après le ping.

Elle doit être évaluée en distinguant :

- le contenu effectivement mémorisé ;
- le contenu présenté mais non mémorisé ;
- les conditions de stimulation ;
- le site de stimulation ;
- le moment de mesure.

2.2. Question de spécificité

Une différence entre TMS active et sham multisensoriel est-elle compatible avec une contribution de l'activation corticale, au-delà des effets périphériques reproduits par le sham ?

Cette comparaison ne démontre pas à elle seule une spécificité de réseau.

Le contrôle de site constitue un axe distinct, nécessaire pour examiner si les effets observés dépendent de la localisation de la stimulation.

2.3. Question complémentaire : support candidat de plasticité

Une expérience distincte pourra examiner si l'accessibilité post-ping varie lorsqu'une manipulation indépendante et validée de la plasticité est introduite.

Deux conditions sont alors comparées :

- "plasticity_control"
- "plasticity_perturbed"

Cette seconde question n'est pas démontrée par le protocole TMS–EEG principal.

Elle exige une validation indépendante de l'effet de la manipulation sur la plasticité elle-même.

---

3. Architecture expérimentale principale

3.1. Les six conditions

Le protocole mécanistique repose sur six conditions expérimentales.

Condition| Activation corticale ciblée| Composante auditive| Composante somatosensorielle| Fonction
"tms_target"| Oui| Oui| Oui| Stimulation de la cible
"sham_multisensory"| Non, selon validation du dispositif| Reproduite| Reproduite| Contrôle multisensoriel combiné
"auditory_only"| Non| Oui| Non| Estimation de la composante auditive
"somatosensory_only"| Non| Non| Oui| Estimation de la composante somatosensorielle
"tms_control_site"| Oui, autre site| Oui| Oui| Contrôle de spécificité de site
"no_stimulation"| Non| Non| Non| Référence sans stimulation

Les six conditions permettent de séparer plusieurs contributions qui seraient confondues dans une comparaison limitée à TMS active et sham.

Les contrôles unimodaux ne doivent toutefois pas être interprétés comme des composantes parfaitement additives du sham multisensoriel.

Les interactions entre modalités doivent être considérées explicitement.

3.2. Portée du contrôle de site

La condition "tms_control_site" examine la dépendance des effets à la localisation de la stimulation.

Elle doit être accompagnée d'une documentation de :

- la localisation anatomique ;
- la justification fonctionnelle du site ;
- l'orientation de la bobine ;
- l'intensité délivrée ;
- la distribution du champ électrique ;
- la comparabilité des composantes périphériques.

Une différence entre deux sites ne suffit pas à établir une spécificité de réseau.

Une absence de différence dans un site contrôle ne constitue pas non plus une preuve de spécificité.

---

4. Mesures de l'accessibilité fonctionnelle

Trois mesures sont maintenues séparément.

4.1. Décodage pré-ping

Évaluer la possibilité de distinguer les contenus A et B pendant le délai de rétention, avant le ping.

Hypothèse opérationnelle :

Le décodage pré-ping pourrait être proche du hasard.

Cette proximité doit être évaluée par un test d'équivalence ou une approche bayésienne préspécifiée.

Une valeur p non significative ne démontre pas l'absence d'information décodable.

4.2. Décodage post-ping

Évaluer la discrimination entre les contenus A et B dans la réponse EEG suivant le ping.

Hypothèse opérationnelle :

Le décodage post-ping pourrait dépasser le niveau du hasard, particulièrement lorsque le contenu présenté est celui qui doit être maintenu.

L'analyse doit distinguer :

- les essais concordants ;
- les essais non concordants ;
- les contenus mémorisés ;
- les contenus non mémorisés.

Une augmentation générale de puissance ou de synchronie ne constitue pas une preuve suffisante de récupération d'information spécifique au contenu.

4.3. Mesure comportementale

Évaluer la relation entre la réponse post-ping et la performance comportementale.

Variables possibles :

- précision ;
- biais de réponse ;
- temps de réponse.

L'association entre décodage post-ping et comportement doit être testée indépendamment de la simple présence d'une différence EEG.

4.4. Interprétation conjointe

Les trois mesures ne sont pas interchangeables.

Mesure| Question
Pré-ping| L'information est-elle décodable pendant le délai ?
Post-ping| L'information devient-elle décodable après le ping ?
Comportement| Cette information est-elle associée à la performance ?

L'interprétation d'une accessibilité fonctionnelle renforcée nécessite une convergence entre les mesures et les contrôles.

---

5. Analyse statistique primaire

5.1. Modèle de référence

Le modèle actuellement spécifié est :

"outcome ~ contenu * condition * site * delai + (1 | participant)"

Il comprend :

- "contenu" : identité du contenu mémorisé ;
- "condition" : condition expérimentale ;
- "site" : localisation de stimulation ;
- "delai" : moment de mesure ;
- "participant" : intercept aléatoire individuel.

Le modèle représente une spécification de départ.

Sa structure définitive devra être adaptée au plan expérimental réel, aux répétitions par participant et à la structure des données.

Les pentes aléatoires devront notamment être examinées lorsque le plan et les données le permettent.

5.2. Contrastes principaux

L'analyse porte prioritairement sur :

- l'interaction contenu × condition ;
- l'interaction contenu × site × condition ;
- les différences pré-ping/post-ping ;
- les contrastes entre TMS cible et sham multisensoriel ;
- les contrastes entre site cible et site contrôle.

Les contrastes doivent être définis avant l'analyse des résultats.

5.3. Comparaison TMS active et sham

Le contraste :

"TMS_active − sham_multisensory"

peut révéler une composante compatible avec une contribution de l'activation corticale.

Il ne démontre pas, à lui seul :

- une activation sélective d'un réseau ;
- une récupération synaptique ;
- une dépendance à la plasticité ;
- un mécanisme causal de stockage mnésique.

5.4. Contrôle de l'inférence

Les analyses doivent intégrer :

- une validation croisée groupée par participant ;
- des permutations effectuées à l'intérieur de chaque participant ;
- une séparation stricte des données d'entraînement et de test ;
- une correction appropriée des comparaisons multiples ;
- une estimation des tailles d'effet et de leurs intervalles d'incertitude ;
- une analyse de sensibilité ;
- une méthode d'évaluation de l'équivalence pré-ping.

Les essais d'un même participant ne doivent pas être distribués entre entraînement et test d'une manière susceptible de produire une fuite d'information individuelle.

---

6. Sham multisensoriel : contrôle des effets périphériques

6.1. Principe

Le sham multisensoriel vise à reproduire les perceptions périphériques associées à la TMS réelle sans produire une activation corticale équivalente.

La procédure de référence mentionnée dans ce projet est celle de Gordon et al. (2021).

Les composantes documentées comprennent :

- le masquage auditif ;
- une seconde bobine produisant un son calibré ;
- une stimulation électrique du scalp ;
- la comparaison des perceptions associées aux conditions active et sham.

La qualité du sham ne doit pas être considérée comme acquise du seul fait que le dispositif a été utilisé.

6.2. Validation individuelle

La validation doit être réalisée participant par participant.

Les paramètres à documenter comprennent :

1. Loudness mesurée au conduit auditif.
2. Intensité perçue du picotement.
3. Pression et inconfort.
4. Perception des contractions musculaires.
5. Identification de la condition active ou sham.
6. Comparaison des réponses EEG périphériques et corticales.
7. Performance dans une tâche de contrôle.

La comparaison EEG ne doit pas imposer une identité artificielle entre les réponses TMS réelle et sham.

Le contrôle doit permettre de caractériser les différences attendues autant que les ressemblances perceptives.

6.3. Limite des contrôles unimodaux

Les conditions "auditory_only" et "somatosensory_only" servent à caractériser les contributions périphériques.

Elles ne permettent pas de reconstruire le sham multisensoriel par simple addition.

Les interactions entre les composantes auditives et somatosensorielles doivent être considérées dans l'interprétation.

---

7. Expérience complémentaire : manipulation de plasticité

7.1. Deuxième axe expérimental

Le protocole complémentaire introduit une comparaison entre :

"plasticity_control"

et

"plasticity_perturbed"

L'objectif est d'examiner si une perturbation indépendante de la plasticité modifie l'accessibilité fonctionnelle mesurée après le ping.

7.2. Hypothèse comparative

La comparaison porte sur :

"Δ_post(plasticity_control) ≠ Δ_post(plasticity_perturbed)"

où "Δ_post" désigne la mesure d'accessibilité post-ping définie à l'avance.

Dans une manipulation binaire, il n'est pas possible d'estimer directement une dérivée continue par rapport à la plasticité.

L'analyse doit donc comparer les deux conditions expérimentales.

7.3. Condition indispensable : validation indépendante

La manipulation doit être validée sur la variable de plasticité ciblée.

Une modification du comportement ou du décodage EEG ne suffit pas à prouver que la plasticité a effectivement été perturbée.

Il faut distinguer :

1. La validation de la manipulation biologique ou fonctionnelle.
2. La mesure de l'accessibilité mnésique.
3. L'association statistique entre les deux.

Sans validation indépendante du premier niveau, aucune conclusion solide sur la dépendance synaptique ne peut être tirée.

---

8. Paramètres expérimentaux à documenter

Avant toute collecte ou analyse confirmatoire, les paramètres suivants doivent être définis et archivés.

Stimulation

- Intensité de stimulation.
- Nombre de pulses.
- Fréquence et intervalles.
- Chronologie des stimulations.
- Type et caractéristiques de la bobine.
- Orientation de la bobine.
- Positionnement anatomique.
- Méthode de neuronavigation.

Contrôle multisensoriel

- Niveau du masquage auditif.
- Calibration individuelle du son.
- Calibration de la stimulation du scalp.
- Méthode de validation perceptive.
- Procédure d'évaluation de la cécité.

Acquisition EEG

- Fréquence d'échantillonnage.
- Référence et montage.
- Fenêtres temporelles.
- Traitement des artefacts TMS.
- Interpolation.
- Critères de rejet.
- Méthode ICA et analyse de sensibilité avec et sans ICA.

Analyse

- Variables primaires.
- Contrastes préspécifiés.
- Fenêtres temporelles primaires.
- Méthode de validation croisée.
- Procédure de permutation.
- Gestion des données manquantes.
- Critères d'exclusion.
- Correction des comparaisons multiples.
- Méthode de calcul des intervalles d'incertitude.

Aucune fenêtre temporelle ou aucun paramètre ne doit être choisi rétrospectivement en fonction du résultat le plus favorable.

---

9. État des validations et limites du code

Il est essentiel de distinguer la validation informatique de la validation scientifique.

9.1. Validations logicielles

Les audits informatiques rapportés comprennent :

- 29/29 tests de cas limites ;
- 22/22 validations de l'audit de référence bootstrap.

Ces résultats concernent les éléments logiciels et statistiques effectivement couverts par ces audits.

Ils ne constituent pas :

- une validation clinique ;
- une validation de l'efficacité de la TMS ;
- une validation de l'existence d'une représentation silencieuse ;
- une démonstration de plasticité synaptique ;
- une validation sur des participants humains.

Les résultats doivent rester associés aux scripts, versions, configurations et sorties d'exécution correspondants.

9.2. Limites statistiques identifiées

Les points suivants doivent être traités avant de considérer l'analyse comme confirmatoire.

Élément| Limite identifiée| Travail requis
Décodage pré-ping| Une p-valeur non significative ne prouve pas l'équivalence au hasard| Test d'équivalence ou facteur de Bayes
Permutations| Les étiquettes peuvent être mélangées globalement| Permutations intra-participant
Validation croisée| Absence de groupement par participant| Validation croisée groupée
"validate_manipulation"| Utilisation de "ttest_rel"| Vérifier les mesures appariées et les données manquantes
Modèle primaire| Noms de colonnes incohérents| Harmoniser le schéma des données
Effets aléatoires| Intercept aléatoire seul| Évaluer les pentes aléatoires pertinentes

9.3. Harmonisation des données

Le modèle primaire attend les variables :

- "contenu"
- "condition"
- "site"
- "delai"

Les données de démonstration utilisent actuellement :

- "history"
- "support"
- "access"
- "delay"

Une couche de transformation ou une harmonisation explicite du schéma est nécessaire.

Cette correspondance doit être documentée et testée afin d'éviter toute interprétation incorrecte des variables.

9.4. Données synthétiques et données humaines

Les données synthétiques permettent de vérifier le comportement des fonctions et certaines propriétés statistiques dans des conditions contrôlées.

Elles ne remplacent pas :

- une collecte EEG humaine ;
- une validation du dispositif sham ;
- une évaluation de la qualité de la stimulation ;
- une validation physiologique indépendante ;
- une réplication expérimentale.

Toute présentation des résultats doit préciser explicitement la nature des données utilisées.

---

10. Traçabilité : spécification, code et résultats

La validation finale doit établir une correspondance vérifiable entre trois niveaux.

Niveau A — Spécification

- Hypothèses.
- Variables.
- Conditions expérimentales.
- Contrastes primaires.
- Critères statistiques.
- Limites d'inférence.

Niveau B — Implémentation

- Scripts réellement exécutés.
- Fonctions et modules.
- Versions des dépendances.
- Configurations.
- Paramètres utilisés.
- Tests associés.

Niveau C — Résultats

- Sorties d'exécution.
- Journaux.
- Résultats statistiques.
- Résultats des tests.
- Résultats des simulations.
- Échecs et cas non concluants.

Un résultat ne doit être déclaré validé que si sa correspondance avec le code exécuté et la spécification est vérifiable.

Les résultats absents ne doivent pas être remplacés par des résultats attendus ou simulés.

---

11. Structure du dépôt

Structure de référence documentée :

TMS-EEG-sham-and-memory-access-protocol/
│
├── README.md
│
├── config/
│   └── conditions.yaml
│
├── docs/
│   └── documentation du protocole
│
├── scripts/
│   └── run_analysis.py
│
├── src/
│   ├── conditions.py
│   ├── analysis.py
│   ├── accessibility.py
│   ├── plasticity.py
│   └── make_demo_data.py
│
├── tests/
│   ├── test_analysis.py
│   └── test_plasticity.py
│
└── requirements.txt

Cette structure décrit l'organisation de référence du projet. Elle ne garantit pas que tous les fichiers, modules ou audits soient présents dans chaque révision du dépôt.

---

12. Installation

git clone https://github.com/berryberryship-debug/TMS-EEG-sham-and-memory-access-protocol.git

cd TMS-EEG-sham-and-memory-access-protocol

pip install -r requirements.txt

L'exécution doit être effectuée dans un environnement Python dont les dépendances et versions sont documentées.

Les données de démonstration doivent être identifiées comme synthétiques.

---

13. Références scientifiques

Les références suivantes constituent les points d'appui bibliographiques de l'architecture.

- Gordon et al. (2021). NeuroImage. DOI : https://doi.org/10.1016/j.neuroimage.2021.118708

- Perera et al. (2023). Journal of Neuroscience. DOI : https://doi.org/10.1523/JNEUROSCI.1016-23.2023

- Stokes (2015). Trends in Cognitive Sciences. DOI : https://doi.org/10.1016/j.tics.2015.05.004

- Rose et al. (2016). Science. DOI : https://doi.org/10.1126/science.aah7011

- Wolff et al. (2017). Nature Neuroscience. DOI : https://doi.org/10.1038/nn.4546

- Barbosa et al. (2020). Nature Neuroscience. DOI : https://doi.org/10.1038/s41593-020-0644-4

- Barbosa et al. (2021). PLoS Biology. DOI : https://doi.org/10.1371/journal.pbio.3001436

Les références relatives aux interactions auditives et somatosensorielles et à l'effet de l'ICA doivent faire l'objet d'une vérification bibliographique avant leur intégration comme références définitives :

- Neuroscience & Biobehavioral Reviews (2023). DOI : https://doi.org/10.1016/j.neubiorev.2023.105434
- Human Brain Mapping. DOI : https://doi.org/10.1002/hbm.70048

---

14. Travaux restant à accomplir

Les priorités méthodologiques sont :

1. Harmoniser les variables du modèle et les données de démonstration.
2. Implémenter une validation croisée strictement groupée par participant.
3. Implémenter les permutations intra-participant.
4. Ajouter un test d'équivalence ou une approche bayésienne pour le décodage pré-ping.
5. Documenter les effets aléatoires du modèle primaire.
6. Renforcer la validation individuelle du sham multisensoriel.
7. Documenter le contrôle de spécificité de site.
8. Séparer les résultats de simulation des résultats expérimentaux humains.
9. Préspécifier les fenêtres temporelles et les contrastes.
10. Établir une traçabilité complète entre spécification, implémentation et résultats.
11. Développer et valider indépendamment l'axe complémentaire de plasticité.

---

15. Positionnement final

Le projet TMS–EEG Sham and Memory-Access Protocol propose une architecture méthodologique pour étudier l'accessibilité fonctionnelle des représentations de mémoire de travail, avec contrôles multisensoriels, contrôle de spécificité de site et validation statistique indépendante d'une éventuelle manipulation de plasticité.

Sa contribution actuelle réside dans l'organisation des conditions expérimentales, la séparation des niveaux d'analyse et la formalisation des exigences de validation.

La distinction entre information décodable, accessibilité fonctionnelle, réactivation éventuelle et support synaptique constitue le principe central de cette architecture.

Le protocole définit une stratégie expérimentale testable. Les mécanismes biologiques qu'il cherche à examiner restent des hypothèses à valider.
