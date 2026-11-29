TMS–EEG — README de récupération

Reconstruction documentaire du projet expérimental et analytique

- Auteur : Xioranne Lessard
- Projet : Axiomes Base Labs
- Domaine : Neurosciences cognitives, TMS–EEG, mémoire de travail, accessibilité représentationnelle et plasticité
- Statut : Document de récupération — reconstruction à partir de l’historique des échanges
- Version : Reconstruction initiale
- Date : 29 novembre 2026

«Avertissement documentaire

Ce README est une reconstruction du document perdu. Il ne constitue pas une copie du fichier original et ne certifie pas l’état actuel du dépôt, des scripts ou des résultats expérimentaux.

Les éléments sont distingués selon leur niveau de confirmation. Aucun résultat expérimental non retrouvé n’est reconstitué ou supposé.»

---

1. Présentation du projet

Le projet TMS–EEG porte sur l’accessibilité fonctionnelle des représentations associées à la mémoire de travail.

La question centrale est la suivante :

Une représentation associée à un contenu maintenu en mémoire de travail demeure-t-elle fonctionnellement accessible après une période de faible activité mesurable, et comment cette accessibilité varie-t-elle selon le type de stimulation et le site ciblé ?

Le projet vise à distinguer plusieurs dimensions qui ne doivent pas être confondues :

1. La persistance éventuelle d'une représentation.
2. Son accessibilité à une procédure de décodage.
3. Sa réactivation ou sa modification après stimulation.
4. Sa relation avec la performance comportementale.
5. Les effets associés à la plasticité.

Une modification du décodage après stimulation ne démontre pas, à elle seule, un mécanisme synaptique particulier.

Le cadre analytique doit donc maintenir une distinction entre les observations fonctionnelles, les inférences statistiques et les interprétations mécanistiques.

2. Question scientifique principale

Le protocole cherche à examiner si l'information associée à un contenu de mémoire de travail peut être retrouvée ou décodée après une période pendant laquelle son activité manifeste est faible.

L'accessibilité est évaluée à plusieurs moments :

- Avant le ping de stimulation.
- Après le ping de stimulation.
- À travers la relation entre les mesures neurales et la prédiction comportementale.

Le terme « accessibilité » désigne ici une propriété opérationnelle mesurée par le décodage et les indicateurs comportementaux. Il ne doit pas être assimilé automatiquement à la persistance d'un état neuronal particulier.

3. Conditions expérimentales

Six conditions ont été identifiées dans l'historique du protocole.

Identifiant| Condition
"tms_target"| Stimulation TMS sur le site cible
"sham_multisensory"| Condition sham multisensorielle
"auditory_only"| Contrôle auditif seul
"somatosensory_only"| Contrôle somatosensoriel seul
"tms_control_site"| Stimulation TMS sur un site contrôle
"no_stimulation"| Absence de stimulation

Ces conditions permettent de distinguer les effets associés à la stimulation ciblée de ceux qui pourraient être liés aux composantes sensorielles, à la stimulation d'un autre site ou à l'absence de stimulation.

À vérifier dans le protocole original :

- Les paramètres physiques de stimulation.
- La définition exacte du site cible et du site contrôle.
- Les caractéristiques temporelles des essais.
- Les procédures de randomisation et de contrebalancement.
- Les critères d'exclusion.
- La correspondance exacte entre les identifiants informatiques et les conditions expérimentales.

Aucune valeur de ces paramètres n'est reconstruite ici.

4. Mesures d'accessibilité

Trois dimensions de mesure ont été identifiées.

4.1 Décodage pré-ping

Mesure de l'information décodable avant le ping de stimulation.

Cette mesure fournit un point de comparaison pour l'accessibilité précédant la stimulation.

4.2 Décodage post-ping

Mesure de l'information décodable après le ping.

La comparaison pré/post permet d'examiner une modification de l'accessibilité associée à la stimulation.

4.3 Prédiction comportementale

Évaluation de la relation entre les représentations décodées et la performance comportementale.

Cette mesure doit rester distincte du décodage neural : une association entre les deux ne signifie pas qu'ils mesurent exactement le même phénomène.

5. Modèle statistique principal

Le modèle retrouvé dans l'historique est :

outcome ~ contenu * condition * site * delai + (1 | participant)

Il s'agit d'un modèle comprenant :

- Le contenu.
- La condition expérimentale.
- Le site.
- Le délai.
- Les interactions entre ces facteurs.
- Un intercept aléatoire par participant.

La formule exacte doit être confrontée au code d'analyse original avant toute affirmation concernant son implémentation effective.

Interactions d'intérêt

Deux niveaux d'interaction ont été explicitement identifiés :

contenu × condition

et

contenu × site × condition

Ces interactions doivent permettre d'examiner si les différences d'accessibilité dépendent du contenu représenté, du type de stimulation et du site ciblé.

L'interaction complète impliquant le délai doit également être interprétée en fonction du plan expérimental réellement exécuté.

6. Volet complémentaire : plasticité

Un volet complémentaire examine les différences potentielles de modification post-stimulation entre une condition de contrôle de plasticité et une condition perturbée.

L'hypothèse comparative identifiée est :

Δ_post(plasticity_control)
    ≠
Δ_post(plasticity_perturbed)

Cette expression constitue une hypothèse à tester.

Elle ne représente pas un résultat acquis.

Distinction conceptuelle

Il faut distinguer :

- Une modification du signal mesuré.
- Une modification de l'accessibilité au décodage.
- Une modification de la performance comportementale.
- Une modification de la plasticité fonctionnelle.
- Un mécanisme synaptique précis.

Les observations des premières catégories ne suffisent pas, isolément, à établir les dernières.

Le volet plasticité doit donc être présenté comme une hypothèse expérimentale et non comme une démonstration mécanistique.

7. Architecture logicielle retrouvée

L'arborescence suivante a été identifiée dans l'historique des échanges.

Elle représente une architecture historique, et non une inspection du dépôt courant.

config/
    conditions.yaml

docs/

scripts/
    run_analysis.py

src/
    conditions.py
    analysis.py
    accessibility.py
    plasticity.py
    make_demo_data.py

tests/

plasticity_v13_1.py
audit_edge_cases_v13_1.py
audit_monte_carlo.py
test_bootstrap_instrumentation_external_v13_1.py

Rôle des modules — interprétation à vérifier

Élément| Rôle associé dans l'architecture
"conditions.yaml"| Définition des conditions expérimentales
"conditions.py"| Gestion des conditions
"analysis.py"| Analyse statistique
"accessibility.py"| Mesures d'accessibilité
"plasticity.py"| Analyse du volet plasticité
"make_demo_data.py"| Génération de données de démonstration
"run_analysis.py"| Point d'entrée de l'analyse
"tests/"| Tests logiciels
"plasticity_v13_1.py"| Moteur de plasticité V13.1
"audit_edge_cases_v13_1.py"| Audit des cas limites
"audit_monte_carlo.py"| Audit Monte Carlo
"test_bootstrap_instrumentation_external_v13_1.py"| Tests d'instrumentation bootstrap externe

Les responsabilités exactes et les dépendances entre modules doivent être vérifiées dans les fichiers.

8. Registre des validations logicielles retrouvées

Les éléments suivants ont été rapportés dans l'historique.

Élément| Résultat rapporté| Statut documentaire
Audit des cas limites V13.1| 29/29 réussis| Confirmé dans l'historique
Tests d'instrumentation bootstrap externe| 9/9 réussis| Confirmé dans l'historique
Audit bootstrap| 22/22 réussis| Confirmé dans l'historique
Résultats expérimentaux TMS–EEG| Non retrouvés| Inconnu

Ces validations sont des résultats de tests logiciels. Elles ne constituent pas des résultats expérimentaux neuroscientifiques.

Les journaux d'exécution originaux doivent être récupérés pour confirmer les versions, les commandes et les conditions d'exécution.

9. Limites méthodologiques identifiées

Plusieurs points de vigilance ont été relevés dans les échanges antérieurs.

Ils doivent être traités comme des limites identifiées à un moment du développement, et non comme une description garantie de la dernière version du code.

9.1 Équivalence et approche bayésienne

Le test d'équivalence et l'approche bayésienne avaient été signalés comme non implémentés.

Leur état actuel reste à vérifier.

Une absence de différence statistiquement significative ne démontre pas l'équivalence entre deux conditions.

9.2 Permutations statistiques

Des permutations globales plutôt que des permutations réalisées au sein des participants avaient été signalées.

La structure de dépendance des observations doit être respectée dans toute procédure de permutation.

9.3 Validation croisée

Une validation croisée non groupée par participant avait été signalée.

Si l'objectif est de mesurer la généralisation à de nouveaux participants, la séparation des ensembles d'entraînement et de test doit tenir compte de l'identité des participants.

9.4 Tests statistiques appariés

L'utilisation de "ttest_rel" avait été relevée.

Son adéquation dépend de la structure réelle des observations, des appariements et des hypothèses statistiques.

9.5 Incompatibilité de schéma

Une incompatibilité entre certains éléments du protocole et de l'analyse avait également été signalée.

Il faut vérifier la cohérence entre :

- Les identifiants de conditions.
- Les variables du jeu de données.
- Les facteurs du modèle.
- Les unités d'observation.
- Les mesures répétées.
- Les identifiants des participants.

10. Séparation des chantiers V13.1 et TMS–EEG

Un point documentaire est particulièrement important.

Le projet TMS–EEG et les audits du moteur de plasticité V13.1 ont été discutés dans des échanges rapprochés.

Ils ne doivent pas être fusionnés.

10.1 Audit Monte Carlo 2

Le 29 novembre 2026, un travail distinct portant sur "audit_monte_carlo2.py" a été discuté.

Les données retrouvées sont :

Indicateur| Résultat du pilote rapporté
Scénarios| 288
Cellules| 576
Résultats valides| 0
Erreurs| 558
Données insuffisantes| 18

L'erreur dominante rapportée était :

SimulationResultRow() got multiple values
for keyword argument 'point_estimate'

Un correctif introduisant "success_record_kwargs" a ensuite été mentionné.

Le rapport initial annonçait :

AUDIT SCIENTIFIQUE ACHEVÉ AVEC SUCCÈS

Cette annonce était incompatible avec le bilan du pilote, qui ne comportait aucun résultat valide.

Le statut de cet audit ne peut donc pas être présenté comme une validation scientifique réussie.

10.2 Consigne de séparation

Les fichiers suivants appartiennent au chantier V13.1 :

plasticity_v13_1.py
audit_monte_carlo.py
audit_monte_carlo2.py
audit_edge_cases_v13_1.py
test_bootstrap_instrumentation_external_v13_1.py

Ils ne doivent pas être présentés comme des résultats expérimentaux TMS–EEG.

L'état exact des corrections de Monte Carlo 2 doit être vérifié séparément.

11. Registre documentaire des éléments

Élément| Classification
Question scientifique sur l'accessibilité de la mémoire de travail| Confirmé dans l'historique
Six conditions expérimentales| Confirmé dans l'historique
Décodage pré-ping| Confirmé dans l'historique
Décodage post-ping| Confirmé dans l'historique
Prédiction comportementale| Confirmé dans l'historique
Formule du modèle statistique| Confirmé dans l'historique
Hypothèse comparative de plasticité| Confirmé comme hypothèse
Arborescence logicielle| Reconstitution historique
Résultats des audits logiciels| Confirmés dans l'historique, journaux à récupérer
Résultats expérimentaux TMS–EEG| Inconnus
État courant du dépôt| À vérifier
Version finale du README perdu| Non récupérée
État d'implémentation des limites méthodologiques| À vérifier

12. Chronologie et bifurcations documentaires

La chronologie ci-dessous ne prétend pas reconstituer toutes les étapes du projet. Elle préserve les distinctions nécessaires entre les chantiers.

1. Protocole TMS–EEG : définition d'une question sur l'accessibilité des représentations de mémoire de travail après une période de faible activité.
2. Structuration expérimentale : identification des six conditions et des mesures pré-ping, post-ping et comportementales.
3. Modélisation statistique : formulation d'un modèle comprenant contenu, condition, site, délai et participant.
4. Volet plasticité : formulation d'une hypothèse comparative entre contrôle et perturbation.
5. Développement logiciel : organisation de modules d'analyse, d'accessibilité et de plasticité.
6. Audits V13.1 : développement et validation de tests logiciels complémentaires.
7. Audit Monte Carlo 2 : chantier distinct, marqué par un pilote comportant des erreurs de construction des résultats.
8. Perte documentaire : le README TMS–EEG n'a pas été retrouvé dans les fichiers transmis au cours de la conversation.
9. Reconstruction : création du présent document à partir des traces historiques disponibles.

Les dates précises des premières étapes ne sont pas établies ici.

13. Plan de récupération et de vérification

L'ordre suivant vise à éviter de modifier ou de reconstruire des éléments avant d'en avoir établi l'état.

Étape 1 — Préserver l'état courant

- Récupérer une copie du dépôt actuel.
- Identifier la branche et le dernier commit disponible.
- Conserver une copie des fichiers avant toute modification.
- Relever les versions et les dates des fichiers.

Étape 2 — Vérifier l'architecture

- Confirmer l'existence des modules de "src/".
- Vérifier "config/conditions.yaml".
- Identifier les scripts réellement exécutables.
- Comparer les noms des variables entre protocole et analyse.

Étape 3 — Vérifier le protocole

- Retrouver les paramètres de stimulation.
- Confirmer le site cible et le site contrôle.
- Vérifier les délais et la chronologie des essais.
- Confirmer les variables comportementales et neurales.

Étape 4 — Vérifier les analyses

- Examiner la formule statistique effectivement implémentée.
- Vérifier la structure des effets aléatoires.
- Examiner les permutations et la validation croisée.
- Vérifier les procédures d'équivalence et les analyses bayésiennes.
- Contrôler les unités d'observation et les appariements.

Étape 5 — Récupérer les validations

- Retrouver les journaux des audits.
- Reproduire les commandes uniquement après vérification des versions.
- Distinguer les tests réussis des simulations ayant échoué.
- Ne pas assimiler les tests logiciels à une validation expérimentale.

Étape 6 — Consolider le README

Le présent document pourra être remplacé par une version définitive lorsque les fichiers et résultats auront été vérifiés.

14. Critères de clôture documentaire

Le README définitif devra inclure :

- La version exacte du protocole.
- La liste des conditions et leurs paramètres.
- La chronologie des essais.
- Les variables et mesures réellement utilisées.
- La formule statistique effectivement exécutée.
- Les hypothèses préenregistrées, si applicables.
- Les analyses réalisées et leurs résultats.
- Les validations logicielles reproductibles.
- Les limites méthodologiques restantes.
- Les versions des scripts et les références des données.
- Les décisions de clôture et les éléments non résolus.

Aucune validation ne devra être annoncée sans résultat vérifiable correspondant.

15. État actuel de cette reconstruction

Ce qui est récupéré :

- La question scientifique générale.
- Les six conditions expérimentales.
- Les trois dimensions de mesure.
- Le modèle statistique principal rapporté.
- Le volet complémentaire de plasticité.
- Une architecture logicielle historique.
- Plusieurs résultats d'audits logiciels rapportés.
- Des limites méthodologiques identifiées.

Ce qui manque encore :

- Le README original.
- L'état courant et vérifié du dépôt.
- Le protocole expérimental complet.
- Les paramètres détaillés de stimulation.
- Les résultats expérimentaux TMS–EEG.
- Les journaux d'exécution originaux.
- La confirmation des corrections méthodologiques.

---

Fin du document de récupération — TMS–EEG

Ce document constitue une base de continuité scientifique et documentaire. Il doit être confronté aux fichiers originaux avant d'être considéré comme le README de référence du projet.
