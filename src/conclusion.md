# Conclusion — Audit Monte Carlo 2
## Projet Plasticity V13.1

### 1. Objectif et périmètre

L'audit Monte Carlo 2 avait pour objectif d'évaluer le comportement statistique du moteur Plasticity V13.1 dans un espace expérimental factoriel de 288 scénarios.

Le protocole couvrait six familles distributionnelles : normal, skewed, heavy_tail, outlier, low_variance et constant ; six tailles d'échantillon (2, 3, 5, 10, 20 et 50) ; quatre tailles d'effet théoriques (0,00, 0,20, 0,50 et 0,80) ; deux niveaux d'attrition MCAR (0 % et 10 %) ; et deux métriques appariées : raw_mean_difference et cohen_dz.

L'exécution pilote utilisait une simulation par scénario, 1 000 réplications bootstrap par appel, la graine principale 20261128 et l'audit de stabilité désactivé.

### 2. Résultats effectivement obtenus

Les 288 scénarios ont été parcourus, pour un total de 576 cellules d'évaluation correspondant aux deux métriques.

Le rapport enregistre :
- 576 appels au moteur V13.1 ;
- 576 000 rééchantillonnages bootstrap ;
- 0 résultat nominal valide ;
- 558 erreurs logicielles, soit 96,88 % ;
- 18 exclusions pour nombre insuffisant de paires complètes, soit 3,12 % ;
- 0 intervalle de confiance disponible.

Le biais moyen et le RMSE n'ont pas pu être calculés.

Le taux de couverture inconditionnel affiché à 0,00 % ne constitue pas une mesure empirique exploitable : aucun intervalle de confiance n'a été produit.

### 3. Anomalies identifiées

**A. Erreurs TypeError — 522 occurrences**

Le rapport consigne l'erreur :

`SimulationResultRow() got multiple values for keyword argument 'point_estimate'`

Elle apparaît 279 fois pour raw_mean_difference et 243 fois pour cohen_dz.

Le script d'audit actuellement examiné a une date de modification postérieure à celle du rapport. Dans sa construction actuelle du résultat, `success_record_kwargs.update()` remplace la valeur initiale de `point_estimate`, avant une seule expansion du dictionnaire dans le constructeur.

Cette version du code ne montre donc pas le doublon signalé par le rapport historique. Toutefois, aucun nouveau pilote n'a été exécuté pour démontrer que cette anomalie est effectivement corrigée.

**B. Erreurs ValueError — 36 occurrences**

Les 36 erreurs concernent exclusivement la métrique cohen_dz et la famille distributionnelle constant.

Le moteur V13.1 calcule Cohen dz en divisant la différence moyenne par l'écart-type des différences appariées. Lorsque cet écart-type ne permet pas de définir l'effet, le moteur produit une valeur non finie et déclenche l'erreur :

`L'effet choisi ne peut pas être calculé.`

Les résultats CSV localisent les 36 occurrences dans la famille constant. Cette concentration est compatible avec un effet standardisé non estimable lorsque la variance des différences est nulle.

Le contrôle préalable du script d'audit teste uniquement l'égalité exacte de l'écart-type à zéro. Les valeurs numériques effectivement observées par ce contrôle n'ont pas été enregistrées dans le rapport. La raison exacte pour laquelle les 36 cas n'ont pas été interceptés avant l'appel au moteur demeure donc indéterminée.

**C. Exclusions pour données insuffisantes — 18 occurrences**

Le rapport recense 18 exclusions pour moins de deux paires complètes : neuf pour chaque métrique. Ces cas relèvent de la limite minimale de calcul prévue pour les données appariées, et non nécessairement d'une erreur logicielle.

### 4. Éléments non vérifiés

L'essai ne permet pas de déterminer :
- si le défaut TypeError a été définitivement corrigé dans la version actuelle du script ;
- pourquoi exactement les 36 cas constant ont échappé au contrôle préalable ;
- les performances de couverture des intervalles de confiance ;
- le biais et le RMSE du moteur ;
- la stabilité conditionnelle du bootstrap, puisque cet audit n'a pas été exécuté ;
- la validité statistique globale de Plasticity V13.1 sur l'espace expérimental prévu.

Aucune campagne de 5 000 simulations par scénario n'a été validée à partir de ce pilote.

### 5. Décision de clôture

L'audit Monte Carlo 2 est clôturé au stade de l'essai pilote diagnostique.

**Décision scientifique : validation statistique non obtenue.**

Le protocole a permis de parcourir l'espace factoriel prévu et de mettre en évidence des problèmes d'exécution et des cas de non-estimabilité. En revanche, l'absence totale de résultats nominaux valides empêche toute conclusion sur les performances inférentielles du moteur.

Les fichiers du pilote initial du 29 novembre — `mc2_pilote_details.csv`, `mc2_pilote_summary.csv` et `mc2_pilote_report.txt` — doivent être conservés comme traces expérimentales historiques.

Aucune correction non retestée ne doit être présentée comme validée. Aucune conclusion de robustesse, de couverture ou de fiabilité statistique ne peut être revendiquée sur la base de cette exécution.

**Statut final : AUDIT DIAGNOSTIQUE EXÉCUTÉ — VALIDATION STATISTIQUE NON CONCLUANTE — EXPÉRIENCE CLÔTURÉE.**
