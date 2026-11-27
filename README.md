# TMS–EEG sham and memory-access protocol

Ce dépôt implémente un protocole TMS–EEG qui mesure l'accessibilité
fonctionnelle d'une représentation de mémoire de travail après une période
de faible activité, tout en séparant les effets auditifs, somatosensoriels
et de site.

Le protocole actuel ne teste pas la dépendance à un support synaptique.
Une expérience complémentaire pourra le faire avec une perturbation validée
de la plasticité (`plasticity_perturbed` versus `plasticity_control`).

## Ce que le protocole teste

- les composantes auditives et somatosensorielles;
- la spécificité du site ou du réseau;
- l'accessibilité d'une représentation après une période de faible activité.

## Ce qu'il ne teste pas encore

- support synaptique perturbé → perte de l'accessibilité.

Cette question exige une manipulation indépendante de la plasticité,
validée sur la plasticité elle-même et pas seulement sur la mémoire.

## Conditions expérimentales

| Condition | Activation corticale ciblée | Clic / son | Stimulation du scalp | Rôle |
|---|---|---|---|---|
| `tms_target` | Oui | Produit/induit | Produite/induite | Condition expérimentale |
| `sham_multisensory` | Non | Reproduit | Reproduite | Contrôle des effets périphériques combinés |
| `auditory_only` | Non | Oui | Non | Estime la composante auditive |
| `somatosensory_only` | Non | Non | Oui | Estime la composante somatosensorielle |
| `tms_control_site` | Oui, autre réseau | Produit/induit | Produite/induite | Teste la spécificité de site ou de réseau |
| `no_stimulation` | Non | Non | Non | Ligne de base et anticipation |

Le plan à six conditions est surtout nécessaire pour une étude TMS–EEG
mécanistique. Pour une étude comportementale, les conditions unimodales
peuvent faire l'objet d'une expérience de validation séparée.

## Analyse primaire (préspécifiée)

Modèle:

    outcome ~ contenu * condition * site * delai + (1 | participant)

Résultat principal: l'interaction contenu × condition, ou
contenu × site × condition. Une absence d'effet dans une condition
contrôle n'est pas considérée comme une preuve de spécificité.

Le contraste TMS active − sham multisensoriel révèle une composante
compatible avec une activation corticale transcrânienne. Il ne prouve pas
à lui seul une spécificité de réseau ou de synapse.

## Accessibilité: trois mesures séparées

1. Décodage pré-ping de A versus B pendant le délai, attendu proche du hasard.
2. Décodage post-ping de A versus B dans la réponse évoquée, attendu
   supérieur au hasard.
3. Effet comportemental: précision, biais ou temps de réponse prédits
   par la réponse post-ping.

Contrôles: pings non concordants et condition de contenu non mémorisé.
Une hausse générale de puissance ou de synchronie ne suffit pas.

## Expérience complémentaire: support candidat

    Δ_post(plasticity_control) ≠ Δ_post(plasticity_perturbed)

Avec une validation indépendante de l'effet sur la plasticité. La
dérivée par rapport à la plasticité n'est pas estimable avec une
manipulation binaire; on compare donc les deux conditions.

## Sham multisensoriel

Procédure de référence: Gordon et al. (2021), *NeuroImage*. Masquage
sonore, seconde bobine produisant un son calibré, stimulation électrique
du scalp saturante. Perceptions comparables entre sham et TMS réelle;
potentiels EEG et hausse transitoire de puissance bêta propres à la TMS
réelle.

Validation, participant par participant:

- loudness mesurée au conduit auditif;
- picotement, pression, inconfort et contraction musculaire;
- cécité de la condition active versus sham;
- comparaison préspécifiée des réponses EEG périphériques et corticales,
  sans exiger qu'elles soient identiques entre TMS réelle et sham;
- absence de différence de performance dans une tâche de contrôle.

Les contrôles unimodaux caractérisent les composantes périphériques, mais
ne permettent pas de reconstruire le sham par simple addition.

## Paramètres à documenter avant analyse

- masquage auditif et son niveau
- calibration individuelle de la stimulation du scalp
- intensités, nombre de pulses, intervalles et timings
- bobine et orientation
- neuronavigation et appariement du champ électrique
- contrôles de position et de cécité
- fenêtres temporelles primaires, fixées avant toute analyse
- méthode d'interpolation de l'artefact TMS
- critères de rejet
- analyse de sensibilité avec et sans ICA

## Limites connues du code actuel

- Le décodage pré-ping « proche du hasard » ne se démontre pas par une
  p-valeur non significative. Il faudra un test d'équivalence ou un
  facteur de Bayes (non implémenté).
- Les permutations mélangent les étiquettes globalement. Avec plusieurs
  essais par participant, il faudra permuter à l'intérieur de chaque
  participant.
- La validation croisée n'est pas groupée par participant, ce qui peut
  gonfler la précision de décodage.
- `validate_manipulation` utilise un test apparié (`ttest_rel`). Les
  participants doivent avoir une mesure dans chaque condition.
- Le modèle primaire attend les colonnes `contenu`, `condition`, `site`,
  `delai`. Les données de démonstration utilisent encore `history`,
  `support`, `access`, `delay`.

## Installation

    git clone <repository-url>
    cd tms-sham-memory-protocol
    pip install -r requirements.txt

## Structure

    config/conditions.yaml        conditions, timings, paramètres
    docs/                         documentation du protocole
    scripts/run_analysis.py       exécution de l'analyse
    src/conditions.py             lecture de la configuration
    src/analysis.py               modèles mixtes (démo et primaire)
    src/accessibility.py          décodage pré/post-ping et comportement
    src/plasticity.py             test complémentaire du support candidat
    src/make_demo_data.py         données synthétiques
    tests/test_analysis.py        tests d'analyse et d'accessibilité
    tests/test_plasticity.py      tests de plasticité

## Références

- Gordon et al. (2021), *NeuroImage*, 10.1016/j.neuroimage.2021.118708
- Perera et al. (2023), *J Neurosci*, 10.1523/jneurosci.1016-23.2023
- Stokes (2015), *Trends Cogn Sci*, 10.1016/j.tics.2015.05.004
- Rose et al. (2016), *Science*, 10.1126/science.aah7011
- Wolff et al. (2017), *Nat Neurosci*, 10.1038/nn.4546
- Barbosa et al. (2020), *Nat Neurosci*, 10.1038/s41593-020-0644-4
- Barbosa et al. (2021), *PLoS Biol*, 10.1371/journal.pbio.3001436

À vérifier avant citation: interaction auditif/somatosensoriel
(*Neurosci Biobehav Rev*, 2023, 10.1016/j.neubiorev.2023.105434) et
effet de l'ICA (*Hum Brain Mapp*, 10.1002/hbm.70048).
