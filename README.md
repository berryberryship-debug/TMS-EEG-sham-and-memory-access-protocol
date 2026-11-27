# TMS–EEG sham and memory-access protocol

Ce dépôt implémente un protocole TMS–EEG destiné à distinguer :

1. une composante compatible avec une activation corticale transcrânienne ;
2. les effets auditifs et somatosensoriels périphériques ;
3. la spécificité de site ou de réseau ;
4. l’accessibilité d’une trace de mémoire de travail.

Le protocole ne prétend pas identifier directement une trace synaptique.
Il teste une accessibilité fonctionnelle après perturbation, puis évalue
sa dépendance à un support candidat par des contrôles causaux.

## Conditions expérimentales

| Condition | Activation corticale ciblée | Clic / son | Stimulation du scalp | Rôle |
|---|---|---|---|---|
| `tms_target` | Oui | Produite/induite | Produite/induite | Condition expérimentale |
| `sham_multisensory` | Non | Reproduit | Reproduit | Contrôle des effets périphériques combinés |
| `auditory_only` | Non | Oui | Non | Estime la composante auditive |
| `somatosensory_only` | Non | Non | Oui | Estime la composante cutanée, musculaire et trigéminale |
| `tms_control_site` | Oui, autre réseau | Produite/induite | Produite/induite | Teste la spécificité de site ou de réseau |
| `no_stimulation` | Non | Non | Non | Baseline et anticipation |

Le plan complet à six conditions est surtout pertinent pour une étude
TMS–EEG mécanistique. Dans une étude principalement comportementale, les
conditions auditif seul et somatosensoriel seul peuvent être secondaires
ou faire l’objet d’une expérience de validation séparée.

## Hypothèses

### Trace latente accessible

\[
\Delta_{\mathrm{pre}} \approx 0
\quad\wedge\quad
\Delta_{\mathrm{post}} \neq 0
\]

où \(\Delta\) est la différence de décodabilité ou de réponse évoquée
entre deux contenus mémorisés \(A\) et \(B\).

### Dépendance au support candidat

\[
\frac{\partial\Delta_{\mathrm{post}}}{\partial S_{\mathrm{plasticity}}} \neq 0
\]

La perturbation du support doit altérer la dynamique de plasticité
transitoire tout en préservant l’excitabilité, la transmission basale
et les réponses non mnésiques.

### Spécificité corticale

\[
\Delta_{\mathrm{target}} \neq 0
\quad\wedge\quad
\Delta_{\mathrm{control}} \approx 0
\quad\wedge\quad
\Delta_{\mathrm{auditory}} \approx 0
\quad\wedge\quad
\Delta_{\mathrm{somatosensory}} \approx 0
\]

Le contraste `tms_target - sham_multisensory` révèle une composante
compatible avec une activation corticale transcrânienne, mais ne prouve
pas à lui seul une spécificité synaptique ou de réseau.

## Sham multisensoriel

Le sham doit être validé participant par participant :

- loudness mesurée au conduit auditif ;
- picotement, pression, inconfort et contraction musculaire ;
- cécité de la condition active versus sham ;
- similarité des réponses EEG précoces ou périphériques ;
- absence de différence de performance dans une tâche de contrôle.

La procédure de Gordon et al. (2021) combine masquage auditif, son calibré
et stimulation électrique somatosensorielle. Elle rapporte des perceptions
auditives et somatosensorielles comparables entre TMS réelle et sham, tout
en révélant par soustraction des potentiels et une augmentation transitoire
de puissance bêta spécifiques à la TMS réelle.

Les contrôles auditif seul et somatosensoriel seul caractérisent les
composantes périphériques, mais ne permettent pas nécessairement de
reconstruire la réponse du sham multisensoriel par simple addition.

## Installation

```bash
git clone [https://github.com/](https://github.com/)<utilisateur>/tms-sham-memory-protocol.git
cd tms-sham-memory-protocol
conda env create -f environment.yml
conda activate tms-sham-memory
