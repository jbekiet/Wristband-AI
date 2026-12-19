# Wrist fall detection in the literature

[Project overview](../README.md) · [Benchmarking](benchmarking.md) · [References](../references.bib)

Phase 7.2 reviewed 16 selected publications. Eleven were available in full. The original FallAllD study, MicroFallNet, the TinyML conference paper, Arnold et al. and Kangas et al. were available through abstracts or previews. The review also consulted studies of data loss and evaluation methods. This targeted search cannot establish priority for a new method.

## What a wrist result measures

[Marques and Moreno, §§3.2–3.3 and Table 13](https://doi.org/10.3390/s23031146) distinguish WEDA-FALL window classification from smartwatch monitoring. Younger volunteers performed the staged falls. Older adults contributed daily activities. The watch pilot illustrates a different question from window accuracy. How often will a wearer receive an unwanted alert over hours of ordinary activity?

[Saleh et al.](https://doi.org/10.1109/JSEN.2020.3018335) introduced FallAllD with multiple sensor locations. The original abstract does not support assigning a specific score to the wrist. [Ordoñez Nuñez et al., Table 2](https://doi.org/10.1049/ell2.13086) report wrist results on selected segments. [SmartFall, §5](https://doi.org/10.3390/s18103363) tested new volunteers online, while [Brew et al., Tables 2–3](https://doi.org/10.2196/30121) evaluated a watch app on induced falls. These studies differ in how an alarm counts as a detection.

## Competing approaches

Low-complexity approaches predate this project, including [Kangas et al.](https://doi.org/10.1016/j.gaitpost.2008.01.003). [MicroFallNet](https://doi.org/10.1016/j.pmcj.2025.102046) and a [wearable TinyML study](https://doi.org/10.1109/ATiGB63471.2024.10717707) report execution on embedded hardware. Compactness alone offers little basis for claiming originality.

Personalization also takes several forms. [Medrano et al., Tables 4–5](https://doi.org/10.3390/s16010117) found benefits from personal activity examples on smartphones. [Maray et al.](https://doi.org/10.3390/s23031105) investigated transfer learning with small datasets. [Yasmin et al., Tables 4–6](https://doi.org/10.3390/s25175249) evaluated feedback and repeat testing, and [Arnold et al.](https://doi.org/10.1016/j.gaitpost.2023.07.017) described caregiver feedback. Wristband-AI's [Phase 5C comparison](../README.md) found no clear advantage for its threshold adjustment at matched recording FPR. That finding leaves other forms of adaptation open.

## What remains uncertain

[Bagalà et al.](https://doi.org/10.1371/journal.pone.0037062) evaluated algorithms on accidental falls. [Casilari and Silva](https://doi.org/10.1016/j.measurement.2022.111843) examined differences between simulated and real falls. [Silva et al., §3.4 and Table 7](https://doi.org/10.1016/j.measurement.2024.114992) considered transfer and prolonged daily activity. Together with [Chaudhuri et al.](https://doi.org/10.1519/JPT.0b013e3182abe779) and [Broadley et al., §3.6.3](https://doi.org/10.3390/s18072060), these studies motivate separate reporting of staged detection, accidental falls and alarm burden during verified wear.

The next [research question](research-gap.md) concerns a further source of uncertainty. When data go missing, a detector can appear quieter simply because it produces fewer decisions.
