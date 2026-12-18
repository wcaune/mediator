# Mediator
Discuss dark matter–electron scattering mediated by a particle V.


## Preface
In 2015, we developed a Monte Carlo (MC) generator to study dark matter production and detection at the NuMI facility via the process:

$$pp \to V \to \chi + \bar{\chi}, \qquad \chi + e^- \to \chi + e^-$$

This repository provides a simplified version of that workflow, focusing on comparing **on-shell** and **off-shell** mediator ($V$) contributions to the final electron recoil spectrum.

The codebase has also been migrated from **C++ to Python**, allowing users to run studies immediately without dealing with compilation or build-system debugging. This tool is intended for quick estimations across several HEP experiments, including:

- **NOvA**
- **DUNE 2x2, SAND and NDLAr**
- **ProtoDUNEs**
- **Future Muon Collider**
- **Others**

## To Run 
```bash
python3 plot_mv_vs_ef.py --E-chi 50.0 --n-mc 6000
```
