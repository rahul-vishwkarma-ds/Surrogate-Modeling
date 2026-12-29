# The computer model of the course

What the course material says about the simulator, and what had to be found out. Source: slides of "Fallstudien II / Case
Studies II", project "Computer Experiments", TU Dortmund, winter term 2025/26 (Prof. Dr. Katja Ickstadt, Dr. Henrike
Weinert, Yassine Talleb, Carmen van Meegen).

## Given on the slides

| Topic | Setting | Slides |
|---|---|---|
| Structure | membrane, struts ("truss"), edge cables, support cables; hyperbolic paraboloid | week 1, p. 2 |
| Size | base 6 m × 6 m, height 3 m | week 1, p. 2 |
| Supports | struts braced by pre-stressed cables; the feet are fixed (drawing) | week 1, p. 2 |
| Pre-stress | isotropic in the membrane (σ_mem); σ_edg and σ_sup in the cables | week 1, p. 3 |
| Material | linear elastic, isotropic (E_mem, ν_mem); wrinkling from loss of tension is taken into account | week 1, p. 3 |
| Load | snow load f_mem | week 1, p. 3 |
| Output | maximal Cauchy stress in the membrane; failure if it exceeds the rupture stress σ_mem,y | week 1, p. 3 |
| Mesh | 690 elements; Kratos Multiphysics | week 1, p. 4 |
| Fixed values | membrane 1 mm thick; struts E = 205 GPa, A = 25 cm²; cables E = 205 GPa, d = 12 mm | week 1, p. 5 |
| Random inputs | mean, SD and distribution of the inputs (`configs/inputs.yaml`); stochastically independent | week 1, p. 5 and 8 |
| Budget | at most 200 runs of the computer model; the reason for an optimized Latin hypercube | week 1, p. 8 |
| Formulas | from mean and SD to the parameters of each distribution | week 3 |

## Not given, and how it was found

The groups did not get the simulator: they handed in the points of their optimized Latin hypercube, and the lecturers
returned the Kratos results for these points (`archive/design_out.csv`).

The slides do not name the elements, the solver, the exact definition of the load, or which Cauchy stress is meant. These
were chosen so that the model gives the 200 returned stresses. The largest difference is 0.4 kPa, on stresses around
5000 kPa.

- **Load**: vertical, per area of the undeformed membrane, does not turn with the surface. A load per projected area, a
  pressure normal to the surface and an upward load do not fit.
- **Stress**: the largest first principal stress. The von Mises stress does not fit.
- **Wrinkling**: `WrinklingLinear2DLaw` of Kratos. The 200 points do not test it, because the whole membrane stays in
  tension in all of them. It matters only for rare points with a high load and a low pre-stress: at the most extreme of
  the 10 000 original Monte Carlo points, it raises the maximal stress from 7199 to 7379 kPa
  (`tests/regression/test_simulator.py`).
- **Shape**: the mesh is the starting shape; there is no form-finding step.

The simulator in this repository is therefore a reconstruction of the model of the course, not the original.
