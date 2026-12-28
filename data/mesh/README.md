# Mesh of the sun sail

`sunsail_mesh.npz`: the finite element mesh of the course "Fallstudien II / Case Studies II" (TU Dortmund, winter term
2025/26), unchanged (`Finite_Element_Mesh.npz`). Read by `sunsail_uq.simulator.load_mesh()`.

| Array | Shape | Columns |
|---|---|---|
| `coordinates` | 349 × 4 | node number, x, y, z in m |
| `membrane` | 616 × 4 | element number, three nodes |
| `edge` | 68 × 3 | element number, two nodes: the cables along the edge of the membrane |
| `support` | 4 × 3 | element number, two nodes: the cables that brace the struts |
| `truss` | 2 × 3 | element number, two nodes: the struts under the two high corners |

Node numbers start at 0. The z axis points **down**: the high corners are at z = 0, the ground at z = 3.
