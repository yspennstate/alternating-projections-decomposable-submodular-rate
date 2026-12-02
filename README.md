# The exact rate of alternating projections for decomposable submodular minimization

Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem.

A decomposable submodular function F = F_1 + ... + F_R on N elements can be minimized by alternating projections
between the subspace z_1 + ... + z_R = 0 and the product of the base polytopes of the F_r. Nishihara, Jegelka and
Jordan proved that the method converges linearly and bounded the worst-case rate; Ene, Nguyen and Vegh determined its
order. The paper shows that the worst-case rate is exactly 1 - (1 - cos(pi/N))/R.

The upper bound follows the reduction of Nishihara, Jegelka and Jordan to averages of block-averaging projections and
applies Fiedler's eigenvalue inequality for symmetric doubly stochastic matrices; a short direct proof is also given.
The rate is attained by the cut function of a path split into two matchings. On the same instance the Douglas-Rachford
method converges at rate exactly the square root of that number.

- `paper/main.tex`, `paper/main.pdf`: the paper (amsart, 11 pages).
- `code/check_partition_bound.py`, `.out`: the spectral bound on random families of partitions, and equality for the
  path partitions.
- `code/check_ap_iteration.py`, `.out`: alternating projections on the path and cycle instances.
- `code/check_dr.py`, `.out`: Douglas-Rachford on the path instance with the exact projection.

The scripts need Python 3 and NumPy, for example `python code/check_dr.py`.

`SHA256SUMS` lists the hashes of the files above.
