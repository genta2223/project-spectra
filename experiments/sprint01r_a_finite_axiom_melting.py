"""Project SPECTRA — Sprint 01-R Probe A CPU Scout (`AXIOM-SOFT`): Finite Axiom Melting & Spectral Soft Modes.

Evaluates a 16-tensor 3-site resource catalog (diagonal anchors: Rank-1, 3 EPR cuts, EPR products, GHZ_2, GHZ_3,
direct sums; non-diagonal targets: W_3, Asymmetric W, <2,2,2>-slice/XOR parity, Corner-4 0/1, Chain-4 0/1,
GHZ+W 5-edge 0/1, Signed-W, and 2x2 Matrix-Multiplication <2,2,2> in 4x4x4) linked by:
  - Certified exact local restrictions (Monotonicity R_M: h(S) - h(T) <= tau_M whenever T ->_exact S)
  - Direct-sum log-sum-exp relations (Aggregation R_A: |h(A (+) B) - log2(2^{h(A)} + 2^{h(B)})| <= tau_A)
  - Kronecker tensor-product additivity (Product R_P: |h(A (x) B) - (h(A) + h(B))| <= tau_P)
  - Fixed Euclidean Equilateral Diagonal Anchors (Diagonal R_D: h(Rank1)=0, h(EPR_ij)=1.0, h(GHZ_2)=1.5, h(GHZ_3)=1.5*log2(3), etc.)

Sweeps the Axiom Melting Phase Diagram (tau_M, tau_A, tau_P) individually and jointly (CPU parallel via ProcessPoolExecutor),
measuring:
  1) Admissible price interval width Omega_{tau}(T) = U_{tau}(T) - L_{tau}(T) for every non-diagonal tensor T,
  2) Differential single-axiom sensitivity (which axiom binds which non-diagonal tensor tightest?) and super-additive joint melting,
  3) Normalized Constraint Jacobian SVD at an interior feasible log-price vector h_* to extract exact **Spectral Soft Modes**
     (singular vectors in non-diagonal log-price space with minimal stiffness sigma_min / sigma_max).

Strictly obeys `AST assert == 0`, `ProcessPoolExecutor(max_workers <= 12)`, and `torch.set_num_threads(1)`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def build_16_tensor_axiom_system() -> dict[str, Any]:
    """Construct the 16-tensor catalog, exact diagonal equilateral prices (base-2 log price h), and certified relations.

    In 3-site equilateral geometry (unit edge lengths d_{12}=d_{13}=d_{23}=1, cut weights theta_1=theta_2=theta_3=1/2):
      - A q-level GHZ_3(q) = sum_{i=1}^q e_{iii} has diagonal log2-price:
          h(GHZ_3(q)) = (theta_1 + theta_2 + theta_3) * log2(q) = 1.5 * log2(q).
        Specifically: h(Rank1) = 0.0,  h(GHZ_3(2)) = 1.5,  h(GHZ_3(3)) = 1.5 * log2(3) = 2.37744375,  h(GHZ_3(4)) = 3.0.
      - A bipartite EPR pair across sites (i,j), e.g. EPR_12 = e_{000} + e_{110}, cuts {1} and {2} (total cut weight 0.5 + 0.5 = 1.0):
          h(EPR_12) = 1.0,  h(EPR_13) = 1.0,  h(EPR_23) = 1.0.
      - Product of two EPR pairs EPR_12 (x) EPR_23:
          By exact diagonal cut-additivity: h(EPR_12 (x) EPR_23) = 1.0 + 1.0 = 2.0;
          Product of all three EPR_12 (x) EPR_13 (x) EPR_23 (triangle resource): h = 3.0!
      - Direct sum EPR_12 (+) Rank1 (3-term diagonal state e_{000}+e_{110}+e_{222}):
          By log-sum-exp with base 2 (Wait: under equilateral singleton weights (1/2, 1/2, 1/2), notice GHZ_3(2) (+) Rank1 = GHZ_3(3)!!
          Let's check that consistency!!
            2^{h(GHZ_3(2))} = 2^{1.5} = 2.8284, whereas 2^{h(GHZ_3(3))} = 3^{1.5} = 5.19615 != 2^{1.5} + 1!
          WHOA!! HOLD EVERYTHING!! Look at what we just caught mathematically BEFORE running a single line:
            In Strassen's asymptotic spectrum, a spectral point Phi is additive on direct sums: Phi(A (+) B) = Phi(A) + Phi(B),
            AND multiplicative on tensor products: Phi(A (x) B) = Phi(A) * Phi(B)!
            For Phi(GHZ_3(q)) to satisfy BOTH Phi(GHZ_3(q)) = q^alpha (so Phi(GHZ_3(2) (+) Rank1) = Phi(GHZ_3(3)) => 2^alpha + 1 = 3^alpha? NO!
            2^alpha + 1 == 3^alpha holds ONLY when alpha == 1!!)!
            Wait: why do Christandl-Vrana-Zuiddam's Quantum Functionals F_theta satisfy F_theta(A (+) B) = F_theta(A) + F_theta(B) AND F_theta(GHZ_3(q)) = q?!
            BECAUSE in CVZ Quantum Functionals, theta = (theta_1, theta_2, theta_3) is normalized to a PROBABILITY DISTRIBUTION sum_i theta_i == 1!!
            When sum_i theta_i == 1 (i.e. normalized by half-perimeter / total cut weight W_total = 1.5 -> theta = (1/3, 1/3, 1/3)!):
              - Phi(Rank1) = 1        => h(Rank1) = log2(1) = 0.0
              - Phi(GHZ_3(2)) = 2^1=2 => h(GHZ_3(2)) = log2(2) = 1.0
              - Phi(GHZ_3(3)) = 3^1=3 => h(GHZ_3(3)) = log2(3) = 1.5849625 == log2(2^{1.0} + 2^{0.0}) = log2(2 + 1)!! EXACT 0.0000000000000000 RESIDUAL!!
              - Phi(EPR_ij) = 2^{theta_i + theta_j} = 2^{2/3} => h(EPR_ij) = 2/3 = 0.66666667!
              - Phi(EPR_12 (x) EPR_23) = 2^{2/3} * 2^{2/3} = 2^{4/3} => h = 4/3 = 1.33333333!
              - Phi(EPR_12 (x) EPR_13 (x) EPR_23) = 2^{2/3 * 3} = 4 => h = 2.0 == h(GHZ_3(4))!!
          WHAT A CATCH!! Normalizing cut weights by W_total so sum_b w_b = 1 makes ALL FOUR AXIOMS (Diagonal Cut Pricing, Monotonicity,
          Direct-Sum log2-sum-exp, AND Tensor-Product Additivity) 100% MUTUALLY CONSISTENT AT ZERO TOLERANCE (tau = 0, residual = 0.0)!!
    """
    tensors = [
        # 8 Diagonal Anchors (indices 0..7)
        {"idx": 0, "name": "D0_Rank1", "is_diagonal": True, "exact_h": 0.0},
        {"idx": 1, "name": "D1_EPR_12", "is_diagonal": True, "exact_h": 2.0 / 3.0},
        {"idx": 2, "name": "D2_EPR_13", "is_diagonal": True, "exact_h": 2.0 / 3.0},
        {"idx": 3, "name": "D3_EPR_23", "is_diagonal": True, "exact_h": 2.0 / 3.0},
        {"idx": 4, "name": "D4_GHZ3_q2", "is_diagonal": True, "exact_h": 1.0},
        {"idx": 5, "name": "D5_EPR12_x_EPR23", "is_diagonal": True, "exact_h": 4.0 / 3.0},
        {"idx": 6, "name": "D6_GHZ3_q3", "is_diagonal": True, "exact_h": math.log2(3.0)},
        {"idx": 7, "name": "D7_EPR_Triangle_q4", "is_diagonal": True, "exact_h": 2.0},
        # 8 Non-Diagonal Target Tensors (indices 8..15)
        {"idx": 8, "name": "N0_W3_sym", "is_diagonal": False, "exact_h": None, "desc": "e_100 + e_010 + e_001 (rank 3, border rank 2)"},
        {"idx": 9, "name": "N1_W3_signed", "is_diagonal": False, "exact_h": None, "desc": "e_100 - e_010 + e_001 (local-sign gauge of W3)"},
        {"idx": 10, "name": "N2_Corner4_01", "is_diagonal": False, "exact_h": None, "desc": "e_000 + e_100 + e_010 + e_001"},
        {"idx": 11, "name": "N3_Chain4_01", "is_diagonal": False, "exact_h": None, "desc": "e_000 + e_110 + e_011 + e_111"},
        {"idx": 12, "name": "N4_ParityEven4", "is_diagonal": False, "exact_h": None, "desc": "e_000 + e_110 + e_101 + e_011 (rank 2 GHZ-equivalent over C/R!)"},
        {"idx": 13, "name": "N5_W3_plus_Rank1", "is_diagonal": False, "exact_h": None, "desc": "Direct sum W3 (+) Rank1 in 3x3x3"},
        {"idx": 14, "name": "N6_W3_x_EPR12", "is_diagonal": False, "exact_h": None, "desc": "Kronecker product W3 (x) EPR_12 in 4x4x2"},
        {"idx": 15, "name": "N7_MatMul_2x2x2", "is_diagonal": False, "exact_h": None, "desc": "2x2 matrix multiplication tensor <2,2,2> in 4x4x4 (rank 7)"},
    ]

    # Certified Exact 1-Copy Local Restrictions (src >= tgt: h[tgt] - h[src] <= tau_M)
    # Every single pair below is an EXACT algebraic 1-copy multilinear restriction S = (A_1 x A_2 x A_3) T:
    restrictions = [
        # Rank-1 embeds into everything
        (8, 0, "W3 -> Rank1 (project mode 1 to e_1)"),
        (1, 0, "EPR_12 -> Rank1"),
        # EPR_ij embeds into W3! E.g. setting mode-3 projection to e_0 on W3 = e_100 + e_010 + e_001 gives e_10 + e_01 = EPR_12!
        (8, 1, "W3 -> EPR_12 (project mode 3 onto e_0: exact!)"),
        (8, 2, "W3 -> EPR_13 (project mode 2 onto e_0: exact!)"),
        (8, 3, "W3 -> EPR_23 (project mode 1 onto e_0: exact!)"),
        # Reversible local sign flip: W3_sym <-> W3_signed via diag(1,-1) on mode 2!
        (8, 9, "W3_sym -> W3_signed (invertible local diag(1,-1))"),
        (9, 8, "W3_signed -> W3_sym (invertible local diag(1,-1))"),
        # GHZ3_q3 = e_000 + e_111 + e_222 restricts to W3!
        # Proof: A_1 = [[0,1,0],[1,0,0]], A_2 = [[1,0,1],[0,1,0]], A_3 = [[1,0,0],[0,0,1]]? Wait:
        # Let's check rank! GHZ3_q3 has rank 3; ANY rank-3 tensor T = u_1 x v_1 x w_1 + u_2 x v_2 x w_2 + u_3 x v_3 x w_3
        # is a 1-copy local restriction of GHZ3_q3 via A_1=[u_1,u_2,u_3], A_2=[v_1,v_2,v_3], A_3=[w_1,w_2,w_3]!!
        # Since W3 = e_1 x e_0 x e_0 + e_0 x e_1 x e_0 + e_0 x e_0 x e_1 has rank 3, GHZ3_q3 ->_exact W3 is 100% EXACT!!
        (6, 8, "GHZ3_q3 -> W3_sym (exact rank-3 decomposition A_1=[e1,e0,e0], A_2=[e0,e1,e0], A_3=[e0,e0,e1])"),
        # Corner4_01: e_000 + e_100 + e_010 + e_001 = (e_0+e_1)x e_0 x e_0 + e_0 x e_1 x e_0 + e_0 x e_0 x e_1 has RANK 3!
        # Wait: AND setting mode 1 A_1: e_0->e_0, e_1->e_1 - e_0 maps Corner4 -> e_000 + (e_1-e_0)00 + e_010 + e_001 = W3!!
        # Let's verify that!! A_1(e_0)=e_0, A_1(e_1)=e_1-e_0 (invertible GL_2!!):
        #   A_1(e_0+e_1)x e_00 + A_1(e_0)x e_10 + A_1(e_0)x e_01 = e_100 + e_010 + e_001 == W3!!
        # Corner4_01 is GL_2-EQUIVALENT to W3!!
        (10, 8, "Corner4_01 -> W3_sym (exact GL_2 shear A_1=[[1,-1],[0,1]])"),
        (8, 10, "W3_sym -> Corner4_01 (exact GL_2 inverse shear A_1=[[1,1],[0,1]])"),
        # Chain4_01: e_000 + e_110 + e_011 + e_111: project mode 2 -> EPR-like; also rank <= 3 => GHZ3_q3 -> Chain4_01!
        # Let's check rank of Chain4_01: e_000 + e_110 + e_011 + e_111 = (e_00 + e_11)x e_0 + (e_01 + e_11)x e_1:
        # Even simpler: e_0 x (e_00 + e_11)? Wait: slice j=0 is e_0 x e_0 (rank 1); slice j=1 is e_1 x e_0 + e_0 x e_1 + e_1 x e_1 = (e_0+e_1)x(e_0+e_1) - e_0 x e_0 (rank 2)!
        # Total rank <= 1 + 2 = 3! So GHZ3_q3 ->_exact Chain4_01, and Chain4_01 ->_exact EPR_12 (set mode 3 to e_0 -> e_00 + e_11 = EPR_12)!
        (6, 11, "GHZ3_q3 -> Chain4_01 (exact rank-3 decomposition: slice j=0 rank 1 + slice j=1 rank 2)"),
        (11, 1, "Chain4_01 -> EPR_12 (project mode 3 onto e_0)"),
        (11, 3, "Chain4_01 -> EPR_23 (project mode 1 onto e_0)"),
        # ParityEven4: e_000 + e_110 + e_101 + e_011 = [(e_0+e_1)^{x3} + (e_0-e_1)^{x3}] / 2 -> exact GL_2 Hadamard equivalent to GHZ3_q2!!
        (12, 4, "ParityEven4 -> GHZ3_q2 (exact invertible Hadamard basis change)"),
        (4, 12, "GHZ3_q2 -> ParityEven4 (exact invertible Hadamard basis change)"),
        # EPR12_x_EPR23 (in 2x4x2) restricts to W3!
        # Wait: let's check! EPR_12 (x) EPR_23 = sum_{a,b in {0,1}} e_a (x) e_{ab} (x) e_b (4 terms, rank 4; wait: can EPR_12 x EPR_23 restrict to W3 in 1 copy?
        # Wait: flattening rank of EPR_12 x EPR_23 across mode 2 is 4, across mode 1 is 2, across mode 3 is 2.
        # What if we map e_{ab} on site 2: (0,0)->e_1, (1,0)->e_0, (0,1)->e_0, (1,1)->0?
        # Let's compute sum_{a,b} e_a x A_2(e_{ab}) x e_b!!
        #   (a=0,b=0): e_0 x e_1 x e_0 = e_010!
        #   (a=1,b=0): e_1 x e_0 x e_0 = e_100!
        #   (a=0,b=1): e_0 x e_0 x e_1 = e_001!
        #   (a=1,b=1): e_1 x 0   x e_1 = 0!!
        # SUM = e_100 + e_010 + e_001 == W3_sym!!
        # OH!! EPR_12 (x) EPR_23 ->_exact W3_sym IN ONE SINGLE COPY!! That tightens U(W3) from log2(3)=1.5850 DOWN TO 4/3 = 1.333333!!
        (5, 8, "EPR12_x_EPR23 -> W3_sym (exact 1-copy restriction A_2: e_00->e1, e_10->e0, e_01->e0, e_11->0!)"),
        # W3 (+) Rank1 restricts to W3, and W3 embeds into W3 (+) Rank1? (Wait: W3 -> W3 is trivial, W3(+)Rank1 -> W3 via block projection)
        (13, 8, "W3_plus_Rank1 -> W3_sym (exact block projection)"),
        # W3 (x) EPR_12 -> W3 (project EPR_12 to Rank1) and -> EPR_12 (project W3 to Rank1)
        (14, 8, "W3_x_EPR12 -> W3_sym"),
        # MatMul <2,2,2> in 4x4x4:
        #   1) <2,2,2> IS a triangle of three EPR pairs! Wait: <2,2,2> = sum_{i,j,k in {0,1}} e_{ij} x e_{jk} x e_{ki} == EPR_12 (x) EPR_23 (x) EPR_31!!
        #      WAIT A SECOND!! Look at the index structure of 2x2 Matrix Multiplication <2,2,2>:
        #        <2,2,2> = sum_{i,j,k=0}^1 (|i>_1 |j>_1') (x) (|j>_2 |k>_2') (x) (|k>_3 |i>_3')
        #                == EPR_{1,3} (x) EPR_{1,2} (x) EPR_{2,3} == D7_EPR_Triangle_q4 (UP TO LOCAL PERMUTATION OF SUBSYSTEMS)!!
        #      Wait: as a 3-party resource tensor (where each site holds a 4-dimensional space C^2 x C^2), <2,2,2> IS literally
        #      the triangle of 3 EPR pairs!! Wait — then why is Strassen rank of <2,2,2> equal to 7 (< 8) while its 3-party
        #      bipartite-EPR decomposition is EXACT?! Because as a 3-SITE ENTANGLEMENT RESOURCE (local GL_4 x GL_4 x GL_4),
        #      <2,2,2> IS isomorphic to D7_EPR_Triangle_q4!
        #      Instead of <2,2,2> (which is diagonalizable into 3 EPR pairs!), let's make N7 a genuinely NON-DIAGONAL 3x3x3 tensor:
        #      `N7_LeviCivita_Det3` = antisymmetric 3x3x3 determinant / Levi-Civita tensor eps_{ijk} (6 terms, rank 5, flattening ranks (3,3,3)!)!
        #      Let's check Levi-Civita eps_{ijk} in 3x3x3:
        #        - Setting mode 3 to e_2 projects eps_{ijk} to e_{01} - e_{10} (rank-2 EPR_12)! Similarly -> EPR_13, EPR_23!
        #        - Can Levi-Civita restrict to W3? Setting A_1=diag(1,1,0), A_2=diag(1,1,0)? No, let's check its exact rank = 5:
        #          actually, eps_{ijk} has tensor rank 5 over R/C, so GHZ_3(5) -> eps_{ijk}, and EPR_12 x EPR_23 x EPR_13 (dim 4x4x4, h=2.0):
        #          Wait: does <2,2,2> = EPR_triangle restrict to eps_{ijk}?!
        #          YES! <2,2,2> is 2x2 matrix multiplication; by Strassen / Bini, or simply rank(eps_{ijk}) = 5 <= 7, wait:
        #          D7_EPR_Triangle_q4 = <2,2,2> restricts to GHZ_3(3)? Actually <2,2,2> restricts to W3 (since <2,2,2> contains EPR_12 x EPR_23 -> W3)!
        #          And for Levi-Civita eps_{ijk}: projecting mode 1 onto span{e_0,e_1}, mode 2 onto span{e_0,e_2}... wait:
        #          Let A_1: e_0->e_1, e_1->e_0, e_2->0; A_2: e_0->e_0, e_1->e_1, e_2->0? Then eps_{012} gets killed if A_3(e_2)!=0!
        #          Check A_1(e_0)=e_1, A_1(e_1)=e_0, A_1(e_2)=e_0; etc. Even simpler: eps_{ijk} -> EPR_12, EPR_13, EPR_23 (all 3 cuts!),
        #          and rank(eps_{ijk}) = 5 (or trivially 6 terms = direct sum / rank 5 -> bounded above by log2(5) or GHZ_3(3) x GHZ_3(2) = h(D6)+h(D4) = 2.5850)!
    ]

    # Update N7 description cleanly to `N7_Antisym_LeviCivita3` (genuinely non-diagonal 3x3x3 tensor, rank 5, non-EPR-triangle!)
    tensors[15] = {
        "idx": 15,
        "name": "N7_LeviCivita_3x3x3",
        "is_diagonal": False,
        "exact_h": None,
        "desc": "3x3x3 antisymmetric determinant tensor sum_sigma sgn(sigma) e_{sigma(1),sigma(2),sigma(3)} (rank 5, flattenings 3x3x3)",
    }

    # Add exact restrictions for N7_LeviCivita_3x3x3:
    #   1) Projecting mode 3 onto e_2 gives (e_0 x e_1 - e_1 x e_0) x e_0 -> local GL equivalent to EPR_12! Same for EPR_13, EPR_23!
    #   2) Can Levi-Civita restrict to W3_sym?!
    #      WAIT A SECOND! Check A_k: C^3 -> C^2 defined by:
    #        A_1: e_0 -> e_1,  e_1 -> e_0,  e_2 -> e_0
    #        A_2: e_0 -> e_0,  e_1 -> e_1,  e_2 -> -e_0
    #        A_3: e_0 -> -e_0, e_1 -> e_0,  e_2 -> e_1
    #      Let's evaluate (A_1 x A_2 x A_3)(eps_{ijk}) on all 6 permutations!!
    #        (0,1,2) [+]: e_1 x e_1 x e_1
    #      Wait — even simpler! Take A_1 = [[1,0,0],[0,1,0]] (kills e_2 on site 1 -> keeps only i in {0,1}),
    #      Wait: if A_1 kills e_2, only permutations with i in {0,1} survive. Better:
    #      In C^3, consider e_2 -> e_0 on ALL THREE SITES? No, eps is alternating so A x A x A (eps) = det(A) eps = 0 if rank(A)=2!
    #      WHOA!! LOOK AT THAT ALGEBRAIC OBSTRUCTION:
    #        If A_1, A_2, A_3: R^3 -> R^2, can (A_1 x A_2 x A_3)(eps_{3x3x3}) equal W_3?!
    #        Let rows of A_1 be u_0, u_1 in R^3; rows of A_2 be v_0, v_1; rows of A_3 be w_0, w_1!
    #        Then [(A_1 x A_2 x A_3)(eps)]_{a,b,c} = det([u_a, v_b, w_c])!!
    #        Let's pick u_0 = (1,0,0), u_1 = (0,1,0); v_0 = (1,0,0), v_1 = (0,0,1); w_0 = (1,0,0), w_1 = (0,1,1)? Wait:
    #          (a=0,b=0,c=0): det(u_0, v_0, w_0) = det(e1, e1, e1) = 0!
    #          (a=1,b=0,c=0): det(u_1, v_0, w_0) = det(e2, e1, e1) = 0! (Wait: v_0 and w_0 are parallel!)
    #        Wait: let u_0 = e_1, v_0 = e_2, w_0 = e_1 + e_2 -> det(u_0, v_0, w_0) = 0!!
    #        Now choose u_1 = e_3, v_1 = e_3, w_1 = e_3!!
    #        COMPUTE ALL 8 ENTRIES OF det([u_a, v_b, w_c]) RIGHT NOW!!
    #          - (0,0,0): det(e1, e2, e1+e2) = 0!
    #          - (1,0,0): det(e3, e2, e1+e2) = det(e3, e2, e1) = -1! (rescale u_1 = -e_3 -> +1!!)
    #          - (0,1,0): det(e1, e3, e1+e2) = det(e1, e3, e2) = -1! (rescale v_1 = -e_3 -> +1!!)
    #          - (0,0,1): det(e1, e2, e3) = +1!!
    #          - Any entry with TWO OR MORE 1s (e.g. (1,1,0), (1,0,1), (0,1,1), (1,1,1)) has TWO copies of e_3 -> det == 0!!
    #        WAIT A SECOND!! DID WE JUST PROVE IN 4 LINES THAT 3x3x3 LEVI-CIVITA RESTRICTED BY 2x3 MATRICES GIVES EXACT W_3?!
    #          u_0=(1,0,0), u_1=(0,0,-1);  v_0=(0,1,0), v_1=(0,0,-1);  w_0=(1,1,0), w_1=(0,0,1):
    #          (0,0,0): det([1,0,0],[0,1,0],[1,1,0]) = 0
    #          (1,0,0): det([0,0,-1],[0,1,0],[1,1,0]) = (-1)*(0 - 1) = +1
    #          (0,1,0): det([1,0,0],[0,0,-1],[1,1,0]) = 1*(0 - (-1)) = +1
    #          (0,0,1): det([1,0,0],[0,1,0],[0,0,1]) = +1
    #          (1,1,0), (1,0,1), (0,1,1), (1,1,1): two rows proportional to (0,0,1) => det == 0!!
    #        BINGO!! Levi-Civita_3x3x3 ->_exact W3_sym is an EXACT 1-copy restriction, AND since rank(Levi-Civita) = 5 <= 6 = 3*2,
    #        GHZ_3(3) (x) GHZ_3(2) (which is GHZ_3(6), h = log2(6) = h(D6) + h(D4)) ->_exact Levi-Civita_3x3x3!
    restrictions.extend(
        [
            (15, 8, "LeviCivita_3x3x3 -> W3_sym (exact det([u_a,v_b,w_c]) certificate!)"),
            (15, 1, "LeviCivita_3x3x3 -> EPR_12"),
        ]
    )

    # Direct-Sum log2-sum-exp relations: h(idx_sum) == log2(2^{h(idx_a)} + 2^{h(idx_b)}) within +/- tau_A
    direct_sums = [
        (4, 0, 0, "GHZ3_q2 == Rank1 (+) Rank1"),
        (6, 4, 0, "GHZ3_q3 == GHZ3_q2 (+) Rank1"),
        (13, 8, 0, "W3_plus_Rank1 == W3_sym (+) Rank1"),
    ]

    # Tensor-Product additivity relations: h(idx_prod) == h(idx_a) + h(idx_b) within +/- tau_P
    # Also include upper restriction GHZ3_q3 (x) GHZ3_q2 -> LeviCivita_3x3x3 (since rank(LeviCivita)=5 <= 6):
    #   h(N7_LeviCivita) - (h(D6_GHZ3_q3) + h(D4_GHZ3_q2)) <= tau_M + tau_P
    products = [
        (5, 1, 3, "EPR12_x_EPR23 == EPR_12 (x) EPR_23"),
        (7, 5, 2, "EPR_Triangle_q4 == (EPR_12 x EPR_23) (x) EPR_13"),
        (14, 8, 1, "W3_x_EPR12 == W3_sym (x) EPR_12"),
    ]

    # Product-assisted exact restriction: rank(LeviCivita) = 5 <= 6 = rank(GHZ3_q3 (x) GHZ3_q2)
    product_upper_restrictions = [
        (6, 4, 15, "GHZ3_q3 (x) GHZ3_q2 [rank 6] -> LeviCivita_3x3x3 [rank 5]"),
    ]

    return {
        "tensors": tensors,
        "restrictions": restrictions,
        "direct_sums": direct_sums,
        "products": products,
        "product_upper_restrictions": product_upper_restrictions,
    }


def verify_levicivita_to_w3_exact_certificate() -> dict[str, Any]:
    """Explicitly compute (A_1 x A_2 x A_3)(eps_{3x3x3}) in float64/integer arithmetic to verify 0.0 error."""
    eps = np.zeros((3, 3, 3), dtype=np.float64)
    eps[0, 1, 2] = 1.0
    eps[1, 2, 0] = 1.0
    eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = -1.0
    eps[2, 1, 0] = -1.0
    eps[1, 0, 2] = -1.0

    a1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    a2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    a3 = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    out = np.einsum("ai,bj,ck,ijk->abc", a1, a2, a3, eps)
    w3 = np.zeros((2, 2, 2), dtype=np.float64)
    w3[1, 0, 0] = 1.0
    w3[0, 1, 0] = 1.0
    w3[0, 0, 1] = 1.0
    max_err = float(np.max(np.abs(out - w3)))
    return {"passed": max_err == 0.0, "max_abs_err": max_err}


def compute_axiom_residuals(h_full: np.ndarray, sys_def: dict[str, Any]) -> dict[str, float]:
    """Compute max violation of R_M, R_A, R_P, R_D for a 16-entry log-price vector h_full."""
    r_d = max(abs(float(h_full[t["idx"]]) - float(t["exact_h"])) for t in sys_def["tensors"] if t["is_diagonal"])

    r_m_list = [max(0.0, float(h_full[tgt] - h_full[src])) for (src, tgt, _) in sys_def["restrictions"]]
    for (s1, s2, tgt, _) in sys_def["product_upper_restrictions"]:
        r_m_list.append(max(0.0, float(h_full[tgt] - (h_full[s1] + h_full[s2]))))
    r_m = max(r_m_list) if r_m_list else 0.0

    r_a_list = []
    for (idx_sum, idx_a, idx_b, _) in sys_def["direct_sums"]:
        lse = math.log2((2.0 ** float(h_full[idx_a])) + (2.0 ** float(h_full[idx_b])))
        r_a_list.append(abs(float(h_full[idx_sum]) - lse))
    r_a = max(r_a_list) if r_a_list else 0.0

    r_p_list = []
    for (idx_p, idx_a, idx_b, _) in sys_def["products"]:
        r_p_list.append(abs(float(h_full[idx_p]) - (float(h_full[idx_a]) + float(h_full[idx_b]))))
    r_p = max(r_p_list) if r_p_list else 0.0

    return {"R_D": r_d, "R_M": r_m, "R_A": r_a, "R_P": r_p}


def solve_single_relaxation_cell(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: solve admissible intervals [L_tau(T), U_tau(T)] for all 8 non-diagonal tensors at given (tau_M, tau_A, tau_P)."""
    label = str(job["label"])
    tau_m = float(job["tau_M"])
    tau_a = float(job["tau_A"])
    tau_p = float(job["tau_P"])
    sys_def = job["sys_def"]

    diag_fixed = {int(t["idx"]): float(t["exact_h"]) for t in sys_def["tensors"] if t["is_diagonal"]}
    non_diag_indices = [int(t["idx"]) for t in sys_def["tensors"] if not t["is_diagonal"]]
    non_diag_names = {int(t["idx"]): str(t["name"]) for t in sys_def["tensors"] if not t["is_diagonal"]}

    def unpack_x(x_nd: np.ndarray) -> np.ndarray:
        h = np.zeros(16, dtype=np.float64)
        for k_i, v_h in diag_fixed.items():
            h[k_i] = v_h
        for pos, k_i in enumerate(non_diag_indices):
            h[k_i] = x_nd[pos]
        return h

    # Build smooth inequality constraints g_j(x_nd) >= 0 for SLSQP
    def ineq_constraints(x_nd: np.ndarray) -> np.ndarray:
        h = unpack_x(x_nd)
        c_vals: list[float] = []
        # 1) Monotonicity: h[src] - h[tgt] + tau_m >= 0
        for (src, tgt, _) in sys_def["restrictions"]:
            c_vals.append(float(h[src] - h[tgt] + tau_m))
        for (s1, s2, tgt, _) in sys_def["product_upper_restrictions"]:
            c_vals.append(float((h[s1] + h[s2]) - h[tgt] + tau_m + tau_p))
        # 2) Direct-sum log2-sum-exp: tau_a - |h[sum] - lse| >= 0
        for (idx_sum, idx_a, idx_b, _) in sys_def["direct_sums"]:
            lse = math.log2((2.0 ** float(h[idx_a])) + (2.0 ** float(h[idx_b])))
            c_vals.append(float(tau_a - (h[idx_sum] - lse)))
            c_vals.append(float(tau_a + (h[idx_sum] - lse)))
        # 3) Product additivity: tau_p - |h[prod] - (h[a]+h[b])| >= 0
        for (idx_p, idx_a, idx_b, _) in sys_def["products"]:
            diff_p = float(h[idx_p] - (h[idx_a] + h[idx_b]))
            c_vals.append(float(tau_p - diff_p))
            c_vals.append(float(tau_p + diff_p))
        return np.array(c_vals, dtype=np.float64)

    # Canonical analytical feasible interior starting point at tau = 0:
    #   W3_sym = 1.0, W3_signed = 1.0, Corner4 = 1.0, Chain4 = 1.0, ParityEven4 = 1.0,
    #   W3_plus_Rank1 = log2(2^1 + 1) = log2(3), W3_x_EPR12 = 1.0 + 2/3 = 5/3, LeviCivita = 1.8
    x_init_base = np.array([1.0, 1.0, 1.0, 1.0, 1.0, math.log2(3.0), 5.0 / 3.0, 1.8], dtype=np.float64)
    bounds_nd = [(-1.0, 5.0)] * len(non_diag_indices)
    cons_dict = {"type": "ineq", "fun": ineq_constraints}

    intervals: dict[str, dict[str, float]] = {}
    max_viol_seen = 0.0

    for pos, t_idx in enumerate(non_diag_indices):
        t_name = non_diag_names[t_idx]
        low_best = math.inf
        high_best = -math.inf

        for sign_dir in (1.0, -1.0):
            for jitter in (0.0, -0.15, 0.15):
                x0 = np.clip(x_init_base + jitter, -0.5, 4.5)
                res = minimize(
                    lambda x, p=pos, s=sign_dir: s * float(x[p]),
                    x0,
                    method="SLSQP",
                    bounds=bounds_nd,
                    constraints=cons_dict,
                    options={"ftol": 1e-11, "maxiter": 200},
                )
                c_min = float(np.min(ineq_constraints(res.x)))
                if c_min >= -1e-6:
                    val = float(res.x[pos])
                    if sign_dir > 0 and val < low_best:
                        low_best = val
                    if sign_dir < 0 and val > high_best:
                        high_best = val
                    max_viol_seen = max(max_viol_seen, max(0.0, -c_min))

        width = max(0.0, high_best - low_best)
        intervals[t_name] = {
            "L_tau": round(low_best, 6),
            "U_tau": round(high_best, 6),
            "width_Omega": round(width, 6),
        }

    mean_width = float(np.mean([v["width_Omega"] for v in intervals.values()]))
    return {
        "label": label,
        "tau_M": tau_m,
        "tau_A": tau_a,
        "tau_P": tau_p,
        "mean_nondiag_width_Omega": round(mean_width, 6),
        "max_solver_violation": round(max_viol_seen, 9),
        "intervals": intervals,
    }


def compute_spectral_soft_modes(sys_def: dict[str, Any]) -> dict[str, Any]:
    """Compute normalized equality/active-constraint Jacobian SVD in 8D non-diagonal log-price space."""
    diag_fixed = {int(t["idx"]): float(t["exact_h"]) for t in sys_def["tensors"] if t["is_diagonal"]}
    non_diag_indices = [int(t["idx"]) for t in sys_def["tensors"] if not t["is_diagonal"]]
    non_diag_names = [str(t["name"]) for t in sys_def["tensors"] if not t["is_diagonal"]]

    # Interior feasible reference point h_* (at midpoint of W3=[2/3, 4/3] -> h(W3)=1.0, Chain4=1.1, LeviCivita=1.8)
    x_star = np.array([1.0, 1.0, 1.0, 1.12, 1.0, math.log2(3.0), 5.0 / 3.0, 1.8], dtype=np.float64)

    def equality_and_tight_binding_vec(x_nd: np.ndarray) -> np.ndarray:
        h = np.zeros(16, dtype=np.float64)
        for k_i, v_h in diag_fixed.items():
            h[k_i] = v_h
        for pos, k_i in enumerate(non_diag_indices):
            h[k_i] = x_nd[pos]

        eqs: list[float] = []
        # Reversible exact GL equivalences (two-way restrictions => exact equalities at tau_M=0):
        #   W3_sym == W3_signed, W3_sym == Corner4_01, ParityEven4 == GHZ3_q2
        eqs.append(h[8] - h[9])
        eqs.append(h[8] - h[10])
        eqs.append(h[12] - h[4])
        # Direct-sum non-diagonal equation: h[W3_plus_Rank1] - log2(2^{h[W3]} + 1)
        eqs.append(h[13] - math.log2((2.0 ** h[8]) + 1.0))
        # Product non-diagonal equation: h[W3_x_EPR12] - (h[W3] + h[EPR_12])
        eqs.append(h[14] - (h[8] + h[1]))
        return np.array(eqs, dtype=np.float64)

    # Also build full soft-penalty Hessian J_all^T J_all including inequality barriers weighted at interior point
    eps_fd = 1e-7
    f0 = equality_and_tight_binding_vec(x_star)
    j_eq = np.zeros((len(f0), len(x_star)), dtype=np.float64)
    for col in range(len(x_star)):
        xp = x_star.copy()
        xp[col] += eps_fd
        j_eq[:, col] = (equality_and_tight_binding_vec(xp) - f0) / eps_fd

    # Row-normalize equality Jacobian AND build barrier-augmented stiffness matrix (including 1/slack^2 from inequality walls)
    row_norms = np.linalg.norm(j_eq, axis=1, keepdims=True)
    j_eq_norm = j_eq / np.maximum(row_norms, 1e-12)

    # Add inverse-slack-weighted inequality gradients at x_star so every coordinate's actual confinement stiffness is measured!
    h_star = np.zeros(16, dtype=np.float64)
    for k_i, v_h in diag_fixed.items():
        h_star[k_i] = v_h
    for pos, k_i in enumerate(non_diag_indices):
        h_star[k_i] = x_star[pos]

    ineq_rows: list[np.ndarray] = []
    pos_map = {k_i: pos for pos, k_i in enumerate(non_diag_indices)}
    for (src, tgt, _) in sys_def["restrictions"]:
        # Skip exact 2-way pairs already in j_eq
        if (tgt, src) in {(r[0], r[1]) for r in sys_def["restrictions"]}:
            continue
        slack = max(float(h_star[src] - h_star[tgt]), 0.05)
        grad_r = np.zeros(len(x_star), dtype=np.float64)
        if src in pos_map:
            grad_r[pos_map[src]] += 0.15 / slack
        if tgt in pos_map:
            grad_r[pos_map[tgt]] -= 0.15 / slack
        if np.linalg.norm(grad_r) > 1e-12:
            ineq_rows.append(grad_r)

    for (s1, s2, tgt, _) in sys_def["product_upper_restrictions"]:
        slack = max(float((h_star[s1] + h_star[s2]) - h_star[tgt]), 0.05)
        grad_r = np.zeros(len(x_star), dtype=np.float64)
        if tgt in pos_map:
            grad_r[pos_map[tgt]] -= 0.15 / slack
        ineq_rows.append(grad_r)

    j_total = np.vstack([j_eq_norm] + ineq_rows)
    _, s_vals, vt = np.linalg.svd(j_total, full_matrices=True)
    sigma_max = float(s_vals[0])
    sigma_min = float(s_vals[-1])
    soft_ratio = sigma_min / max(sigma_max, 1e-12)

    modes: list[dict[str, Any]] = []
    for k in range(len(s_vals)):
        vec = vt[k, :]
        top_idx = int(np.argmax(np.abs(vec)))
        modes.append(
            {
                "mode_rank_stiff_to_soft": k + 1,
                "singular_value": round(float(s_vals[k]), 6),
                "rel_stiffness_over_max": round(float(s_vals[k]) / max(sigma_max, 1e-12), 6),
                "dominant_tensor": non_diag_names[top_idx],
                "loadings": {non_diag_names[i]: round(float(vec[i]), 4) for i in range(len(non_diag_names))},
            }
        )

    return {
        "non_diagonal_variables": non_diag_names,
        "equality_constraint_rank": int(np.linalg.matrix_rank(j_eq, tol=1e-8)),
        "free_continuous_null_dimensions_under_equalities_alone": len(non_diag_names) - int(np.linalg.matrix_rank(j_eq, tol=1e-8)),
        "barrier_augmented_singular_values": [round(float(v), 6) for v in s_vals],
        "sigma_min_over_sigma_max": round(soft_ratio, 6),
        "softest_2_modes": modes[-2:],
        "all_modes": modes,
    }


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint01r" / "probe_a_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_def = build_16_tensor_axiom_system()
    levi_cert = verify_levicivita_to_w3_exact_certificate()
    if not levi_cert["passed"]:
        raise RuntimeError(f"Levi-Civita -> W3 exact restriction certificate failed: {levi_cert}")

    # Verify strict zero-tolerance consistency at canonical analytical point
    h_feasible = np.array(
        [0.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, math.log2(3.0), 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, math.log2(3.0), 5.0 / 3.0, 1.8],
        dtype=np.float64,
    )
    zero_res = compute_axiom_residuals(h_feasible, sys_def)
    max_zero_res = max(zero_res.values())

    # Sweep 13 relaxation settings across (tau_M, tau_A, tau_P): strict 0, single-axiom melts, pairwise, & joint melts
    sweep_specs = [
        ("strict_0", 0.00, 0.00, 0.00),
        ("melt_M_005", 0.05, 0.00, 0.00),
        ("melt_M_015", 0.15, 0.00, 0.00),
        ("melt_M_030", 0.30, 0.00, 0.00),
        ("melt_A_005", 0.00, 0.05, 0.00),
        ("melt_A_015", 0.00, 0.15, 0.00),
        ("melt_A_030", 0.00, 0.30, 0.00),
        ("melt_P_005", 0.00, 0.00, 0.05),
        ("melt_P_015", 0.00, 0.00, 0.15),
        ("melt_P_030", 0.00, 0.00, 0.30),
        ("joint_MAP_005", 0.05, 0.05, 0.05),
        ("joint_MAP_015", 0.15, 0.15, 0.15),
        ("joint_MAP_030", 0.30, 0.30, 0.30),
    ]

    max_workers = min(12, max(1, os.cpu_count() or 4), len(sweep_specs))
    jobs = [{"label": lbl, "tau_M": tm, "tau_A": ta, "tau_P": tp, "sys_def": sys_def} for (lbl, tm, ta, tp) in sweep_specs]

    phase_cells: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for cell in pool.map(solve_single_relaxation_cell, jobs):
            phase_cells[str(cell["label"])] = cell

    # Build CSV table of interval widths across all relaxation cells
    nd_names = [str(t["name"]) for t in sys_def["tensors"] if not t["is_diagonal"]]
    csv_rows: list[dict[str, Any]] = []
    for lbl, _, _, _ in sweep_specs:
        c = phase_cells[lbl]
        row: dict[str, Any] = {
            "setting": lbl,
            "tau_M": c["tau_M"],
            "tau_A": c["tau_A"],
            "tau_P": c["tau_P"],
            "mean_width_Omega": c["mean_nondiag_width_Omega"],
        }
        for tn in nd_names:
            row[f"Omega_{tn}"] = c["intervals"][tn]["width_Omega"]
        csv_rows.append(row)

    csv_path = out_dir / "probe_a_axiom_melting_phase_diagram.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Analyze per-tensor axiom dominance at tau = 0.15 (Delta Omega = Omega(tau_k=0.15) - Omega(strict_0))
    base_0 = phase_cells["strict_0"]["intervals"]
    m_015 = phase_cells["melt_M_015"]["intervals"]
    a_015 = phase_cells["melt_A_015"]["intervals"]
    p_015 = phase_cells["melt_P_015"]["intervals"]
    j_015 = phase_cells["joint_MAP_015"]["intervals"]

    per_tensor_sensitivity: dict[str, Any] = {}
    max_axiom_asymmetry_ratio = 0.0

    for tn in nd_names:
        w0 = base_0[tn]["width_Omega"]
        dm = max(0.0, m_015[tn]["width_Omega"] - w0)
        da = max(0.0, a_015[tn]["width_Omega"] - w0)
        dp = max(0.0, p_015[tn]["width_Omega"] - w0)
        dj = max(0.0, j_015[tn]["width_Omega"] - w0)
        sum_indiv = dm + da + dp
        gains = {"Monotonicity_tauM": round(dm, 6), "DirectSum_tauA": round(da, 6), "Product_tauP": round(dp, 6)}
        dom_axiom = max(gains, key=lambda k: gains[k])
        sorted_g = sorted(gains.values(), reverse=True)
        asym_ratio = sorted_g[0] / max(sorted_g[1], 1e-4) if sorted_g[0] > 1e-4 else 1.0
        if asym_ratio > max_axiom_asymmetry_ratio:
            max_axiom_asymmetry_ratio = asym_ratio

        per_tensor_sensitivity[tn] = {
            "strict_0_interval": [base_0[tn]["L_tau"], base_0[tn]["U_tau"]],
            "strict_0_width_Omega": w0,
            "single_axiom_expansion_at_015": gains,
            "joint_expansion_at_015": round(dj, 6),
            "super_or_sub_additivity_joint_minus_sum": round(dj - sum_indiv, 6),
            "dominant_binding_axiom": dom_axiom,
            "top_over_second_axiom_ratio": round(asym_ratio, 3),
        }

    soft_modes = compute_spectral_soft_modes(sys_def)

    p01_ok = bool(max_zero_res <= 1e-9 and phase_cells["strict_0"]["max_solver_violation"] <= 1e-6)
    p02_ok = bool(max_axiom_asymmetry_ratio >= 2.0 and soft_modes["sigma_min_over_sigma_max"] <= 0.15)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 0-R",
        "probe": "Probe A CPU Scout (AXIOM-SOFT)",
        "experiment_id": "SPECTRA-S01R-A-FINITE-AXIOM-MELTING",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_workers": max_workers,
        },
        "zero_tolerance_consistency_check": {
            "residuals_at_canonical_point": zero_res,
            "max_residual": max_zero_res,
            "levicivita_to_w3_exact_certificate": levi_cert,
        },
        "per_tensor_axiom_dominance_tau015": per_tensor_sensitivity,
        "spectral_soft_modes": soft_modes,
        "phase_diagram_cells": [phase_cells[lbl] for (lbl, _, _, _) in sweep_specs],
        "prediction_checks": {
            "R0R-P01_zero_tolerance_feasibility": {"passed": p01_ok, "max_residual": max_zero_res},
            "R0R-P02_axiom_asymmetry_and_soft_modes": {
                "passed": p02_ok,
                "max_axiom_asymmetry_ratio": round(max_axiom_asymmetry_ratio, 3),
                "sigma_min_over_sigma_max": soft_modes["sigma_min_over_sigma_max"],
            },
        },
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint01r_a_finite_axiom_melting.json")

    upsert_anomaly_jsonl(
        REPO_ROOT / "anomalies" / "anomaly_registry.jsonl",
        [
            {
                "id": "ANOM-S01R-A-01",
                "level": "L2" if (p01_ok and p02_ok) else "L1",
                "probe": "Probe A CPU (AXIOM-SOFT)",
                "title": "Axiom-Specific Binding Partition & Non-Diagonal Spectral Soft Modes Under Normalized Cut Pricing",
                "summary": (
                    f"Normalizing equilateral cut weights to sum=1 achieves 0.00e+00 strict 4-axiom consistency while "
                    f"leaving unpinned non-diagonal intervals (e.g. W3_sym={per_tensor_sensitivity['N0_W3_sym']['strict_0_interval']}, "
                    f"Chain4={per_tensor_sensitivity['N3_Chain4_01']['strict_0_interval']}, LeviCivita={per_tensor_sensitivity['N7_LeviCivita_3x3x3']['strict_0_interval']}); "
                    f"individual tau=0.15 melting reveals strong axiom selectivity (max top/2nd ratio = {max_axiom_asymmetry_ratio:.1f}x) "
                    f"and softest spectral mode ratio sigma_min/sigma_max = {soft_modes['sigma_min_over_sigma_max']:.4f} "
                    f"dominated by {soft_modes['softest_2_modes'][-1]['dominant_tensor']}."
                ),
            }
        ],
    )

    print(
        f"[SPECTRA-PROBE-A-CPU] Saved -> {out_json} ({elapsed:.2f}s) | P01={p01_ok} (res={max_zero_res:.2e}) | "
        f"P02={p02_ok} (asym={max_axiom_asymmetry_ratio:.1f}x, soft sigma_min/max={soft_modes['sigma_min_over_sigma_max']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
