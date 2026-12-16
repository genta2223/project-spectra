# Project SPECTRA — Post-Audit Research & Paper Requirements

- **Audit Status**: `LOCKED_STAGE3_COMPLETE` (`publication_current_status: FROZEN`, `publication_recommendation: READY_FOR_USER_UNFREEZE_DECISION`)
- **Base Commit**: `c23569a9af2917d6da2afceabca4f7d2a4e94897`
- **Novelty Score**: `7 / 10` (`world_first_claimed: false`, `new_gpu_experiment_required: false`, `sprint43_exploration: NO_GO`)

---

## 1. 統合実証論文の構成案（1 本構成）
- **仮タイトル**: *Functional–Geometric Role Asymmetry in Masked Transformers: Common-Descent Geometry and Direction-Selective Tangent Responses*
- **章立て案**:
  1. **Introduction & Scope**: 256 入力合成ブール・ルーティング課題（`Task_X`）上の 8 ヘッド・マスク付き Transformer（`REF: 2L×4H`, `DEEP: 4L×2H`, `d_model=64`）におけるパラメータ幾何（common-descent dual regret）と機能接線応答（singleton tangent Gram）の乖離を定式化。
  2. **Structural Preliminaries (`N01`, `N02`, `N03`)**:
     - `N01` (`STRUCTURAL_LEMMA`): バイアスなし pre-projection マスク付き Attention における厳密対角支持分離（$G^{(A)} = \operatorname{diag}(a_0,\dots,a_7)$）。
     - `N02` (`OPTIMIZATION_BACKGROUND`): 等重み平均 $u$ と最適共通降下方向 $p^*$ の比較および $R_{\mathrm{mean}}$ 挙動。
     - `N03` (`DIAGNOSTIC_METHOD`): モジュール別 Dual-Regret 分解（$D_U, \mathcal{C}_{\mathrm{mod}}, Q_m, L_m, \beta_{\mathrm{bdry}}$）と Exact Rational KKT 認証。
  3. **Primary Contribution 1 — Functional–Geometric Role Asymmetry (`N06`, `N4`, `78/100`)**:
     - Step 2000 の 3/4 モデルで、`ATTN` は機能接線エネルギー占有率が極小（$q_A(p^*) \le 0.05$: `0.0113..0.0431`）であるにもかかわらず、モジュール間 Dual-Regret の主要因（$\mathcal{R}_A / \mathcal{R}_{\mathrm{mod}} \ge 0.40$: `0.5033..0.8118`）を占める。
     - **先行研究との定量識別（Analysis A・B）**:
       - Recon / PCGrad / DTME-MTL（Jeong & Yoon, ICCV 2025）型の pairwise negative cosine 衝突指標に対し、`ATTN` は全 8 CP で $C_A^{\mathrm{pair}} = 0, C_A^{\mathrm{severity}} = 0$（pairwise conflict 完全ゼロ）でありながら高 Dual-Regret を示す。
       - 単純な勾配エネルギー規模 $s_A^{\mathrm{grad}}$（3 モジュール中最小: `0.1648..0.2362`）に対し、3/4 モデルで $r_A / s_A^{\mathrm{grad}} = 2.13\times \text{〜} 4.93\times$ の増幅を示し、閉形式 $\mathcal{R}_A = \sum_i a_i (p_i^* - p_{A,i}^*)^2$ で混合係数不一致の寄与を厳密分解。
  4. **Primary Contribution 2 — Direction-Selective Functional Dominance (`N04 + N05`, `N3`, `66/100` & `75/100`)**:
     - `N04`（正の構成要素）: 最適共通降下方向 $p^*$ では 4/4 モデル（`REF`/`DEEP` 双方）で共有層（`EMBED_LN + MLP`）が機能接線応答を支配（$q_S(p^*) \ge 0.95$, $\mathcal{T}_{S/A}(p^*) \ge 3.0$、厳密有理数二乗不等式で認証）。
     - `N05`（方向選択性・崩壊 witness）: 共有層支配は勾配張る空間全体で一様ではなく、符号付き単位球上では全 4/4 モデルで $q_S(p) \le 0.80$（最小 `0.0874`）へ崩壊する厳密有理数 witness が存在する。
  5. **Formation Supplements & Negative/Inconclusive Boundaries (`N07`, `N08`, `N10`)**:
     - `N08`: Step 500 での早期共有支配（3/3）および `DEEP` での層ブロック整列仮説 $B_{\mathrm{layer}} \ge 0.10$ の反証（0/2）。
     - `N07`: 軌道分離 `R40-P04` の反証（1/3）および `R41-P06` の厳密判定不能（`NOT_TESTED`）をそのまま公開。
     - `N10`: SGF 4 層統合は補助的説明枠組み（`SUPPORTING_EXPLANATORY_FRAMEWORK`）として位置づけ。
  6. **Reproducibility Appendix (`N09`, `N0`, `26/100`)**:
     - 修正済み有理数 $LDL^\top$ PSD・Exact Rational KKT（68/68 QP 認証）・Canonical Rational Gram の再現手順と SHA-256 マニフェスト。

---

## 2. Analysis C で判明した `energy` vs `coherent` の正直な適用限界
- **両定義で頑健な結果**:
  - `N04`（最適方向 $p^*$ の共有層支配 $\ge 0.95$）: `energy` 定義 **4/4**・`coherent` 定義 **4/4** で完全一貫。
  - `N05` の **符号付き線形包崩壊（$\le 0.80$）**: `energy` 定義 **4/4**・`coherent` 定義 **4/4** で完全一貫（`5339_DEEP` は `0.0874` / `0.1244`）。
- **定義依存性が生じる結果（事後差し替え禁止・本文明記必須）**:
  - `N05` の **単体 $\Delta_8$ witness（$< 0.90$）**: `energy` 定義（$q_S^{\mathrm{energy}} = p^\top (K_E + K_M) p / p^\top (K_E + K_M + K_A) p$）では **2/4 モデル**（`5338_REF: 0.8489`, `5339_REF: 0.8986`）が `< 0.90` となるが、`coherent` 定義（交差項 $2 p^\top W_E^\top W_M p$ を含む $K_S$）では `EMBED_LN–MLP` 間の建設的干渉（`cross_ratio = +0.41..+0.85`）により **0/4 モデル**（すべて `>= 0.9121`）となる。
  - したがって、単体上の `< 0.90` 反証は「**エネルギー和定義 $q_S^{\mathrm{energy}}$ に依存する結果**」として限定記載し、定義不変な方向選択性の主証拠としては **符号付き線形包での崩壊（両定義 4/4）** を中心に据えること。

---

## 3. 禁止される過大主張リスト（Prohibited Overclaims）
1. **「世界初（World-First）」の主張禁止**: `world_first_claimed = false`、`novelty_score = 7/10` の現実的位置づけを維持すること。
2. **大規模言語モデル・非マスク Attention・実世界タスクへの一般化禁止**: すべての実証は 256 入力ブール・ルーティング課題（`Task_X`）上の 8 ヘッド `d_model=64` マスク付き Transformer（バイアスなし Attention）に限定される。
3. **8 チェックポイントからの統計的有意性（p 値）主張禁止**: 2 シード × 2 アーキテクチャ × 2 ステップの 8 CP は独立標本ではない。
4. **FGRA の普遍性主張禁止**: `seed_5339_DEEP_step2000` では $q_A(p^*) = 0.0147 \le 0.05$ だが $\mathcal{R}_A / \mathcal{R}_{\mathrm{mod}} = 0.1653 < 0.40$ であり、3/4 成立であることを明記すること。
5. **Functional Gram の 9-mask 全体評価との混同禁止**: $K_E, K_M, K_A$ は **8 singleton masks × 256 inputs = 2,048 次元** 上で評価されており、Full mask は除外されている。
6. **反証・未判定結果の隠蔽または数値診断による上書き禁止**: `R39-P03`, `R39-P05`, `R40-P04`, `R41-P03` の `FALSIFIED`、および `R41-P06` の `NOT_TESTED`（任意 F08 の 255-support 数値スキャンは参考診断のみ）をそのまま保持すること。
7. **未解凍段階での `.tex` / `.pdf` 生成禁止**: 論文化凍結（`publication_current_status: FROZEN`）はユーザーの明示的解凍決定まで継続する。
