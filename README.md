# Perovskite PCE Prediction Pipeline — V3

A multi-branch machine learning pipeline for predicting the **Power Conversion Efficiency (PCE)** of perovskite solar cells.

---

## Architecture

The pipeline fuses two complementary feature streams through a kernel-based approach, then ensembles multiple models via stacking.

```
CSV Data
   │
   ├─► ALIGNN Features (X_alignn) ──► K_S  (Structural Kernel) ─┐
   │                                                              ├─► K_fused ─► KernelRidge
   └─► Process Features (X_process) ──► K_P  (Process Kernel)  ─┘
            │
            ├─► Ridge
            ├─► Random Forest  (+ sample_weight for high-PCE samples)
            ├─► Gradient Boosting  (PowerTransformer target)
            ├─► MLP  (256 → 128 → 64 → 1)
            │
            └─► Stacking Ensemble
                  RF + GB + MLP → 5-fold OOF → Ridge meta-learner
                                                      │
                                               Quantile GB (q10 / q50 / q90)
```

---

## Feature Streams

**Structural (K_S)** — built from ALIGNN atom, bond, and angle embeddings, combined as a weighted RBF kernel:

```
K_S = w_atom · K_atom + w_bond · K_bond + w_angle · K_angle
      (0.40)             (0.35)             (0.25)
```

**Process (K_P)** — built from experimental parameters (annealing temperatures, layer sequences, cell geometry) via an RBF kernel.

**Fused Kernel:**

```
K_fused = (α · K_S + β · K_P) / (α + β)     α=0.15, β=0.70
```

---

## MLP

A four-layer feedforward network:

```
Linear(D, 256) → BatchNorm → ReLU → Dropout(0.30)
Linear(256, 128) → BatchNorm → ReLU → Dropout(0.30)
Linear(128, 64)  → BatchNorm → ReLU → Dropout(0.20)
Linear(64, 1)
```

Trained with **AdamW**, `ReduceLROnPlateau` scheduling, gradient clipping, and early stopping (patience = 25).

---

## Stacking Ensemble

Three base models are trained with **5-fold cross-validation** to produce out-of-fold (OOF) predictions. Each fold fits an independent `PowerTransformer` on the target to prevent leakage. A **Ridge meta-learner** (`positive=True`) combines the OOF predictions. Final base models are retrained on the full training set before generating test predictions.

```
Base models:  RF | GB | MLP
              ↓    ↓    ↓
         OOF predictions (5-fold, leak-free)
              └────────────┘
                    ↓
             Ridge meta-learner
                    ↓
              Final prediction
```



