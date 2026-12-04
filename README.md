# Supporting Data for FLBKD-DA-SAE

**Manuscript:** Bidirectional knowledge distillation in federated learning with dynamic attention-enhanced stacked auto-encoder for image classification

**Authors:** Huiling Wang and Jun Sun

## Data files

  --------------------------------------------------------------------------------------------------------------------------------
  File                           Description                                                             Manuscript reference
  ------------------------------ ----------------------------------------------------------------------- -------------------------
  `ablation_results.csv`         Ablation experiment results                                             Tables 5--7 and Fig. 10

  `parameter_sensitivity.csv`    Hyperparameter sensitivity results                                      Figs. 5--9 and Table 4

  `convergence_results(1).csv`   Accuracy over sampled communication rounds on Fashion-MNIST and MNIST   Fig. 11

  `classification_results.csv`   Classification accuracy comparison on four datasets                     Table 8
  --------------------------------------------------------------------------------------------------------------------------------

## Data conventions

Accuracy is expressed as a percentage, and standard deviation is expressed in percentage points. Run indices identify individual supplied observations where available. Blank parameter fields indicate non-applicable settings. The classification file refers to the corrected CSV export.

Figs. 5--8 contain reported plotting values; Fig. 9 contains eight observations per setting for CIFAR-10 and Fashion-MNIST and fifteen for MNIST. Individual observation provenance and the discrepancy in repetition counts require verification against the original experimental records.
